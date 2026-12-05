"""SPD 拟合区静态点云路面标定、图像射线和立体框的独立原值评测。"""
import argparse
from collections import Counter,defaultdict
import hashlib
import json
import os
from pathlib import Path
from uuid import uuid4

import numpy as np
from scipy.spatial import cKDTree

from occluactisafe.data.pointcloud_surface import MeasuredSurface, read_pcd, scan_ground
from occluactisafe.data.spd_lidar_inputs import SPLIT_SHA, select_fit_frames
from occluactisafe.data.spd_projection import ROADSIDE, VEHICLE, SPDGeometry
from occluactisafe.evaluation.projection_metrics import BANDS, dump, file_sha, json_line, location_summary, records, score_published_frame
from occluactisafe.evaluation.spd_stereo_study import lane_tangents, _worst_relative
from occluactisafe.perception.vehicle_center import BoxView, estimate_center


BASE_SHA = "d64ca89dc4dfe8f5080ad2b925ab46ae47184c6850cf5c66e4faa865e7ebbc7e"
CANDIDATES = ("terrain","terrain_cuboid")


def calibrate(dataset, manifest, g, lanes, out):
    source = json.loads(manifest.read_bytes())
    expected = select_fit_frames(dataset)
    if (source["status"]!="completed" or source["split_sha256"]!=SPLIT_SHA or source["selection"]!=expected
            or sorted(r["key"] for r in source["frames"])!=sorted(r["key"] for r in expected)):
        raise ValueError("真实拟合点云未到齐或拟合范围有误")
    lane_tree = {site:cKDTree(points[:,:2]) for site,points in lanes.items()}
    by_site = defaultdict(dict)
    evidence,source_ids = {},{}
    for row in source["frames"]:
        site,side,seq,fid = row["site"],row["side"],row["sequence_id"],row["frame_id"]
        official = g.rows[side,seq,fid]
        if (int(official["pointcloud_timestamp"]) != row["pointcloud_timestamp_us"] or
                int(official["image_timestamp"]) != row["image_timestamp_us"]):
            raise ValueError("原始点云时刻或配对帧错误")
        payload = Path(row["absolute_path"]).read_bytes()
        if hashlib.sha256(payload).hexdigest() != row["sha256"]:
            raise ValueError("原始点云内容发生变化")
        xyz,times,header = read_pcd(payload)
        labels = g.document(g.base/side/official["label_lidar_std_path"])
        k,d,pose,lidar = g.camera(side,seq,fid)
        cells,idx,counts = scan_ground(xyz,labels,lidar,lane_tree[site])
        key = row["key"]
        by_site[site][key] = cells
        source_ids[f"{key}_raw_index"] = idx
        for field,values in times.items():
            source_ids[f"{key}_{field}"] = values[idx]
        evidence[key] = dict(side=side,seq=seq,frame=fid,site=site,sha256=row["sha256"],header=header,
            lidar_to_world=lidar.tolist(),cloud_timestamp_us=row["pointcloud_timestamp_us"],
            camera_timestamp_us=row["image_timestamp_us"],source_label=official["label_lidar_std_path"],
            annotation_boxes=len(labels),counts=counts,per_point_time_fields=list(times),
            per_point_time_raw_range={field:[float(np.min(v)),float(np.max(v))] for field,v in times.items()},
            grid_cells=len(cells))
    np.savez_compressed(out/"地面点原始点号与时间字段.npz",**source_ids)
    dump(out/"逐扫描坐标与点号索引.json",dict(scans=evidence,manifest_sha256=file_sha(manifest)))
    surfaces={}
    cv={}
    for site,scans in by_site.items():
        surfaces[site] = MeasuredSurface(scans)
        cv[site] = []
        for key,reference in scans.items():
            model = MeasuredSurface({name:value for name,value in scans.items() if name!=key})
            residuals=[]
            for (a,b),(actual,mad,n) in reference.items():
                xy=np.array([2*a+1.,2*b+1.])
                idx=model.valid_simplex(xy)
                if idx is not None:
                    z=float(model.slope[idx]@xy+model.offset[idx])
                    residuals.append(dict(cell=[int(a),int(b)],actual_m=actual,estimated_m=z,residual_m=z-actual))
            errs=[abs(r["residual_m"]) for r in residuals]
            cv[site].append(dict(heldout_scan=key,reference_cells=len(reference),scored_cells=len(errs),
                median_absolute_m=float(np.median(errs)) if errs else None,
                p95_absolute_m=float(np.percentile(errs,95)) if errs else None,residuals=residuals))
    dump(out/"逐扫描留出真实地面高程.json",cv)
    dump(out/"静态路面网格与各顶点来源.json",{site:model.audit() for site,model in surfaces.items()})
    return surfaces


def terrain_measurements(surface, k, pose, tracks, lanes, templates):
    basis=pose[:3,:3] @ np.linalg.inv(k)
    center=pose[:3,3]
    view=np.linalg.inv(pose)
    out=[]
    for baseline in tracks:
        t=dict(baseline)
        out.append(t)
        uv=t["contact_uv"]
        if uv is None:
            t["terrain_reason"]="truncated_or_invalid_contact"
            continue
        ray=basis @ [*uv,1.]
        hit=surface.intersect(center,ray)
        if hit is None:
            t["terrain_reason"]="ray_outside_supported_ground_triangles"
            continue
        xyz,i=hit
        n=surface.plane(i)[:3]
        dot=float(n@ray)
        distance=float((xyz-center)@ray/(ray@ray))
        jac=distance*((np.eye(3)-np.outer(ray,n)/dot)@basis[:,:2])[:2]
        vertices=surface.delaunay.simplices[i]
        vertical_sigma=float(np.max(surface.sigma[vertices]))
        cov=jac@jac.T+np.outer(ray[:2],ray[:2])*(vertical_sigma/dot)**2
        t.update(terrain_reason=None,terrain_xy_m=xyz[:2].tolist(),terrain_covariance_m2=cov.tolist(),
                 surface_vertices=vertices.tolist(),triangle_plane_abcd=surface.plane(i).tolist(),
                 vertex_vertical_scatter_m=vertical_sigma,terrain_cuboid_xy_m=xyz[:2].tolist())
        if t["category"]!="vehicle":
            continue
        estimate=estimate_center([BoxView(tuple(t["xyxy"]),view,k)],xyz[:2],surface.plane(i),lanes,templates)
        t["cuboid_reason"]=estimate["reason"]
        if estimate["valid"]:
            j=surface.valid_simplex(estimate["xy_m"])
            if j is None:
                t["cuboid_reason"]="estimated_center_outside_supported_surface"
                continue
            # 局部盒底有效性同时检查新中心所在网格与原切平面的高差。
            xy=np.asarray(estimate["xy_m"])
            elevation_gap=float(abs((surface.slope[j]-surface.slope[i])@xy+surface.offset[j]-surface.offset[i]))
            t.update(terrain_cuboid_xy_m=estimate["xy_m"], cuboid_center_triangle=j,
                     tangent_elevation_difference_m=elevation_gap,cuboid_fit=estimate["selected"],
                     cuboid_covariance_m2=(cov+estimate["covariance_m2"]).tolist())
    return out


def score(g, online, fold, arms, output):
    values=defaultdict(list)
    counts=defaultdict(Counter)
    with output.open("w",encoding="utf-8") as stream:
        for row in records(online):
            if row["group"]!=fold:
                continue
            side,seq,fid=row["side"],row["seq"],row["frame"]
            labels=g.document(g.base/side/g.rows[side,seq,fid]["label_camera_std_path"])
            for arm in arms:
                preds=[]
                for t in row["tracks"]:
                    xy=t.get(arm+"_xy_m")
                    changed=arm!="baseline" and xy is not None
                    preds.append(dict(t,xy_m=xy,valid=True,reason=None) if changed else t)
                    counts[arm]["supported_measurements" if changed else "baseline_measurements"]+=1
                    if changed and arm=="terrain_cuboid" and t.get("cuboid_fit") is not None:
                        counts[arm]["cuboid_supported"]+=1
                    if arm!="baseline" and not changed:
                        counts[arm][t.get("terrain_reason","missing_capture_pose")]+=1
                refs,extras,other=score_published_frame(g,side,seq,fid,labels,preds,*row["size"])
                values[arm].extend(dict(side=side,**{k:r[k] for k in ("fine_class","track_id","distance_band",
                                          "occlusion","reason","error_m")}) for r in refs)
                json_line(stream,dict(key=row["key"],arm=arm,references=refs,extras=extras,out_of_scope=other))
    return {arm:dict(**location_summary(values[arm]),surface_usage=dict(counts[arm])) for arm in arms}


def figures(out, surfaces, result):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from occluactisafe.experiments.visual_fonts import configure_plot_fonts
    configure_plot_fonts()
    fig,axes=plt.subplots(2,2,figsize=(11,8),constrained_layout=True)
    for ax,(site,s) in zip(axes.ravel(),sorted(surfaces.items())):
        triangles=[] if s.delaunay is None else s.delaunay.simplices[s.valid]
        if len(triangles):
            v=s.vertices
            artist=ax.tripcolor(v[:,0],v[:,1],triangles,v[:,2],cmap="viridis",shading="flat")
            fig.colorbar(artist,ax=ax,label="发布地图高度（m）")
        ax.set_title(f"{site} · {len(triangles)} 个实测支持三角形")
        ax.set_xlabel("地图 X（m）"); ax.set_ylabel("地图 Y（m）"); ax.set_aspect("equal")
    fig.suptitle("原始点云局部地形 · 空白区无经过复核的地面支持")
    assets=[]
    def save(figure, name):
        for ext in ("png","svg"):
            path=out/(name+"."+ext)
            figure.savefig(path,dpi=150)
            assets.append(dict(path=path.name,sha256=file_sha(path)))
        plt.close(figure)
    save(fig,"四路口点云路面实测支持范围")
    fig,axes=plt.subplots(2,2,figsize=(10,6),constrained_layout=True)
    for i,(fold,title) in enumerate((("fit","选择序列"),("heldout","整段留出"))):
        for j,(band,threshold) in enumerate(BANDS.items()):
            ax=axes[i,j]
            arms=list(result[fold])
            vals=[result[fold][a]["by_distance"][band] for a in arms]
            bars=ax.bar(range(len(arms)),[v["p95_m"] or 0 for v in vals],color=["#486b8a","#6b9980","#b38a52"][:len(arms)])
            for bar,v in zip(bars,vals):
                text=f'{v["p95_m"]:.2f} m / {v["valid_count"]} 个' if v["p95_m"] is not None else "无有效点"
                ax.text(bar.get_x()+bar.get_width()/2,bar.get_height(),text,ha="center",va="bottom",fontsize=8)
            ax.set_ylim(0,max(threshold,*[v["p95_m"] or 0 for v in vals])*1.3)
            ax.set_xticks(range(len(arms)),[{"baseline":"原基线","terrain":"实测路面","terrain_cuboid":"实测路面立体盒"}[a] for a in arms])
            ax.axhline(threshold,ls="--",color="#a5363b",label=f"冻结上限 {threshold:g} m")
            ax.legend(fontsize=8);ax.set_title(f"{title} · {band.replace('_','–')} m");ax.set_ylabel("水平误差 p95（m）")
    save(fig,"实测点云地面定位误差与分母")
    dump(out/"路面图来源与哈希.json",dict(sources={p:file_sha(out/p) for p in
        ("冻结路面标定与定位对照结果.json","静态路面网格与各顶点来源.json")},assets=assets))


def run(dataset, manifest, baseline_dir, out_parent):
    base=baseline_dir/"各源量测与双目对应冻结.jsonl"
    if file_sha(base)!=BASE_SHA:
        raise ValueError("复核双侧图像测量指纹不符")
    priors=json.loads((baseline_dir/"物理分区及静态先验.json").read_bytes())
    out=out_parent/f"n18_spd_measured_surface_{uuid4().hex}"
    out.mkdir(parents=True,exist_ok=False)
    g=SPDGeometry(dataset/"V2X-Seq-SPD")
    sites=sorted(set(x[0] for x in priors["groups"].values()))
    lanes={site:lane_tangents(g,site) for site in sites}
    surfaces=calibrate(dataset,manifest,g,lanes,out)
    online=out/"实测路面投影冻结.jsonl"
    with online.open("w",encoding="utf-8") as stream:
        for pair in records(base):
            site,seq=pair["site"],pair["seq"]
            for side in (VEHICLE,ROADSIDE):
                fid=pair["frames"][side]
                k,d,pose,lidar=g.camera(side,seq,fid)
                if side==VEHICLE:
                    try:
                        pose,_support=g.capture_pose(seq,fid)
                    except ValueError:
                        pose=None
                rows=pair["observations"][side]
                if pose is not None:
                    rows=terrain_measurements(surfaces[site],k,pose,rows,lanes[site],priors["templates"])
                json_line(stream,dict(key=f"spd_{side}_{seq}_{fid}",site=site,seq=seq,group=pair["group"],
                                      side=side,frame=fid,size=pair["sizes"][side],tracks=rows))
    frozen=file_sha(online)
    train=score(g,online,"fit_selection",("baseline",*CANDIDATES),out/"选择折逐目标原值.jsonl")
    eligible={k:_worst_relative(train[k]) for k in CANDIDATES if _worst_relative(train[k]) is not None and
              all(train[k]["by_distance"][b]["valid_count"] >= train["baseline"]["by_distance"][b]["valid_count"]
                  for b in BANDS)}
    chosen=min(eligible,key=eligible.get) if eligible else None
    dump(out/"查看留出前选组记录.json",dict(selected=chosen,online_sha256=frozen,relative_worst=eligible,fit=train))
    held=score(g,online,"heldout_fit",("baseline",chosen) if chosen else ("baseline",),out/"整段留出逐目标原值.jsonl")
    passed=bool(chosen and held[chosen]["frozen_distance_gates_pass"] and all(
        held[chosen]["by_distance"][b]["valid_count"]>=held["baseline"]["by_distance"][b]["valid_count"] for b in BANDS))
    if file_sha(online)!=frozen:
        raise ValueError("评分污染在线冻结结果")
    results=dict(run_id=out.name,fit=train,heldout=held,selected=chosen,recommend_formal_validation=passed,
                 mesh={site:dict(vertices=len(m.vertices),triangles=int(m.valid.sum()) if m.delaunay else 0)
                       for site,m in surfaces.items()},online_sha256=frozen,baseline_sha256=BASE_SHA,
                 lidar_manifest_sha256=file_sha(manifest))
    dump(out/"冻结路面标定与定位对照结果.json",results)
    dump(out/"读取的标定与离线来源哈希.json",g.digests)
    figures(out,surfaces,results)
    return out,results


def main(argv=None):
    dataset=Path(os.environ.get("OCCLUACTISAFE_DATASET_ROOT","H:/OccluActiSafeDataset"))
    review=dataset/"artifacts"/"节点资料"/"N18_相机标定与视频融合"/"04_开发与复核"
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset",type=Path,default=dataset)
    parser.add_argument("--manifest",type=Path,default=dataset/"补充输入"/"N18"/"n18_spd_fit_lidar_v1"/"拟合点云来源与完整性.json")
    parser.add_argument("--baseline",type=Path,default=review/"n18_spd_stereo_3e670bf386404998ac4b7225527d2b0b")
    parser.add_argument("--output-parent",type=Path,default=review)
    args=parser.parse_args(argv)
    path,result=run(args.dataset,args.manifest,args.baseline,args.output_parent)
    print(path)
    print(result["selected"],result["recommend_formal_validation"])


if __name__=="__main__":
    main()
