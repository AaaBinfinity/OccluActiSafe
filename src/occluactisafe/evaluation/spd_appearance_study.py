"""冻结原图外观检索，先形成跨段估计再按已封存的逐像素匹配评分。"""
import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import subprocess
from uuid import uuid4

import numpy as np

from occluactisafe.data.spd_projection import ROADSIDE, VEHICLE, SPDGeometry
from occluactisafe.evaluation.projection_metrics import BANDS, WEIGHT_SHA, dump, file_sha, json_line, records
from occluactisafe.evaluation.spd_monocular_study import pose_for_frame
from occluactisafe.evaluation.spd_shutter_reference import bottom_lidar, interpolate_camera
from occluactisafe.evaluation.spd_surface_study import BASE_SHA
from occluactisafe.perception.appearance_retrieval import AppearanceBank
from occluactisafe.perception.monocular_depth import decode_center, measure


PRIOR_SHA = {"单目拟合计划与版本.json":"6e1bcf10a43ab8131b8dc00a1b2537ef3c369950812c5153fe1aebd94284c681",
    "选择序列特征与监督原值.npz":"c2223e7b020a52f77d367068229d9d131bf921fabaaa67752fe05223e579f72a",
    "选择序列逐标签拟合行号.jsonl":"d4dc384b52e8edb81ff9d4c59f2f789db9a66f7dfd6ac82ed5f747d1ed83c79d"}
SCORES = {"fit_selection":("选择折逐目标原值.jsonl","fbb729a69e4eeab50bda899e74f20326f52774c9123d5e3fb633a6531fc9b131"),
    "heldout_fit":("整段留出逐目标原值.jsonl","a1d21e5dceedaaf78e9eb3e50c7f94cc4deeaa71cd3f3483193281d9a072f6c0")}


def read_bank(prior, features):
    for name,expected in PRIOR_SHA.items():
        if file_sha(prior/name)!=expected:
            raise ValueError("prior_supervision_changed")
    catalog=json.loads((features/"外观特征产物清单.json").read_bytes())
    if catalog["status"]!="completed":
        raise ValueError("incomplete_feature_run")
    checks={r["file"]:r for r in catalog["files"]}
    for name in ("fit_vehicle.npy","fit_roadside.npy","det.npy","查询裁片行号.jsonl"):
        path=features/name
        if file_sha(path)!=checks[name]["sha256"] or path.stat().st_size!=checks[name]["bytes"]:
            raise ValueError("appearance_file_changed")
    groups=json.loads((prior/"单目拟合计划与版本.json").read_bytes())["groups"]
    rows=defaultdict(list)
    for f in records(prior/"选择序列逐标签拟合行号.jsonl"):
        seq,side,site=f["sequence"],f["side"],f["site"]
        if groups[seq]!=[site,"fit_selection"]:
            raise ValueError("heldout_evidence_in_bank")
        for t in f["labels"]:
            if "array_index" in t:
                rows[side].append(dict(side=side,seq=seq,site=site,group="fit_selection",category=t["coarse_class"],
                                       array_index=t["array_index"],track_id=str(t["track_id"])))
    banks={}
    with np.load(prior/"选择序列特征与监督原值.npz",allow_pickle=False) as arrays:
        for side,name in ((VEHICLE,"fit_vehicle.npy"),(ROADSIDE,"fit_roadside.npy")):
            images=np.load(features/name,mmap_mode="r",allow_pickle=False)
            if images.shape!=(len(rows[side]),3200):
                raise ValueError("unexpected_roi_dimension")
            banks[side]=AppearanceBank(side,rows[side],arrays[side+"_features"],images,arrays[side+"_targets"])
    qrows = list(records(features/"查询裁片行号.jsonl"))
    queries={(r["key"],r["track_id"]):r for r in qrows}
    qdata=np.load(features/"det.npy",mmap_mode="r",allow_pickle=False)
    if (len(queries)!=2619 or len(qrows)!=2619 or qdata.shape!=(2619,3200)
            or sorted(r["array_index"] for r in qrows)!=list(range(2619))):
        raise ValueError("query_bank_key_mismatch")
    return groups,banks,queries,qdata


def predict(g, groups, banks, queries, query_features, frozen, output):
    if file_sha(frozen)!=BASE_SHA:
        raise ValueError("frozen_source_observations_changed")
    seen=set()
    usage=defaultdict(Counter)
    frame_count=Counter()
    with output.open("w",encoding="utf-8") as fp:
        for pair in records(frozen):
            seq,site,fold=pair["seq"],pair["site"],pair["group"]
            if groups[seq]!=[site,fold]:
                raise ValueError("query_partition_changed")
            for side in (VEHICLE,ROADSIDE):
                fid=pair["frames"][side]
                key=f"spd_{side}_{seq}_{fid}"
                k,pose,_,_,support,pose_error=pose_for_frame(g,side,seq,fid)
                result=[]
                frame_count[fold]+=1
                for t in pair["observations"][side]:
                    qid=(key,t["track_id"])
                    q=queries[qid]
                    if qid in seen or (q["group"],q["side"])!=(fold,side):
                        raise ValueError("duplicated_or_misidentified_query")
                    seen.add(qid)
                    original={field:t[field] for field in ("track_id","xyxy","score","category","valid","xy_m","reason")}
                    refs=[]
                    prediction=why=None
                    try:
                        box=measure(t["xyxy"],pair["sizes"][side],t["category"],site,k,pose)
                    except ValueError as exc:
                        why=pose_error or str(exc)
                    else:
                        y,refs,why=banks[side].retrieve(seq,site,t["category"],box.features,query_features[q["array_index"]])
                        if y is not None:
                            prediction=decode_center(box,k,pose,y)
                    usage[fold][why or "appearance_estimated"]+=1
                    result.append(dict(original,neighbors=refs,appearance=prediction,retrieval_reason=why))
                json_line(fp,dict(key=key,seq=seq,site=site,group=fold,side=side,frame=fid,
                             size=pair["sizes"][side],capture_pose_time_support=support,tracks=result))
    if seen!=queries.keys() or frame_count!={"fit_selection":304,"heldout_fit":64}:
        raise ValueError("real_frame_or_track_denominator_changed")
    return dict(frame_count),dict(usage)


def band_summary(rows):
    out=dict(references=len(rows),measurable_reference=sum(r["gt_xy_m"] is not None for r in rows),
             matched=sum(r["track_id"] is not None for r in rows))
    for arm in ("baseline","appearance"):
        v=[r[arm+"_error_m"] for r in rows if r[arm+"_error_m"] is not None]
        out[arm+"_valid"]=len(v)
        out[arm+"_p50_m"]=float(np.median(v)) if v else None
        out[arm+"_p95_m"]=float(np.percentile(v,95)) if v else None
    common=[r for r in rows if r["baseline_error_m"] is not None and r["appearance_error_m"] is not None]
    out.update(common_valid=len(common),new_valid=out["appearance_valid"]-len(common),lost_valid=out["baseline_valid"]-len(common))
    for arm in ("baseline","appearance"):
        out["common_"+arm+"_p95_m"]=float(np.percentile([r[arm+"_error_m"] for r in common],95)) if common else None
    return out


def score(g, prior, online, out):
    snapshots={r["key"]:r for r in records(online)}
    values=defaultdict(list)
    seen=set()
    unsupported=Counter()
    with (out/"逐目标外观检索原值.jsonl").open("w",encoding="utf-8") as stream:
        for fold,(name,sha) in SCORES.items():
            if file_sha(prior/name)!=sha:
                raise ValueError("sealed_original_match_changed")
            for f in records(prior/name):
                if f["arm"]!="baseline":
                    continue
                key=f["key"]
                row=snapshots[key]
                if key in seen or row["group"]!=fold:
                    raise ValueError("incorrect_score_partition")
                seen.add(key)
                side,seq,fid=row["side"],row["seq"],row["frame"]
                raw=g.rows[side,seq,fid]
                labels={x["token"]:x for x in g.document(g.base/side/raw["label_camera_std_path"])}
                tracks={t["track_id"]:t for t in row["tracks"]}
                _,_,nominal,lidar=g.camera(side,seq,fid)
                shutter,support,support_status=interpolate_camera(g,side,seq,fid)
                relative=np.linalg.solve(nominal,lidar)
                matrices={"nominal":lidar,"shutter":None if shutter is None else shutter@relative}
                if shutter is None:
                    unsupported[support_status]+=len(f["references"])
                for kind,transform in matrices.items():
                    targets=[]
                    for ref in f["references"]:
                        token=ref["camera_token"]
                        track=tracks.get(ref["track_id"])
                        if ref["track_id"] is not None and track is None:
                            raise ValueError("missing_archived_track")
                        xy=track["xy_m"] if track and track["valid"] else None
                        ap=track["appearance"]["xy_m"] if track and track["appearance"] is not None else xy
                        gt=None if transform is None else (transform@bottom_lidar(labels[token]))[:2]
                        if kind=="nominal" and not np.allclose(gt,ref["ground_truth_xy_m"],rtol=0,atol=1e-6):
                            raise ValueError("nominal_reference_changed")
                        result=dict(token=token,track_id=ref["track_id"],band=ref["distance_band"],
                            fine_class=ref["fine_class"],occlusion=ref["occlusion"],baseline_xy_m=xy,appearance_xy_m=ap,
                            gt_xy_m=None if gt is None else gt.tolist())
                        for arm,loc in (("baseline",xy),("appearance",ap)):
                            result[arm+"_error_m"]=None if gt is None or loc is None else float(np.linalg.norm(loc-gt))
                        if kind=="nominal" and not (
                            result["baseline_error_m"]==ref["error_m"] or (result["baseline_error_m"] is not None
                            and ref["error_m"] is not None and abs(result["baseline_error_m"]-ref["error_m"])<1e-8)):
                            raise ValueError("baseline_scoring_mismatch")
                        targets.append(result)
                        values[fold,kind,result["band"]].append(result)
                    json_line(stream,dict(key=key,seq=seq,group=fold,side=side,reference_kind=kind,
                        reference_available=transform is not None,shutter_status=support_status,support=support,targets=targets))
    if seen!=snapshots.keys():
        raise ValueError("unscored_real_query_frame")
    summary={fold:{kind:{b:band_summary(values[fold,kind,b]) for b in (*BANDS,"40_plus")}
                   for kind in ("nominal","shutter")} for fold in SCORES}
    return summary,dict(unsupported)


def plot_results(out, result):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from occluactisafe.experiments.visual_fonts import configure_plot_fonts

    configure_plot_fonts()
    fig,axes=plt.subplots(2,2,figsize=(11,7),constrained_layout=True)
    for i,(group,title) in enumerate((("fit_selection","选择序列逐段互斥"),("heldout_fit","四条整段留出"))):
        for j,(band,limit) in enumerate(BANDS.items()):
            ax=axes[i,j]
            metric=result["folds"][group]["shutter"][band]
            heights=[metric[a+"_p95_m"] for a in ("baseline","appearance")]
            ax.bar([0,1],[v or 0 for v in heights],color=["#607d91","#417658"])
            for x,(arm,v) in enumerate(zip(("baseline","appearance"),heights)):
                label="无有效值" if v is None else f"{v:.2f} m"
                ax.text(x,v or 0,label+f'\n{metric[arm+"_valid"]}/{metric["references"]}',ha="center",va="bottom")
            ax.set_xticks([0,1],["原基线","外观检索含回退"])
            ax.set_ylim(0,1.36*max(limit,*[v or 0 for v in heights]))
            ax.axhline(limit,linestyle="--",color="#af5149",label=f"{limit:g} m 上限")
            ax.legend()
            ax.set(ylabel="快门参考水平误差 p95（m）",title=title+" · "+band.replace("_","–")+" m")
    assets=[]
    for ext in ("png","svg"):
        path=out/("冻结外观检索定位误差和覆盖."+ext)
        fig.savefig(path,dpi=160)
        assets.append(dict(file=path.name,sha256=file_sha(path)))
    plt.close(fig)
    dump(out/"图表来源与哈希.json",dict(outputs=assets,sources={
        "外观检索定位结果.json":file_sha(out/"外观检索定位结果.json")}))


def run(dataset,features,out_parent):
    review=dataset/"artifacts/节点资料/N18_相机标定与视频融合/04_开发与复核"
    prior=review/"n18_spd_monocular_f7e0d726f4ec4240bf3e9f7878ffa133"
    frozen=review/"n18_spd_stereo_3e670bf386404998ac4b7225527d2b0b/各源量测与双目对应冻结.jsonl"
    root=Path(__file__).resolve().parents[3]
    out=out_parent/f"n18_spd_appearance_retrieval_{uuid4().hex}"
    out.mkdir(parents=True,exist_ok=False)
    print(out,flush=True)
    try:
        commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=root,text=True).strip()
        dump(out/"外观查询任务身份.json",dict(code_commit=commit,preregistration="7b043cb",
             weight_sha256=WEIGHT_SHA,feature_dir=str(features),feature_manifest_sha256=file_sha(features/"外观特征产物清单.json"),
             source_sha256={p.name:file_sha(p) for p in [Path(__file__),root/"src/occluactisafe/perception/appearance_retrieval.py"]},
             label_subset="19 fit episodes only",same_episode_neighbors_allowed=False,additional_yolo_training=0,
             library_sha256=PRIOR_SHA,query_sha256=BASE_SHA,scoring_sha256=SCORES))
        groups,banks,queries,matrix=read_bank(prior,features)
        g=SPDGeometry(dataset/"V2X-Seq-SPD")
        online=out/"逐帧外观检索预测冻结.jsonl"
        frames,usage=predict(g,groups,banks,queries,matrix,frozen,online)
        sha=file_sha(online)
        dump(out/"查看相机标签前外观估计冻结.json",dict(sha256=sha,frames=frames,usage=usage))
        folds,missing=score(g,prior,online,out)
        if file_sha(online)!=sha:
            raise ValueError("evaluation_changed_frozen_predictions")
        held=folds["heldout_fit"]["shutter"]
        passed=all(held[b]["appearance_p95_m"] is not None and held[b]["appearance_p95_m"]<=limit
                   and held[b]["appearance_valid"]>=held[b]["baseline_valid"] for b,limit in BANDS.items())
        result=dict(frames=frames,usage=usage,folds=folds,missing_shutter_references=missing,
                    recommend_formal_validation=passed,online_sha256=sha,commit=commit)
        dump(out/"外观检索定位结果.json",result)
        dump(out/"实际读入标定与事后评分来源.json",g.digests)
        plot_results(out,result)
        dump(out/"外观检索产物清单.json",dict(status="completed",files=[
            dict(file=p.name,sha256=file_sha(p),bytes=p.stat().st_size) for p in sorted(out.iterdir())]))
    except Exception as exc:
        dump(out/"外观查询中断证据.json",dict(status="failed",reason=repr(exc)))
        raise
    return out,result


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset",type=Path,default=Path(os.getenv("OCCLUACTISAFE_DATASET_ROOT","H:/OccluActiSafeDataset")))
    parser.add_argument("--features",type=Path)
    parser.add_argument("--output-parent",type=Path)
    args=parser.parse_args(argv)
    review=args.dataset/"artifacts/节点资料/N18_相机标定与视频融合/04_开发与复核"
    source=args.features
    if source is None:
        available=[p for p in review.glob("n18_spd_roi_features_*") if (p/"外观特征产物清单.json").is_file()]
        if len(available)!=1:
            raise ValueError("需要唯一封存的真实裁片特征，存在多个时请用 --features 指定")
        source=available[0]
    run(args.dataset,source,args.output_parent or review)


if __name__=="__main__":
    main()
