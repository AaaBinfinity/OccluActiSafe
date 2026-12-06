"""复核 N21 固定选模的失败与方向诊断。--apply 将原件和图表归档到移动硬盘。"""
import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import sys
from uuid import uuid4
from xml.etree import ElementTree

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "src")]
from scripts.audit_n21_endpoint_misses import NODE
from occluactisafe.evaluation.hivt_result_audit import SEEDS, read, require
from occluactisafe.evaluation.prediction_matrix_scores import verified
from occluactisafe.experiments.prediction_matrix import publish
from occluactisafe.prediction.evaluate import sha256


ORIGINAL = REPO/"artifacts/n21_cv_endpoint_probe_20261206"
CV_RUN = "run_d04c303b698443ae801e4139bc9ce32f"
CV_REPORT = "三种子恒速终点选择汇总.json"
CV_CSV = "三种子逐目标选模比较.csv"
PRE = "开启未来评分前的选择清单.json"
CV_COPY = "恒速选模原始记录"
STATUS = "诊断证据与哈希.json"
REPORT = "三种子选模与方向诊断.json"
OUT = "n21_selector_diagnostics_9110e919bdc0856c"
CV_HASHES = {
    "固定规则与复算.py": "fe0a5d8384573b8578aaec5ea45f457b0841fe53b2e561ec905f01a83cd58639",
    f"{CV_RUN}/{PRE}": "44b2e7d27fdafd981b344a8dd13d051a3d168831d6e74503564a1a5ab694b04d",
    f"{CV_RUN}/{CV_REPORT}": "9110e919bdc0856c389be59d314c4a62aa086059c52b4aa9f26e404181e2c9d0",
    f"{CV_RUN}/{CV_CSV}": "33330311aaf1cae064d24a57515b231ed451ab055494e89e4ef2d1bd0857d6fb",
    f"{CV_RUN}/seed_17_评分前选择.npz": "58b8365ce29484692e1a474fd8e2200a44b22c2e0effacd7359f68111335b0ba",
    f"{CV_RUN}/seed_29_评分前选择.npz": "f6bcbeca3631e634cf129b5753a24f1cab1d9c100aa75a5472153d7061e22d5a",
    f"{CV_RUN}/seed_43_评分前选择.npz": "8ae641ec9fb1b25ae105b02eab9dbf6210983e928b2ccb99bbaa166b576f7fdc",
}


def cv_originals(source):
    require({p.relative_to(source).as_posix() for p in source.rglob("*") if p.is_file()} == set(CV_HASHES),
            "原始诊断目录的文件集合与第一次封存不同")
    for name, digest in CV_HASHES.items():
        path = source / name
        require(path.resolve().is_relative_to(source.resolve()) and not path.is_symlink(), "原件路径越界")
        verified(path, digest)
    return read(source / CV_RUN / CV_REPORT)


def copy_originals(source, destination):
    cv_originals(source)
    for name, digest in CV_HASHES.items():
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            with (source/name).open("rb") as incoming, target.open("xb") as copy:
                shutil.copyfileobj(incoming, copy)
        verified(target, digest)
    return cv_originals(destination)


def check_choices(source, report):
    folder = source / CV_RUN
    counts = {}
    sealed = read(folder / PRE)
    for a in sealed["artifacts"]:
        seed = a["seed"]
        with np.load(verified(folder / a["path"], a["sha256"]), allow_pickle=False) as z:
            nearest, top = z["selected"], z["top"]
            require(len(nearest) == 11808 and np.all(z["velocity_method"] == "published_velocity") and
                    np.array_equal(nearest, z["candidate_distance_m"].argmin(1)), "恒速选模与封存候选距离不同")
            counts[seed] = {"nearest":nearest, "top":top, "n":0, "recall":0, "lost":0, "errors":np.zeros((2,2))}
    require(list(counts) == list(SEEDS), "恒速原件种子不全")
    with (folder / CV_CSV).open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            seed, i = int(r["seed"]), int(r["index"])
            c = counts[seed]
            require(c["n"] == i and c["nearest"][i] == int(r["chosen_mode"]) and
                    c["top"][i] == int(r["top_mode"]), "评分前选择与逐目标原始行不同")
            e = np.array([[float(r[f"{head}_{metric}_m"]) for metric in ("ADE", "FDE")] for head in ("chosen", "top")])
            hit_new, hit_old = e[:,1] <= 2.
            c["recall"] += int(hit_new and not hit_old)
            c["lost"] += int(hit_old and not hit_new)
            c["errors"] += e
            c["n"] += 1
    for row in report["per_seed"]:
        c = counts[row["seed"]]
        expected = row["strata"]["all"]
        require(c["n"] == expected["targets"] == 11808 and (c["recall"],c["lost"]) ==
                (expected["rescued"],expected["lost"]), "选模胜负分母有误")
        for i,head in enumerate(("cv_selected","top1")):
            require(np.allclose(c["errors"][i]/c["n"],[expected[head]["ADE_m"],expected[head]["FDE_m"]],
                                rtol=0,atol=1e-10), "真实单条预测误差与原始行不同")
    return sum(c["n"] for c in counts.values())


def signed_angle(a, b):
    return np.degrees(np.arctan2(a[...,0]*b[...,1]-a[...,1]*b[...,0], (a*b).sum(axis=-1)))


def nearest_segment(query, start, delta, valid):
    offset = query[:,None] - start
    fraction = np.clip((offset*delta).sum(-1) / np.maximum((delta*delta).sum(-1),1e-10),0.,1.)
    distance = np.linalg.norm(offset-fraction[...,None]*delta,axis=-1)
    return np.min(np.where(valid, distance, np.inf), axis=1)


def mode_directions(ends, velocity, moving):
    """每一目标单独去除六端点质心。方向集中度是跨目标单位向量均值的长度。"""
    delta = ends - ends.mean(1,keepdims=True)
    norm = np.linalg.norm(delta,axis=-1,keepdims=True)
    relative = delta / np.maximum(norm,1e-6)
    rel = relative[moving]
    v = velocity[moving]
    unit = v / np.linalg.norm(v,axis=-1,keepdims=True)
    along = (rel * unit[:,None]).sum(-1)
    lateral = unit[:,0,None]*rel[...,1] - unit[:,1,None]*rel[...,0]
    actor = np.stack((along,lateral),axis=-1)
    deg = abs(np.degrees(np.arctan2(v[:,1],v[:,0])))
    positive, negative = deg<=45., deg>=135.
    require(positive.any() and negative.any(), "相反方向分组缺有效目标")
    pos_mean, neg_mean = rel[positive].mean(0), rel[negative].mean(0)
    angles = abs(signed_angle(pos_mean,neg_mean))
    scene_len = np.linalg.norm(rel.mean(0),axis=-1)
    actor_len = np.linalg.norm(actor.mean(0),axis=-1)
    return (dict(moving=int(moving.sum()),positive=int(positive.sum()),negative=int(negative.sum()),
                 scene_resultant=scene_len.tolist(),target_resultant=actor_len.tolist(),
                 scene_median=float(np.median(scene_len)),target_median=float(np.median(actor_len)),
                 opposite_angle_deg=angles.tolist(),positive_scene_means=pos_mean.tolist(),
                 negative_scene_means=neg_mean.tolist(),degenerate_vectors=int((norm[moving]<1e-6).sum())),
            {"index":np.flatnonzero(moving),"centered_ends_m":delta[moving],"scene_unit":rel,"target_unit":actor})


def directional_evidence(dataset, output):
    run = dataset/NODE/"02_运行产物/n21_rc_comparison_endpoint_supervision_train_6f4be3e293b74a3a885fb8282c1dd1e2"
    cache = dataset/NODE/"02_运行产物/n21_tfd_input_20261206_v1"
    sources = {}
    def proved(path, expected):
        verified(path,expected)
        sources[path.relative_to(dataset).as_posix()] = expected
        return path
    idx = read(proved(run/"evidence_index.json","b456a6dcb4912db4d9d11afc50c311f5b3e8882682689ba17a0c659740c18088"))
    meta = read(proved(run/"manifest.json",idx["manifest.json"]))
    m21 = read(proved(cache/"manifest.json",meta["contract"]["data"]["manifest_sha256"]))
    scene = (cache/m21["n20_relative"]).resolve()
    m20 = read(proved(scene/"manifest.json",m21["identity"]["dependencies"]["n20_manifest_sha256"]))
    roles, modes = {}, {}
    for role, expected_n in (("train",26413),("model_val",11808)):
        def asset(base, manifest, name):
            rel = role+"/"+name
            return proved(base/rel,manifest["identity"]["assets"][rel])
        def array(name):
            return np.load(asset(scene,m20,name+".npy"),mmap_mode="r")
        keys = read(asset(scene,m20,"keys.json"))
        require(len(keys)==expected_n, "原目标样本分母改变")
        with asset(cache,m21,"逐场独立源及配对索引.jsonl").open(encoding="utf-8") as stream:
            for i,(line,key) in enumerate(zip(stream,keys,strict=True)):
                record=json.loads(line)
                require(record["index"]==i and record["vehicle_file"]==key["source_file"]
                        and record["actor_ids"][0]==str(key["track_id"]), "车端方向样本与冻结轨迹身份不同")
        origin = array("target_origin")
        hist = array("positions")[:,0,[-21,-11,-1]].astype(float)
        require(array("observed")[:,0,[-21,-11,-1]].all(), "三次历史观测缺失")
        truth = array("truth")[:,-1] - origin
        require(array("future_mask")[:,-1].all() and np.isfinite(truth).all(), "未来五秒末格不可用")
        v = np.load(asset(cache,m21,"dynamics.npy"),mmap_mode="r")[:,0,-1,0,2:4].astype(float)
        bits = np.load(asset(cache,m21,"known_bits.npy"),mmap_mode="r")[:,0,-1,0]
        known = (bits&12)==12
        require(known.all() and np.isfinite(v).all(), "实测锚点速度分母改变")
        speed = np.linalg.norm(v,axis=-1)
        moving = speed>=1.
        c1,c2 = hist[:,1]-hist[:,0],hist[:,2]-hist[:,1]
        ha = signed_angle(c1,c2)
        historical = (np.linalg.norm(c1,axis=-1)>=1.) & (np.linalg.norm(c2,axis=-1)>=1.) & (abs(ha)>=10.)
        angle = signed_angle(v,truth)
        eligible = moving & (np.linalg.norm(truth,axis=-1)>=5.)
        turn = eligible & (abs(angle)>=30.)
        both=historical & turn
        same=both & (np.sign(angle)==np.sign(ha))
        roles[role]=dict(targets=len(keys),moving=int(moving.sum()),direction_eligible=int(eligible.sum()),
                         historical=int(historical.sum()),turn=int(turn.sum()),overlap=int(both.sum()),
                         overlap_same_sign=int(same.sum()))
        arrays=dict(index=np.arange(len(keys)),velocity_mps=v,history_chords_m=np.stack((c1,c2),axis=1),
                    future_chord_m=truth,history_angle_deg=ha,future_angle_deg=angle,history_marker=historical,
                    future_heading_eligible=eligible,future_turn=turn)
        if role=="model_val":
            start,delta,valid=array("lane_positions"),array("lane_vectors"),array("lane_mask")
            map_report={}
            for name,q in (("anchor",np.zeros_like(v)),("cv",v*5.),("truth",truth)):
                d=nearest_segment(q,start,delta,valid)
                measured=turn & np.isfinite(d)
                arrays[name+"_lane_distance_m"]=d
                map_report[name]=dict(eligible=int(measured.sum()),no_segments=int((turn & ~measured).sum()),
                                      median_m=float(np.median(d[measured])),above_5m=int((measured & (d>5.)).sum()))
            roles[role]["nearest_cached_segment_on_turns"]=map_report
            for seed in SEEDS:
                sd=f"seed_{seed}"; result=read(proved(run/sd/"result.json",idx[sd+"/result.json"]))
                path=proved(run/sd/"validation_predictions.npz",idx[sd+"/validation_predictions.npz"])
                proved(run/sd/"best.pt",idx[sd+"/best.pt"])
                require(result["status"]=="completed" and result["seed"]==seed and result["predictions_sha256"] ==
                        idx[sd+"/validation_predictions.npz"] and result["best_sha256"]==idx[sd+"/best.pt"],
                        "端点预测原件与权重身份不符")
                with np.load(path,allow_pickle=False) as p:
                    ends=p["predictions"][:,:,-1].astype(float)-origin[:,None]
                require(ends.shape==(len(keys),6,2) and np.isfinite(ends).all(),"完整六模式端点不可用")
                modes[str(seed)],vectors=mode_directions(ends,v,moving)
                np.savez_compressed(output/f"种子{seed}逐目标六端点方向原值.npz",**vectors)
        np.savez_compressed(output/f"{'训练' if role=='train' else '模型验证'}目标方向分层原值.npz",**arrays)
    return dict(input_sha256=sources,roles=roles,modes=modes,
        definitions={"frame":"场景轴与 N04 局部坐标平行。目标轴沿其在预测起点的车端速度，横轴为左侧",
         "mode_direction":"六个末点减自身质心，每个向量除以 max(长度,1e-6)。按已知速度≥1 m/s的目标求各mode平均方向向量长度，再取6个长度的中位数",
         "opposite":"锚点速度与场景 x 轴夹角绝对值≤45°、≥135°两组，比较同一候选的两个平均方向向量间绝对夹角",
         "history":"-2至-1秒与-1至0秒两段弦长均≥1米，互夹角绝对值≥10°",
         "future":"锚点速度≥1 m/s，五秒净位移≥5米，初速与未来位移夹角绝对值≥30°，仅离线评测",
         "lanes":"仅冻结样本内最多32个带有效掩码的车道小段；点按线段投影，截于两端，记录最短米制距离。这不是完整道路的距离。"})


def plots(out, cv, direction):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family":["Microsoft YaHei","SimHei","DejaVu Sans"],"axes.unicode_minus":False})
    files=[]
    def save(fig,name):
        for ext in ("png","svg"):
            dest=out/f"{name}.{ext}"
            fig.savefig(dest,dpi=150)
            files.append({"file":dest.name,"sha256":sha256(dest)})
        plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(12,4.5),layout="constrained")
    for ax,(field,label,factor) in zip(axes,(("ADE_m","五秒 ADE（米）",1),("FDE_m","五秒 FDE（米）",1),
                                           ("miss_rate","五秒终点误差 > 2 米（%）",100))):
        for mode,name,marker in (("top1","最高概率","o"),("cv_selected","最近恒速终点","s")):
            ax.plot(range(3), [r["strata"]["all"][mode][field]*factor for r in cv["per_seed"]],marker=marker,label=name)
        ax.set(xticks=range(3),xticklabels=SEEDS,xlabel="种子",ylabel=label)
        ax.grid(axis="y",alpha=.2)
    axes[0].legend()
    fig.suptitle("同一组 11,808 个验证目标 · 各选一条预测轨迹")
    save(fig,"恒速终点选模与最高概率选模的三种子实测")
    fig,axes=plt.subplots(1,3,figsize=(12,4.5),sharey=True,layout="constrained")
    for ax,seed in zip(axes,SEEDS):
        row=direction["modes"][str(seed)]
        for field,name,marker in (("scene_resultant","场景坐标轴","o"),("target_resultant","沿目标初速度坐标轴","s")):
            ax.plot(range(6),row[field],marker=marker,label=name)
        ax.set(xticks=range(6),xlabel="模式编号",title=f"种子 {seed}",ylim=(0,1.04))
        ax.grid(axis="y",alpha=.2)
    axes[0].set_ylabel("平均单位方向向量的长度")
    axes[0].legend(fontsize=8)
    fig.suptitle(f"六候选终点的方向集中度 · 验证集初速 ≥ 1 米/秒的 {direction['roles']['model_val']['moving']:,} 个目标")
    save(fig,"六候选末点在场景轴与速度轴上的方向集中度")
    fig,axes=plt.subplots(1,2,figsize=(10,4.8),layout="constrained")
    for x,(role,name) in enumerate((("train","训练"),("model_val","模型验证"))):
        info=direction["roles"][role]
        ys=[info[k] for k in ("historical","turn","overlap","overlap_same_sign")]
        bars=axes[0].bar(np.arange(4)+(x-.5)*.37,ys,width=.36,label=name)
        axes[0].bar_label(bars,fontsize=8)
    axes[0].set(xticks=range(4),xticklabels=["历史标记","未来方向变化","两者均有","且同侧"],ylabel="目标数")
    axes[0].legend()
    map_stats=direction["roles"]["model_val"]["nearest_cached_segment_on_turns"]
    vals=[map_stats[k]["median_m"] for k in ("anchor","cv","truth")]
    bars=axes[1].bar(["历史锚点","五秒恒速末点","五秒真实末点"],vals,color=["#51758a","#c58646","#537968"])
    axes[1].bar_label(bars,fmt="%.2f",padding=2)
    axes[1].set(ylabel="距已缓存车道段的中位距离（米）",title=f"验证方向变化组 · {map_stats['truth']['eligible']} 个有地图目标")
    fig.suptitle("历史先兆与五秒实际方向分层")
    save(fig,"可见历史方向先兆及冻结地图在五秒末点的覆盖")
    return files


def verify(out):
    from PIL import Image
    statement=read(out/STATUS)
    require(statement["status"]=="verified","该次开发证据未封存")
    for name, digest in statement["files"].items():
        path=out/name
        require(path.resolve().is_relative_to(out.resolve()), "证据路径越界")
        verified(path,digest)
    cv=cv_originals(out/CV_COPY)
    require(check_choices(out/CV_COPY,cv)==35424,"选模原值重复核验不一致")
    figure=read(out/"图表来源与哈希.json")
    for name,digest in figure["sources"].items():
        verified(out/name,digest)
    for image in figure["outputs"]:
        path=verified(out/image["file"], image["sha256"])
        if path.suffix==".svg":
            require(ElementTree.parse(path).getroot().tag.endswith("svg"),"SVG不能解析")
        else:
            with Image.open(path) as bitmap:
                bitmap.verify()
    directions_report=read(out/REPORT)["direction"]
    for seed in SEEDS:
        with np.load(out/f"种子{seed}逐目标六端点方向原值.npz", allow_pickle=False) as data:
            require(len(data["index"])==directions_report["modes"][str(seed)]["moving"],"方向原始行数有误")
            for key,raw in (("scene_resultant","scene_unit"),("target_resultant","target_unit")):
                actual=np.linalg.norm(data[raw].mean(0),axis=-1)
                require(np.allclose(actual,directions_report["modes"][str(seed)][key],rtol=0,atol=1e-12),"方向原始值不同")
    return {"path":str(out),"files":len(statement["files"]),"images":len(figure["outputs"]),
            "index_sha256":sha256(out/STATUS),"report_sha256":sha256(out/REPORT)}


def archive(dataset, source):
    dest=dataset/NODE/"04_开发与复核"/OUT
    if (dest/STATUS).is_file():
        return verify(dest)
    if dest.exists():
        dest=dest.with_name(OUT+"_"+uuid4().hex)
    dest.mkdir(parents=True,exist_ok=False)
    try:
        original=copy_originals(source,dest/CV_COPY)
        rows=check_choices(dest/CV_COPY,original)
        direction=directional_evidence(dataset,dest)
        cv_rows=original["per_seed"]
        report={"status":"verified","run_id":dest.name,"scope":"N21 train/model_val 离线开发诊断",
                "cv_protocol":original["selection_rule"],"cv":original["mean"],"cv_target_seed_rows":rows,
                "cv_rescued":sum(r["strata"]["all"]["rescued"] for r in cv_rows),
                "cv_lost":sum(r["strata"]["all"]["lost"] for r in cv_rows),"source_cv_run":CV_RUN,
                "cv_source_files":CV_HASHES,"direction":direction,"audit_script_sha256":sha256(Path(__file__)),
                "training_updates":0,"forward_passes":0}
        publish(dest/REPORT,report)
        images=plots(dest,original,direction)
        sources={REPORT:sha256(dest/REPORT)}
        sources.update({f"{CV_COPY}/{name}":digest for name,digest in CV_HASHES.items()})
        for name in dest.glob("*.npz"):
            sources[name.name]=sha256(name)
        publish(dest/"图表来源与哈希.json",{"sources":sources,"outputs":images})
        files={p.relative_to(dest).as_posix():sha256(p) for p in sorted(dest.rglob("*")) if p.is_file()}
        publish(dest/STATUS,{"status":"verified","files":files,"copied_original_files":len(CV_HASHES),
                             "source_validation_rows":rows})
        return verify(dest)
    except BaseException as exc:
        publish(dest/"诊断失败.json",{"status":"failed","error":repr(exc)})
        raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root",type=Path,default=Path(os.environ.get("OCCLUACTISAFE_DATASET_ROOT","H:/OccluActiSafeDataset")))
    parser.add_argument("--cv-source",type=Path,default=ORIGINAL)
    parser.add_argument("--apply",action="store_true")
    parser.add_argument("--verify",type=Path,help="只读复核已封存的证据目录")
    args=parser.parse_args()
    if args.verify:
        result=verify(args.verify.resolve())
    elif args.apply:
        result=archive(args.dataset_root.resolve(),args.cv_source.resolve())
    else:
        dest=args.dataset_root.resolve()/NODE/"04_开发与复核"/OUT
        result=verify(dest) if (dest/STATUS).is_file() else {
            "checked_cv_files":len(CV_HASHES),"rows":check_choices(args.cv_source,cv_originals(args.cv_source)),"output":str(dest)}
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
