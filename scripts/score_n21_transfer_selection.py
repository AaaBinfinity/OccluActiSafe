"""只用两个已冻结预测器的输出选择一条轨迹，再独立解封验证标签评分。"""
import argparse
import csv
import json
import os
from pathlib import Path
import statistics
import sys
from uuid import uuid4

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO/"src")]
from scripts.audit_n21_decoder_comparison import CACHE_SHA, DATA_FIELDS
from scripts.audit_n21_endpoint_misses import NODE
from scripts.score_n21_endpoint_trial import strata_for
from occluactisafe.evaluation.hivt_result_audit import N07_SHA, SEEDS, identity, read, require
from occluactisafe.evaluation.prediction_matrix_scores import reference, verified
from occluactisafe.experiments.prediction_matrix import publish
from occluactisafe.prediction.evaluate import sha256

END = "endpoint_supervision"
VEL = "velocity_residual"
NEW = "nearest_velocity_top1"
RUNS = {END: ("n21_rc_comparison_endpoint_supervision_train_6f4be3e293b74a3a885fb8282c1dd1e2",
              "b456a6dcb4912db4d9d11afc50c311f5b3e8882682689ba17a0c659740c18088"),
        VEL: ("n21_rc_comparison_velocity_residual_train_9ae74bb503284c18a80fc244ddaaea14",
              "abff6cecfb29ad8b0a19744d2717a1049aa8b2efacab89421a32fcc6978eaf10")}
N07 = Path("artifacts/节点资料/N07_GRU训练/01_最终结果/last_n07_fcb1259dedf24738a9265586e9f4df38")
SEAL = "三种子选择封存与输入哈希.json"
REPORT = "双模型轨迹选模开发结果.json"
PAIRS = "三种子逐目标单条误差与配对变化.csv"
OUTPUT_INDEX = "双模型选模产物与哈希.json"


def select(ep, el, vp, vl):
    """输入全是历史决定的预测。精确同距按原候选 logit、再按原索引选择。"""
    if ep.ndim != 4 or ep.shape[1:] != (6,50,2) or ep.shape != vp.shape or el.shape != ep.shape[:2] or vl.shape != el.shape:
        raise ValueError("两模型必须同目标、六候选、五十步米制二维预测")
    if not all(np.isfinite(a).all() for a in (ep,el,vp,vl)):
        raise ValueError("预测或logit非有限")
    i = np.arange(len(ep))
    vt = vl.argmax(axis=1)
    delta = np.asarray(ep, dtype=np.float64) - np.asarray(vp[i,vt], dtype=np.float64)[:,None]
    distance = np.linalg.norm(delta, axis=-1).mean(axis=-1)
    eligible = distance == distance.min(axis=1, keepdims=True)
    chosen = np.argmax(np.where(eligible, el, -np.inf), axis=1)
    return dict(chosen=chosen, endpoint_top1=el.argmax(axis=1), velocity_top1=vt, distance_m=distance,
                selected_xy_m=ep[i,chosen])


def freeze(root, out):
    n07 = root / N07
    keys = read(verified(n07/"model_val_targets.json", N07_SHA["model_val_targets.json"]))
    require(len(keys) == len(set(map(identity,keys))) == 11808, "冻结目标原序或唯一性不符")
    recipes, evidence = {}, {}
    for arm,(run,digest) in RUNS.items():
        directory = root/NODE/"02_运行产物"/run
        idx = read(verified(directory/"evidence_index.json",digest))
        meta = read(verified(directory/"manifest.json",idx["manifest.json"]))
        recipes[arm] = meta["contract"]
        require(meta["run_id"]==run and meta["contract"]["recipe"]["comparison_arm"]==arm, "模型训练身份有误")
        evidence[arm] = (directory,idx)
    require(recipes[END]["data"] == recipes[VEL]["data"] and recipes[END]["data"]["cache_sha256"]==CACHE_SHA,
            "模型训练目标和缓存版本不同")
    entries = []
    for seed in SEEDS:
        arrays, sources = {}, {}
        for arm in (END,VEL):
            directory,idx = evidence[arm]
            folder = directory/f"seed_{seed}"
            pred = verified(folder/"validation_predictions.npz",idx[f"seed_{seed}/validation_predictions.npz"])
            weight = verified(folder/"best.pt",idx[f"seed_{seed}/best.pt"])
            with np.load(pred,allow_pickle=False) as npz:
                arrays[arm] = npz["predictions"],npz["logits"]
            sources[arm] = {str(p):sha256(p) for p in (pred,weight,directory/"manifest.json",directory/"evidence_index.json")}
        ep,el = arrays[END]
        require(len(ep)==len(keys), "选模目标分母有变")
        chosen = select(ep,el,*arrays[VEL])
        file = out/f"种子{seed}逐目标选择冻结.npz"
        np.savez_compressed(file,**chosen)
        entries.append(dict(seed=seed,targets=len(keys),sources=sources,file=file.name,sha256=sha256(file)))
    seal = {"status":"frozen_before_future", "seeds":list(SEEDS), "targets_per_seed":len(keys),
            "keys_sha256":N07_SHA["model_val_targets.json"], "sets":entries,
            "rule":"同种子速度残差最高概率轨迹，50步二维欧氏距离均值最小，精确同距取终点监督原logit最大再取最小索引。",
            "candidate_bank":"终点监督原六条米制预测，顺序及全部坐标保持原预测文件身份",
            "source_code_sha256":sha256(Path(__file__)), "training_data":recipes[END]["data"]}
    publish(out/SEAL,seal)
    return sha256(out/SEAL)


def errors(prediction, truth):
    delta = np.linalg.norm(prediction-truth, axis=-1)
    return {"ADE_m":delta.mean(axis=-1), "FDE_m":delta[..., -1], "miss":delta[..., -1] > 2.}


def paired_summary(new, old, mask):
    a, b = new["miss"][mask], old["miss"][mask]
    result = {"targets":len(a),"recovered":int((~a & b).sum()),"newly_missed":int((a & ~b).sum()),
              "both_missed":int((a & b).sum()),"both_hit":int((~a & ~b).sum())}
    for k in ("ADE_m","FDE_m"):
        delta = new[k][mask]-old[k][mask]
        result[k] = {"mean_difference":float(delta.mean()), "lower":int((delta<0).sum()),
                     "equal":int((delta==0).sum()), "higher":int((delta>0).sum())}
    return result


def verdict(new, old):
    require(new["target_seed_pairs"]==old["target_seed_pairs"]==35424, "正式门槛必须比较三个种子的全部目标")
    checks = dict(lower_FDE=new["FDE_m"]<old["FDE_m"], lower_miss=new["misses"]<old["misses"],
                  nonincreasing_ADE=new["ADE_m"]<=old["ADE_m"])
    return {"checks":checks,"additional_single_trajectory_candidate":all(checks.values())}


def evaluate(root, out, expected_seal):
    seal = read(verified(out/SEAL,expected_seal))
    require(seal["status"]=="frozen_before_future" and [x["seed"] for x in seal["sets"]]==list(SEEDS), "三组选择尚未全部封存")
    for x in seal["sets"]:
        verified(out/x["file"],x["sha256"])
    keys, truth = reference(root/N07)
    masks, angle, sources = strata_for(root,seal["training_data"],keys,truth,root/N07)
    masks = {"overall":np.ones(len(keys),bool),**{k:v for k,v in masks.items() if k.startswith("chord_")}}
    scopes = {s:{arm:[] for arm in (END,VEL,NEW)} for s in masks}
    pairs, oracle = [], []
    with (out/PAIRS).open("x",encoding="utf-8-sig",newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("seed",*DATA_FIELDS,"chord_angle_deg","chosen_mode","endpoint_top1","velocity_top1",
                         *(f"{a}_{k}" for a in (END,VEL,NEW) for k in ("ADE_m","FDE_m","miss")),
                         *(f"delta_{k}_vs_{a}" for a in (END,VEL) for k in ("ADE_m","FDE_m")),
                         "six_minADE_m","six_minFDE_m","six_miss"))
        for x in seal["sets"]:
            seed=x["seed"]; arrays={}
            for arm in (END,VEL):
                sources_for_arm = x["sources"][arm]
                for filename,digest in sources_for_arm.items():
                    verified(Path(filename),digest)
                path = next(Path(n) for n in sources_for_arm if Path(n).name=="validation_predictions.npz")
                with np.load(path,allow_pickle=False) as blob:
                    arrays[arm] = blob["predictions"],blob["logits"]
            ep,el = arrays[END]; vp,vl = arrays[VEL]; idx = np.arange(len(keys))
            with np.load(verified(out/x["file"],x["sha256"]),allow_pickle=False) as blob:
                frozen = {k:blob[k] for k in blob.files}
            recalculated = select(ep,el,vp,vl)
            require(recalculated.keys()==frozen.keys() and all(np.array_equal(v,frozen[k]) for k,v in recalculated.items()),
                    "评分阶段复算与先前冻结选择不同")
            choice = frozen["chosen"]; e = frozen["endpoint_top1"]; v = frozen["velocity_top1"]
            vals = {NEW:errors(frozen["selected_xy_m"],truth), END:errors(ep[idx,e],truth), VEL:errors(vp[idx,v],truth)}
            original = errors(ep,truth[:,None])
            # 对照同一候选库的全部六条。把选中项移到首位再求oracle，逐目标精确核验集合不变。
            order = np.argsort(np.arange(6)[None,:]!=choice[:,None],axis=1,kind="stable")
            reordered = errors(ep[idx[:,None],order],truth[:,None])
            mins = {k:original[k].min(axis=1) for k in ("ADE_m","FDE_m","miss")}
            require(all(np.array_equal(mins[k],reordered[k].min(axis=1)) for k in mins), "逐目标六候选oracle有变")
            oracle.append({"seed":seed,"identical_targets":len(idx),"misses":int(mins["miss"].sum()),
                           "minADE_m":float(mins["ADE_m"].mean()),"minFDE_m":float(mins["FDE_m"].mean()),
                           "changed_selection":int((e!=choice).sum())})
            for s,mask in masks.items():
                require(mask.any(), "方向分层为空")
                for a,values in vals.items():
                    misses=int(values["miss"][mask].sum()); n=int(mask.sum())
                    scopes[s][a].append({"seed":seed,"targets":n,"misses":misses,"miss_rate":misses/n,
                                        **{k:float(values[k][mask].mean()) for k in ("ADE_m","FDE_m")}})
                for ref in (END,VEL):
                    pairs.append({"seed":seed,"scope":s,"reference":ref,**paired_summary(vals[NEW],vals[ref],mask)})
            writer.writerows((seed,*(key[k] for k in DATA_FIELDS),angle[i] if np.isfinite(angle[i]) else None,
                              choice[i],e[i],v[i],*(vals[a][k][i] for a in (END,VEL,NEW) for k in ("ADE_m","FDE_m","miss")),
                              *(vals[NEW][k][i]-vals[a][k][i] for a in (END,VEL) for k in ("ADE_m","FDE_m")),
                              *(mins[k][i] for k in ("ADE_m","FDE_m","miss"))) for i,key in enumerate(keys))
    summary = {scope:{a:{"per_seed":p,"target_seed_pairs":sum(r["targets"] for r in p),"misses":sum(r["misses"] for r in p),
                         **{k:statistics.mean(r[k] for r in p) for k in ("ADE_m","FDE_m","miss_rate")}}
                    for a,p in arms.items()} for scope,arms in scopes.items()}
    return {"status":"verified","domain":"TFD model_val","summary":summary,"paired":pairs,"unchanged_oracle":oracle,
            "decision":verdict(summary["overall"][NEW],summary["overall"][END]),
            "selection_seal_sha256":expected_seal,"independent_sources":{**sources,**{str(root/N07/k):v for k,v in N07_SHA.items()
                    if k in ("model_val_cache.npz","model_val_targets.json")}},
            "runtime":"复用原始预测，没有新训练或前向。双模型端到端时延未测。"}


def figures(out, result):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family":["Microsoft YaHei","SimHei","DejaVu Sans"],"axes.unicode_minus":False})
    fig,axes=plt.subplots(1,3,figsize=(12,4.8),layout="constrained")
    arms=(END,NEW,VEL); labels=("终点监督首选","双模型选模","速度残差首选")
    for ax,k,name,mul in zip(axes,("ADE_m","FDE_m","miss_rate"),("五秒全程 ADE（米）","五秒末点 FDE（米）","五秒末点漏预测率（%）"),(1,1,100)):
        for i,seed in enumerate(SEEDS):
            ax.plot(range(3),[mul*result["summary"]["overall"][a]["per_seed"][i][k] for a in arms],"o-",label=f"seed {seed}")
        ax.set_ylabel(name); ax.set_xticks(range(3),labels,rotation=15); ax.grid(axis="y",alpha=.25)
    axes[0].legend(); fig.suptitle("三个冻结种子 · TFD 模型验证 · 每个种子 11,808 个目标")
    files=[]
    for ext in ("png","svg"):
        p=out/("双模型轨迹选模与两种单模型首选."+ext);fig.savefig(p,dpi=160)
        files.append({"file":p.name,"sha256":sha256(p)})
    plt.close(fig)
    publish(out/"图表来源与哈希.json",{"outputs":files,"sources":{p:sha256(out/p) for p in (REPORT,SEAL,PAIRS)}})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root",type=Path,default=Path(os.getenv("OCCLUACTISAFE_DATASET_ROOT","H:/OccluActiSafeDataset")))
    root=parser.parse_args().dataset_root.resolve()
    out=root/NODE/"03_验收证据"/("n21_transfer_selection_"+uuid4().hex)
    out.mkdir(parents=True,exist_ok=False);print(out,flush=True)
    try:
        sealed=freeze(root,out)
        result=evaluate(root,out,sealed)
        publish(out/REPORT,result);figures(out,result)
        print(json.dumps(result["decision"],ensure_ascii=False),flush=True)
    except BaseException as exc:
        publish(out/"运行失败.json",{"status":"failed","error":repr(exc)})
        raise
    finally:
        publish(out/OUTPUT_INDEX,{p.name:sha256(p) for p in sorted(out.iterdir()) if p.is_file()})


if __name__=="__main__":
    main()
