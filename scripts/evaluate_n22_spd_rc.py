"""用冻结的 N21 终点监督权重独立评估 N22 SPD 历史。IDE 默认只核对来源。"""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import statistics
import sys
from time import perf_counter
from uuid import uuid4

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts"), str(REPO)]
from evaluate_n22_spd_forecasts import plots, score
from occluactisafe.evaluation.projection_metrics import file_sha, json_line, records
from occluactisafe.evaluation.spd_forecast import coverage
from occluactisafe.evaluation.spd_forecast_sources import verified
from occluactisafe.experiments.detector_server import execution_lock
from occluactisafe.experiments.prediction_matrix import publish
from occluactisafe.prediction.rc_inference import load_rc_for_inference
from occluactisafe.prediction.rc_train import device_inputs
from occluactisafe.prediction.spd_window import Point, input_digest, world

NODE = Path("artifacts/节点资料/N22_预测模型统一比较")
INPUT = NODE / "02_运行产物/n22_spd_forecast_input_e93492c3efc246c9989aad16755b1bb4"
TRAIN = Path("artifacts/节点资料/N21_可靠性时空图预测/02_运行产物/n21_rc_comparison_endpoint_supervision_train_6f4be3e293b74a3a885fb8282c1dd1e2")
GRU = NODE / "02_运行产物/n22_spd_gru_2f43d7aba83b4e8d9414f7274ee54a59"
PROOF = "预测输入与全对象资格核验.json"
LEDGER = "逐个预测输入及真实来源.jsonl"
HISTORY = "独立两臂历史输入.npz"
FUTURE = "全锚点目标配对与离线未来.jsonl"
GRAPH = "逐输入单源图与来源.jsonl"
REPORT = "SPD实际预测汇总.json"
INPUT_SEAL = "两臂因果图输入与负控封存.json"
PRED_SEAL = "开封未来前的三种子全部预测.json"
INDEX = "逐文件哈希.json"
INPUT_HASH = "367f517806a7e78ddb7065f3e3da8c4bb69ea2161e47d8658f68182beb2dc731"
TRAIN_HASH = "b456a6dcb4912db4d9d11afc50c311f5b3e8882682689ba17a0c659740c18088"
GRU_HASH = "b6511b3a734e84a88a56dad33730ea91ce299fafb72331d19df9551717eb2ae1"
WEIGHTS = {17:"098fe92502c568af47544c3d69362440e74262c17266e70492b7cc1d8a168a5a",
           29:"b0ffc992d48b5f443fc3d1afde09d1fa7461d3cf93aac4a831d26bc5e52d6b51",
           43:"fe56081d61b4ec020639a3bc865437767696560c9f49db86ef91d38a478cf869"}
DEV = "known_site_development"
VAL = "model_val"
GROUPS = {DEV+"/rgb":480, DEV+"/reference":758, VAL+"/reference":142}
GRAPH_HASH = "e10ab8ab2a6f052380dab18c630d366016fdc5b4f3eaf7edae3a557316837d41"
BATCH = 64


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(path):
    return json.loads(Path(path).read_bytes())


def preflight(root):
    proof = read(verified(root/INPUT/PROOF, INPUT_HASH))
    index = read(verified(root/TRAIN/"evidence_index.json", TRAIN_HASH))
    manifest = read(verified(root/TRAIN/"manifest.json", index["manifest.json"]))
    recipe = manifest["contract"]["recipe"]
    require((recipe["comparison_arm"], recipe["decoder"], recipe["endpoint_loss_weight"], recipe["num_modes"],
             recipe["future_steps"], recipe["future_dt_s"]) == ("endpoint_supervision","velocity_residual",.25,6,50,.1),
            "冻结 N21 权重的模型、模式或时域不符")
    for seed, sha in WEIGHTS.items():
        name = f"seed_{seed}/best.pt"
        require(index[name] == sha,"训练索引中的最佳权重不同")
        verified(root/TRAIN/name, sha)
    meta = list(records(verified(root/INPUT/LEDGER, proof["checksums"][LEDGER])))
    with np.load(verified(root/INPUT/HISTORY, proof["checksums"][HISTORY]), allow_pickle=False) as ar:
        inputs = {k:ar[k] for k in ar}
    require(proof["status"]=="completed" and proof["sources_by_role"]==GROUPS and
            Counter(r["role"]+"/"+r["arm"] for r in meta) == GROUPS, "1380 个合法输入的冻结来源发生改变")
    for i, r in enumerate(meta):
        require(r["index"]==i and input_digest({k:v[i] for k,v in inputs.items()})==r["input_sha256"],
                "原历史 NPZ 与按源冻结的窗口不符")
    return proof, meta, inputs["categories"], manifest


def future_points(row, category, signature):
    """替换未采集的未来观测；与在线因果适配器共用原轨迹身份。"""
    prefix, base = row["key"].rsplit("_",1)
    samples = []
    for j in range(1,51):
        time_us = row["capture_us"]+100_000*j
        frame = f"{prefix}_{int(base)+j:06d}"
        samples.append((row["source_track_id"], Point(time_us,time_us,(signature*j,-signature*j),category,frame)))
    return samples


def check_graphs(base, replacements):
    reference = input_digest(base)
    digests = [input_digest(v) for v in replacements]
    require(len(digests)==2 and digests==[reference]*2, "只改变未来观测时图输入发生变化")
    return reference


def graph_inputs(root, meta, categories, out):
    from occluactisafe.prediction.spd_rc_graph import SPDGraphSource

    chunks, controls, files, identities = [], {}, {}, {}
    fingerprints=[""]*len(meta)
    neighbors=Counter()
    lane_counts=Counter()
    first = {name:next(r["index"] for r in meta if r["role"]+"/"+r["arm"]==name) for name in GROUPS}
    with (out/GRAPH).open("x", encoding="utf-8") as rows:
        for arm in ("rgb","reference"):
            source = SPDGraphSource(root,arm)
            selected = sorted((r for r in meta if r["arm"] == arm),key=lambda r:(source.frames[r["key"]][2],r["index"]))
            for start in range(0,len(selected),BATCH):
                block = selected[start:start+BATCH]
                arrays = defaultdict(list)
                indices = []
                for r in block:
                    i = r["index"]
                    try:
                        batch, audit = source.graph(r)
                    except (KeyError,ValueError,OSError) as exc:
                        publish(out/"输入图适配失败.json",{"index":i,"key":r["key"],"arm":arm,"role":r["role"],
                            "source_track_id":r["source_track_id"],"original_input_sha256":r["input_sha256"],"reason":repr(exc)})
                        raise
                    require(all(v.shape[:1]==(1,) and v.dtype!=object for v in batch.values()), "单图数组格式错误")
                    graph_sha = input_digest(batch)
                    require(audit["graph_sha256"]==graph_sha and audit["original_input_sha256"]==r["input_sha256"],
                            "同一输入图的两次来源指纹计算不符")
                    fingerprints[i]=graph_sha
                    group = r["role"]+"/"+r["arm"]
                    neighbors[group]+=len(audit["chosen_track_ids"])-1
                    lane_counts[group]+=len(audit["lane_segment_indices"])
                    if i==first[group]:
                        changed = [source.graph(r,extra_points=future_points(r,int(categories[i]),s))[0]
                                   for s in (11.,-359.)]
                        check_graphs(batch,changed)
                        controls[group] = {"index":i,"input_sha256":graph_sha,"graphs":changed}
                    for key, array in batch.items():
                        arrays[key].append(array)
                    indices.append(i)
                    json_line(rows,{"index":i,"key":r["key"],"role":r["role"],"arm":arm,
                                    "side":r["side"],"source_track_id":r["source_track_id"],
                                    "graph_sha256":graph_sha,"original_history_sha256":r["input_sha256"],"source":audit})
                path = out/f"因果输入块_{len(chunks):03d}.npz"
                np.savez_compressed(path,**{k:np.concatenate(values) for k,values in arrays.items()})
                files[path.name] = file_sha(path)
                chunks.append({"file":path.name,"sha256":files[path.name],"indices":indices})
            identities[arm] = source.identities
            del source
    require(sorted(i for c in chunks for i in c["indices"]) == list(range(len(meta))) and controls.keys()==GROUPS.keys(),
            "存在未经合法输入适配的真实窗口或负控来源")
    aggregate=hashlib.sha256("\n".join(fingerprints).encode("ascii")).hexdigest()
    require(aggregate==GRAPH_HASH and sum(neighbors.values())==9417, "原序全部因果图或同侧邻居与独立构图复核不同")
    files[GRAPH] = file_sha(out/GRAPH)
    info = {"status":"sealed","groups":GROUPS,"real_inputs":len(meta),"chunks":chunks,"sources":files,
            "input_source_identities":identities,"ordered_graph_sha256":aggregate,
            "neighbors_by_role_source":dict(neighbors),"map_segments_by_role_source":dict(lane_counts),
            "negative_control":{g:{k:v for k,v in data.items() if k!="graphs"} for g,data in controls.items()}}
    publish(out/INPUT_SEAL, info)
    return chunks,controls


def model_output(model, graph, device):
    value = model(device_inputs(graph,device))
    valid = value["prediction_valid"][:,0]
    pred = value["pred"][:,0]
    logits = value["mode_logits"][:,0]
    require(bool(valid.all()) and tuple(pred.shape[1:])==(6,50,2) and logits.shape==pred.shape[:2] and
            bool(torch.isfinite(pred).all()) and bool(torch.isfinite(logits).all()), "完整输入未得到有效六模态结果")
    return pred.cpu().numpy(), logits.cpu().numpy()


def ordered_graphs(out, chunks, targets):
    """按冻结的模型输入行号还原批顺序；地图构图可按站缓存，执行与评分按原序。"""
    require(sorted(i for chunk in chunks for i in chunk["indices"])==list(range(targets)), "图输入索引有重复或遗漏")
    result={}
    for chunk in chunks:
        indices=chunk["indices"]
        with np.load(verified(out/chunk["file"],chunk["sha256"]),allow_pickle=False) as arrays:
            if result:
                require(set(arrays)==set(result),"图块字段不一致")
            for key in arrays:
                value=arrays[key]
                if key not in result:
                    result[key]=np.empty((targets,*value.shape[1:]),dtype=value.dtype)
                require(result[key].dtype==value.dtype and value.shape==(len(indices),*result[key].shape[1:]),
                        "图块形状或字段类型不同")
                result[key][indices]=value
    return result


def world_predictions(pred, origins, metadata):
    local=pred.astype(np.float64)+origins[:,None,None,:]
    xy=np.stack([world(coords,r["pose"]) for coords,r in zip(local,metadata,strict=True)])
    require(np.isfinite(xy).all(),"世界坐标包含非有限值")
    return xy


def predict(root, manifest, meta, out, chunks, controls):
    if not torch.cuda.is_available():
        raise RuntimeError("SPD 正式预测需要本机可用的 CUDA")
    forward = {}
    all_graphs=ordered_graphs(out,chunks,len(meta))
    lock = root/"artifacts/节点资料/N17_检测器比较/.gpu_0.lock"
    with execution_lock(lock), torch.inference_mode():
        device = torch.device("cuda:0")
        for seed, sha in WEIGHTS.items():
            weight = verified(root/TRAIN/f"seed_{seed}/best.pt",sha)
            model = load_rc_for_inference(weight,manifest,seed=seed).to(device).eval()
            torch.cuda.reset_peak_memory_stats(device)
            start = perf_counter()
            xy = np.empty((len(meta),6,50,2),dtype=np.float64)
            logits = np.empty((len(meta),6),dtype=np.float32)
            calls=0
            for i in range(0,len(meta),BATCH):
                end=min(i+BATCH,len(meta))
                graph = {k:v[i:end] for k,v in all_graphs.items()}
                pred, mode_logits = model_output(model,graph,device)
                xy[i:end] = world_predictions(pred,graph["target_origin"],meta[i:end])
                logits[i:end] = mode_logits
                calls+=1
            torch.cuda.synchronize(device)
            elapsed = perf_counter()-start
            isolation = {}
            for group,control in controls.items():
                a,b = (model_output(model,graph,device) for graph in control["graphs"])
                require(all(np.array_equal(x,y) for x,y in zip(a,b,strict=True)),
                        "真实 RC 在只改变未来的两次预测间发生差异")
                isolation[group] = {"index":control["index"],"input_sha256":control["input_sha256"],
                                    "identical":True,"controlled_cuda_forwards":2}
            p = out/f"种子{seed}_双臂全部六模式预测.npz"
            np.savez_compressed(p,predictions_world_xy_m=xy,logits=logits)
            forward[str(seed)] = {"path":p.name,"prediction_sha256":file_sha(p),"weight_sha256":sha,
                "inputs":len(meta),"batches":calls,"elapsed_s":elapsed,"future_replacement":isolation,
                "peak_allocated_bytes":torch.cuda.max_memory_allocated(device)}
            del model
    return forward


def seal_predictions(out, forward):
    require(set(forward)=={str(s) for s in WEIGHTS}, "缺三个种子预测，不能读取逐目标未来")
    for seed, sha in WEIGHTS.items():
        row = forward[str(seed)]
        require(row["inputs"]==1380 and row["weight_sha256"]==sha and
                set(row["future_replacement"])==set(GROUPS) and all(r["controlled_cuda_forwards"]==2 and
                r["identical"] is True for r in row["future_replacement"].values()), "缺正式全量输入、权重或分来源负控")
        verified(out/row["path"],row["prediction_sha256"])
    path = out/PRED_SEAL
    publish(path,{"status":"frozen_before_future","graph_index_sha256":file_sha(out/INPUT_SEAL),
                  "source_inputs_sha256":INPUT_HASH,"samples":4140,"additional_negative_control_forwards":18,
                  "forward":forward,"sealed_at_utc":datetime.now(timezone.utc).isoformat()})
    return file_sha(path)


def open_scores(root, out, digest, proof, meta):
    sealed = read(verified(out/PRED_SEAL,digest))
    require(sealed["status"]=="frozen_before_future" and sealed["samples"]==4140 and
            sealed["graph_index_sha256"]==file_sha(out/INPUT_SEAL), "三种子因果封存状态不符")
    forward = sealed["forward"]
    for c in forward.values():
        verified(out/c["path"],c["prediction_sha256"])
    rows = list(records(verified(root/INPUT/FUTURE,proof["checksums"][FUTURE])))
    cov = coverage(rows)
    require(len(rows)==8900 and cov==proof["coverage"] and
            [(cov[r]["all_anchor_targets"],cov[r]["common_scored"]) for r in (DEV,VAL)] ==
            [(6305,149),(2595,0)], "缺失目标或共同可评分分母不同")
    for r in rows:
        for arm, identity in (("rgb","pixel_track_id"),("reference","gt_track_id")):
            idx=r[arm+"_history"]
            if idx is not None:
                m=meta[idx]
                require((m["arm"],m["key"],m["source_track_id"],m["role"],m["side"]) ==
                        (arm,r["key"],r[identity],r["role"],r["side"]), "同目标同锚点的离线两臂身份不符")
    return rows,cov,score(out,rows,forward)


def compare_metrics(current, prior):
    scopes = set(current["17"])
    comparisons = {}
    for seed in map(str,WEIGHTS):
        require(set(current[seed]) == set(prior[seed]) == scopes, "与原 GRU 的评分分层不同")
        require(all(current[seed][s]["targets"]==prior[seed][s]["targets"] for s in scopes), "GRU 与 RC 的分母不符")
    for scope in sorted(scopes):
        target = current["17"][scope]["targets"]
        comparisons[scope] = {"targets_per_seed":target,"target_seed_pairs":target*3}
        for name,values in (("RC-STGT",current),("GRU",prior)):
            comparisons[scope][name] = {}
            for metric in ("ADE_m","FDE_m","minADE_m","minFDE_m","miss"):
                parts = [values[str(seed)][scope][metric] for seed in WEIGHTS]
                comparisons[scope][name][metric] = {"values":parts,"mean":statistics.mean(parts),
                                                  "sample_sd":statistics.stdev(parts)}
    return comparisons


def figures(out, rows, meta, summary, inputs):
    import matplotlib.pyplot as plt
    plots(out,rows,meta,summary)
    manifest=read(out/"图表来源与哈希.json")
    for entry in manifest["outputs"]:
        entry["sources"]=[os.path.relpath(inputs / name.split("/",1)[1],out).replace("\\","/")
                          if name.startswith("预测输入目录/") else name for name in entry["sources"]]
    pairs=((DEV+"/rgb_common","开发 · RGB"),(DEV+"/reference_common","开发 · 标注"),(VAL+"/reference_scored","验证 · 标注"))
    fig, axes=plt.subplots(1,3,figsize=(12.8,5),layout="constrained")
    measures=(("minADE_m","六候选最小平均误差（米）",1),("FDE_m","最高概率终点误差（米）",1),
              ("miss","六候选均偏离终点超过 2 米（%）",100))
    for ax,(field,label,factor) in zip(axes,measures,strict=True):
        for j,(model,color) in enumerate((("GRU","#9e613c"),("RC-STGT","#136b89"))):
            y=[summary["same_target_model_comparison"][s][model][field]["mean"]*factor for s,_ in pairs]
            x=np.arange(len(pairs))+(j-.5)*.34
            ax.bar(x,y,.32,color=color,label=model,alpha=.72)
            for col,(s,_) in enumerate(pairs):
                dots=summary["same_target_model_comparison"][s][model][field]["values"]
                ax.scatter(x[col]+np.array([-.045,0.,.045]),np.asarray(dots)*factor,s=13,color=color)
        ax.set(xticks=range(3),xticklabels=[f"{name}\nn={summary['same_target_model_comparison'][s]['targets_per_seed']}"
                                            for s,name in pairs],ylabel=label)
        ax.grid(axis="y",alpha=.18)
    axes[0].legend()
    fig.suptitle("冻结三种子 · 柱为均值，点为种子实测 · 验证 RGB 共同分母为 0")
    for ext in ("png","svg"):
        path=out/("两种预测器在相同五秒目标上的误差与漏预测率."+ext)
        fig.savefig(path,dpi=160)
        manifest["outputs"].append({"file":path.name,"sha256":file_sha(path),"sources":[REPORT]})
    plt.close(fig)
    manifest["sources"]={REPORT:file_sha(out/REPORT),PRED_SEAL:file_sha(out/PRED_SEAL),
                         os.path.relpath(inputs/LEDGER,out).replace("\\","/"):file_sha(inputs/LEDGER),
                         os.path.relpath(inputs/FUTURE,out).replace("\\","/"):file_sha(inputs/FUTURE)}
    publish(out/"图表来源与哈希.json",manifest)


def run_path(root, selected):
    parent=(root/NODE/"02_运行产物").resolve()
    dest=(parent / selected).resolve()
    require(dest.parent==parent and re.fullmatch(r"n22_spd_rc_[0-9a-f]{32}",dest.name), "须使用 N22 实际运行目录或运行 ID")
    return dest


def verify_run(out):
    index=read(out/INDEX)
    for name,digest in index.items():
        require(Path(name).name==name,"实际运行索引包含越界文件名")
        verified(out/name,digest)
    report=read(out/REPORT)
    seal=read(verified(out/PRED_SEAL,report["prediction_seal_sha256"]))
    require(report["status"]=="completed" and seal["status"]=="frozen_before_future" and report["forward"]==seal["forward"]
            and seal["samples"]==4140 and report["inputs_sha256"]==INPUT_HASH,"完成状态或冻结预测不同")
    return {"status":"verified","run":str(out),"files":len(index),"index_sha256":file_sha(out/INDEX)}


def source_hashes():
    filenames = ("scripts/evaluate_n22_spd_rc.py","scripts/evaluate_n22_spd_forecasts.py",
                 "src/occluactisafe/prediction/spd_rc_graph.py","src/occluactisafe/prediction/spd_window.py",
                 "src/occluactisafe/prediction/rc_inference.py","src/occluactisafe/prediction/rc_stgt.py",
                 "src/occluactisafe/prediction/rc_train.py","src/occluactisafe/prediction/hivt_data.py",
                 "src/occluactisafe/prediction/rc_lane_relations.py","src/occluactisafe/evaluation/spd_forecast.py")
    return {name:file_sha(REPO/name) for name in filenames}


def run(root, action="check", selected=None):
    proof,meta,categories,manifest = preflight(root)
    dest = run_path(root,selected) if selected is not None else None
    if action == "check":
        if dest is not None:
            return verify_run(dest)
        return {"status":"checked","sources":GROUPS,"weights":WEIGHTS,"inputs_sha256":INPUT_HASH,
                "scope":"校验既有历史和权重身份，尚未打开逐目标未来或调用模型"}
    if action != "evaluate":
        raise ValueError("操作仅支持 check、evaluate")
    out=dest or root/NODE/"02_运行产物"/("n22_spd_rc_"+uuid4().hex)
    out.mkdir(parents=True,exist_ok=False)
    print(out,flush=True)
    try:
        started=datetime.now(timezone.utc).isoformat()
        code=source_hashes()
        publish(out/"冻结运行输入与源码.json",{"started_at_utc":started,"run_id":out.name,"source_sha256":code,
                "weights":WEIGHTS,"training_index_sha256":TRAIN_HASH,"original_spd_inputs_sha256":INPUT_HASH,
                "graph_sha256":GRAPH_HASH,"target_batches":BATCH,"groups":GROUPS,"training_updates":0})
        chunks,controls = graph_inputs(root,meta,categories,out)
        forward = predict(root,manifest,meta,out,chunks,controls)
        frozen = seal_predictions(out,forward)
        rows,cov,metrics = open_scores(root,out,frozen,proof,meta)
        baseline=read(verified(root/GRU/REPORT,GRU_HASH))
        require(baseline["inputs_sha256"]==INPUT_HASH and baseline["coverage"]==cov,"GRU 不是相同原始窗口")
        summary = {"status":"completed","method":"N21 endpoint_supervision","inputs":str(root/INPUT),
                   "inputs_sha256":INPUT_HASH,"input_groups":GROUPS,"prediction_seal_sha256":frozen,
                   "graph_manifest_sha256":file_sha(out/INPUT_SEAL),"training_index_sha256":TRAIN_HASH,
                   "gru_report_sha256":GRU_HASH,"forward":forward,"metrics":metrics,"coverage":cov,
                   "same_target_model_comparison":compare_metrics(metrics,baseline["metrics"]),
                   "python":platform.python_version(),"os":platform.platform(),"torch":torch.__version__,
                   "cuda":torch.version.cuda,"cudnn":torch.backends.cudnn.version(),"device":torch.cuda.get_device_name(0),
                   "started_at_utc":started,"scored_at_utc":datetime.now(timezone.utc).isoformat(),
                   "training_updates":0,"source_sha256":code,
                   "scope":"SPD 单源图的开放环零样本对照。N18 原定位超限。亦庄08 RGB 米制窗与共同可评分分母均为0。"}
        publish(out/REPORT,summary)
        figures(out,rows,meta,summary,root/INPUT)
        publish(out/INDEX,{p.name:file_sha(p) for p in sorted(out.iterdir()) if p.is_file()})
        verify_run(out)
        return {"status":"completed","run":str(out),"report_sha256":file_sha(out/REPORT),"index_sha256":file_sha(out/INDEX)}
    except BaseException as exc:
        publish(out/"运行失败.json",{"status":"failed","error":repr(exc)})
        raise


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dataset-root",type=Path,default=Path(os.getenv("OCCLUACTISAFE_DATASET_ROOT","H:/OccluActiSafeDataset")))
    cli.add_argument("--action",choices=("check","evaluate"),default="check")
    cli.add_argument("--run",type=Path,help="指定该节点内的运行 ID 或绝对路径，check 复核、evaluate 只创建新目录")
    args=cli.parse_args()
    print(json.dumps(run(args.dataset_root.resolve(strict=True),args.action,args.run),ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
