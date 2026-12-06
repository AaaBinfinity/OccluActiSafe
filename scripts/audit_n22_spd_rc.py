"""独立复算 N22 SPD 单侧 RC 与 GRU 的实际结果。IDE 默认只读检查唯一完成的运行。"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from uuid import uuid4
from xml.etree import ElementTree

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO/"src"))
from occluactisafe.evaluation.projection_metrics import records, file_sha
from occluactisafe.prediction.hivt_data import digest_json
from occluactisafe.prediction.spd_window import input_digest

NODE = Path("artifacts/节点资料/N22_预测模型统一比较")
INPUT = "n22_spd_forecast_input_e93492c3efc246c9989aad16755b1bb4"
GRU = "n22_spd_gru_2f43d7aba83b4e8d9414f7274ee54a59"
PROOF = "预测输入与全对象资格核验.json"
PROOF_SHA = "367f517806a7e78ddb7065f3e3da8c4bb69ea2161e47d8658f68182beb2dc731"
GRU_SHA = "b6511b3a734e84a88a56dad33730ea91ce299fafb72331d19df9551717eb2ae1"
REPORT = "SPD实际预测汇总.json"
INDEX = "逐文件哈希.json"
INPUT_SEAL = "两臂因果图输入与负控封存.json"
PRED_SEAL = "开封未来前的三种子全部预测.json"
SEEDS = ("17","29","43")
METRICS = ("ADE_m","FDE_m","minADE_m","minFDE_m","miss")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_bytes())


def verified(path, expected):
    require(file_sha(path) == expected, f"SHA-256 不同：{path}")
    return path


def close(a, b, label, atol=1e-10):
    require(np.shape(a)==np.shape(b) and np.allclose(a,b,rtol=0,atol=atol), label)


def coverage(rows):
    groups = defaultdict(Counter)
    for row in rows:
        rgb, ref, future = (row[k] is not None for k in ("rgb_history","reference_history","future"))
        counts = dict(all_anchor_targets=1, rgb_history=rgb, reference_history=ref, future=future,
                      both_arms_histories=rgb and ref, common_scored=rgb and ref and future,
                      rgb_scored=rgb and future, reference_scored=ref and future,
                      pixel_matched=bool(row["pixel_matched"]), metric_at_anchor=bool(row["metric_at_anchor"]))
        for group in (row["role"], row["role"]+"/"+row["side"]):
            groups[group].update(counts)
            groups[group].update("rejection/"+reason for reason in row["reasons"])
    return {group:dict(counts) for group,counts in groups.items()}


def fixture():
    both=dict(role="dev",side="vehicle-side",rgb_history=0,reference_history=0,future=[[0,0]],
              pixel_matched=True,metric_at_anchor=True,reasons=[])
    missing={**both,"rgb_history":None,"metric_at_anchor":False,"reasons":["rgb/incomplete_50_history"]}
    item=coverage([both,missing])["dev"]
    require((item["all_anchor_targets"],item["common_scored"],item["rgb_scored"],item["reference_scored"])==(2,1,1,2),
            "两个目标一个感知缺失的夹具未通过")


def score_seed(directory, report, seed, truth, meta):
    info = report["forward"][seed]
    with np.load(verified(directory/info["path"],info["prediction_sha256"]),allow_pickle=False) as cache:
        xy=cache["predictions_world_xy_m"]
        logits=cache["logits"]
    require(xy.shape==(1380,6,50,2) and logits.shape==(1380,6) and
            np.isfinite(xy).all() and np.isfinite(logits).all(), "完整预测/原权重 logits 不符")
    results=defaultdict(list)
    detail=records(directory/f"种子{seed}_全目标逐臂评分与拒绝.jsonl")
    rows_scored=0
    for index,(row,actual) in enumerate(zip(truth,detail,strict=True)):
        require(index==actual["index"] and row["gt_track_id"]==actual["id"] and
                all(row[k]==actual[k] for k in ("key","token","type","reasons","rgb_history","reference_history")),
                "原目标或拒绝原因被替换")
        ids={arm:row[arm+"_history"] for arm in ("rgb","reference") if row[arm+"_history"] is not None}
        arms=ids.keys() if row["future"] is not None else set()
        require(set(arms)==set(actual["metrics"]), "缺失/可评的单侧目标被改变")
        for arm in arms:
            i=ids[arm]
            require(meta[i]["arm"]==arm and meta[i]["key"]==row["key"] and
                    meta[i]["source_track_id"]==row["pixel_track_id" if arm=="rgb" else "gt_track_id"],
                    "原历史与后验对应的物理身份有误")
            error=xy[i]-np.asarray(row["future"], dtype=float)[None]
            dist=np.sqrt((error*error).sum(axis=-1))
            ade=dist.mean(axis=1)
            fde=dist[:,-1]
            mode=logits[i].argmax()
            values=(ade[mode], fde[mode], ade.min(), fde.min(), int(fde.min()>2.0))
            close(values,[actual["metrics"][arm][m] for m in METRICS],"逐目标 5 项评分不同")
            rows_scored+=1
            for group in (row["role"],row["role"]+"/"+row["side"]):
                results[group+"/"+arm+"_scored"].append(values)
                if len(arms)==2:
                    results[group+"/"+arm+"_common"].append(values)
    declared=report["metrics"][seed]
    require(set(results)==set(declared),"实测分层键不同")
    means={}
    for group,items in results.items():
        x=np.asarray(items)
        mean=x.mean(axis=0)
        close(mean,[declared[group][m] for m in METRICS],f"分组 {group} 五项平均值不同")
        require(declared[group]["targets"]==len(x) and declared[group]["misses"]==int(x[:,-1].sum()),
                f"分组 {group} 的目标或漏预测计数不同")
        means[group]=dict(targets=len(x),**dict(zip(METRICS,mean.tolist())))
    return means,rows_scored


def verify_graphs(root, out, source, proof, meta):
    seal=read(out/INPUT_SEAL)
    require(seal["status"]=="sealed" and seal["real_inputs"]==len(meta)==1380,"因果图封存或分母有误")
    for name,digest in seal["sources"].items():
        verified(out/name,digest)
    audit=list(records(out/"逐输入单源图与来源.jsonl"))
    by_id={r["index"]:r for r in audit}
    require(len(by_id)==len(audit)==1380,"缺失或重复图来源行")
    ordered="\n".join(by_id[i]["graph_sha256"] for i in range(len(meta)))
    require(hashlib.sha256(ordered.encode("ascii")).hexdigest()==seal["ordered_graph_sha256"],"全量图串联次序不同")
    directory=root/"artifacts/节点资料"
    dev=directory/"N18_相机标定与视频融合/02_运行产物/n18_projection_98c4d5180e5b4ec090083766a21ea249/spd"
    scaler=directory/"N21_可靠性时空图预测/02_运行产物/n21_tfd_input_20261206_v1/manifest.json"
    locations={"n22_receipt":source/PROOF,"input_ledger":source/"逐个预测输入及真实来源.jsonl",
               "n21_scaler_manifest":scaler,"development_clock":dev/"逐帧双侧时钟与内外参.jsonl",
               "development_projection":dev/"真实像素轨迹与投影审计.jsonl","validation_clock":source/"独立验证逐框实际标定与定位.jsonl",
               "reference_sources":source/"实际读取的SPD标定与标签哈希.json"}
    sources={}
    for arm, files in seal["input_source_identities"].items():
        for name,h in files.items():
            items=({root/"V2X-Seq-SPD/V2X-Seq-SPD/maps"/(site+".json"):v for site,v in h.items()}
                   if name=="maps" else {locations[name]:h})
            for path, expected in items.items():
                require(sources.setdefault(path,expected)==expected, f"{arm} 的输入来源哈希与另一臂冲突")
    for path,expected in sources.items():
        verified(path,expected)
    both=set()
    seen_point_count=0
    keys=("arm","side","role","key","source_track_id")
    with np.load(verified(source/"独立两臂历史输入.npz",proof["checksums"]["独立两臂历史输入.npz"]),allow_pickle=False) as z:
        original={k:z[k] for k in z.files}
    for chunk in seal["chunks"]:
        with np.load(verified(out/chunk["file"],chunk["sha256"]),allow_pickle=False) as z:
            block={k:z[k] for k in z.files}
        require(all(len(v)==len(chunk["indices"]) for v in block.values()),"缺少图块内的行")
        for j,i in enumerate(chunk["indices"]):
            r=meta[i]
            rec=by_id[i]
            s=rec["source"]
            g={k:v[j:j+1] for k,v in block.items()}
            require(i not in both and i==r["index"] and all(rec[k]==r[k] for k in keys),"原图索引重复或关联错误")
            both.add(i)
            require(input_digest(g)==s["graph_sha256"]==rec["graph_sha256"] and
                    input_digest({k:v[i] for k,v in original.items()})==r["input_sha256"]==
                    rec["original_history_sha256"]==s["original_input_sha256"], "原历史或 RC 输入图逐行哈希不同")
            slot={"vehicle-side":0,"infrastructure-side":1}[r["side"]]
            anchor=r["capture_us"]
            cutoff=r["cutoff_source_replay_us"] if r["arm"]=="rgb" else anchor
            require(s["anchor_us"]==anchor and s["eligibility_cutoff_us"]==cutoff and
                    0<=anchor-r["pose_source"]["pose_us"]<=200000 and
                    s["source_slot"]==slot and not g["state_mask"][...,1-slot].any(),"位姿、来源或采集截止不符")
            require(s["history_sha256"]==digest_json(s["actor_history"]) and
                    s["chosen_track_ids"]==[t["track_id"] for t in s["actor_history"]] and
                    s["chosen_track_ids"][0]==r["source_track_id"],"当前目标、邻居或原始测量来源不同")
            require(len(set(s["chosen_track_ids"]))==len(s["chosen_track_ids"])<=9 and
                    g["agent_mask"].sum()==len(s["chosen_track_ids"]),"图内身份冲突或目标数量不同")
            require(0<len(s["lane_segment_indices"])<=32 and g["lane_mask"].sum()==2*len(s["lane_segment_indices"]),
                    "没有地图证据或车道段数错误")
            world0=np.asarray(r["history"][-1]["xy_m"])
            yaw=r["pose"][2]
            rot=np.array([[np.cos(yaw),-np.sin(yaw)],[np.sin(yaw),np.cos(yaw)]])
            close(g["target_origin"][0],(world0-r["pose"][:2])@rot,"目标原点与自车局部系不符",1e-7)
            for a,actor in enumerate(s["actor_history"]):
                hist=actor["history"]
                captures=np.array([e["capture_us"] for e in hist])
                slots=np.array([e["slot"] for e in hist])
                valid=np.flatnonzero(g["observed_mask"][0,a,:,slot])
                require(np.array_equal(valid,slots) and (np.diff(captures)>0).all() and
                        np.max(np.abs(captures-(anchor+(slots-49)*100000)))<=40000 and
                        captures[-1]==anchor and all(e["capture_us"]<=e["available_us"]<=cutoff and
                        e["frame"].rsplit("_",1)[0]==r["key"].rsplit("_",1)[0] for e in hist),
                        "历史混入其他相机/序列、晚到观测或未来")
                close(g["sample_dt"][0,a,slots[1:],slot],np.diff(captures)*1e-6,"采集 dt 不符",1e-6)
                close(g["anchor_position"][0,a],(np.asarray(hist[-1]["xy_m"])-world0)@rot,"邻车锚点坐标不符",1e-5)
                if a==0:
                    for v,p in zip(hist,r["history"],strict=True):
                        require((v["frame"],v["capture_us"],v["available_us"])==
                                (p["frame"],p["capture_us"],p["source_available_us"]), "原冻结目标历史时间发生改变")
                    close([v["xy_m"] for v in hist],[p["xy_m"] for p in r["history"]],"原目标历史坐标不同",1e-8)
                seen_point_count+=len(hist)
    require(sorted(both)==list(range(1380)), "图输入冻结顺序不完整")
    return seal,seen_point_count


def audit(root, out):
    fixture()
    base=root/NODE/"02_运行产物"
    source=base/INPUT
    gru=base/GRU
    require(out.parent==base and re.fullmatch(r"n22_spd_rc_[0-9a-f]{32}",out.name),"须给出实际 RC 运行")
    idx=read(out/INDEX)
    require(set(idx)=={p.name for p in out.iterdir() if p.is_file() and p.name!=INDEX},"封存文件不齐或有未登记文件")
    for name,h in idx.items():
        verified(out/name,h)
    report=read(out/REPORT)
    proof=read(verified(source/PROOF,PROOF_SHA))
    prior=read(verified(gru/REPORT,GRU_SHA))
    meta=list(records(verified(source/"逐个预测输入及真实来源.jsonl",proof["checksums"]["逐个预测输入及真实来源.jsonl"])))
    seal,points=verify_graphs(root,out,source,proof,meta)
    pred=read(verified(out/PRED_SEAL,report["prediction_seal_sha256"]))
    require(report["status"]=="completed" and pred["status"]=="frozen_before_future" and
            pred["graph_index_sha256"]==file_sha(out/INPUT_SEAL) and pred["forward"]==report["forward"] and
            report["inputs_sha256"]==prior["inputs_sha256"]==PROOF_SHA and
            pred["samples"]==4140 and pred["additional_negative_control_forwards"]==18,"未来开封前的预测回执不全")
    for seed in SEEDS:
        row=pred["forward"][seed]
        require(row["inputs"]==1380 and row["batches"]==22 and
                set(row["future_replacement"])==set(seal["negative_control"]) and len(row["future_replacement"])==3,
                "缺少输入、实际前向或按组负控")
        for group,control in row["future_replacement"].items():
            check=seal["negative_control"][group]
            require(control["identical"] is True and control["controlled_cuda_forwards"]==2 and
                    (control["index"],control["input_sha256"])==(check["index"],check["input_sha256"]),
                    "替换未来的输入与三种子前向不对应")
    training=root/"artifacts/节点资料/N21_可靠性时空图预测/02_运行产物/n21_rc_comparison_endpoint_supervision_train_6f4be3e293b74a3a885fb8282c1dd1e2"
    train_index=read(verified(training/"evidence_index.json",report["training_index_sha256"]))
    for seed in SEEDS:
        name=f"seed_{seed}/best.pt"
        require(train_index[name]==pred["forward"][seed]["weight_sha256"],"原终点监督权重身份不同")
        verified(training/name,train_index[name])
    target_file="全锚点目标配对与离线未来.jsonl"
    truth=list(records(verified(source/target_file,proof["checksums"][target_file])))
    cov=coverage(truth)
    require(cov==proof["coverage"]==report["coverage"]==prior["coverage"] and len(truth)==8900,
            "完整目标资格、失败样本或共同分母不符")
    dev="known_site_development"
    require([(cov[r]["all_anchor_targets"],cov[r]["common_scored"]) for r in (dev,"model_val")]
            ==[(6305,149),(2595,0)],"独立与开发域目标分母变化")
    result={}
    count={}
    for name,directory,info in (("RC-STGT",out,report),("GRU",gru,prior)):
        result[name]={}
        for seed in SEEDS:
            result[name][seed],count[name]=score_seed(directory,info,seed,truth,meta)
    compared=report["same_target_model_comparison"]
    for model,models in result.items():
        require(set(compared)==set(models["17"]),"同目标模型比较的分层缺失")
        for scope,value in compared.items():
            for metric in METRICS:
                parts=[models[s][scope][metric] for s in SEEDS]
                field=value[model][metric]
                close(parts,field["values"],"同锚点三种子比较原值不符")
                close([np.mean(parts),np.std(parts,ddof=1)], [field["mean"],field["sample_sd"]],"跨种子平均或样本标准差不符")
    graph=read(out/"图表来源与哈希.json")
    for name,h in graph["sources"].items():
        verified(out/name,h)
    for entry in graph["outputs"]:
        path=verified(out/entry["file"],entry["sha256"])
        for ref in entry["sources"]:
            require(ref in graph["sources"] or ref in idx,"图依赖未封存")
        if path.suffix==".png":
            with Image.open(path) as image: image.load()
        elif path.suffix==".svg":
            require(ElementTree.parse(path).getroot().tag.endswith("}svg"),"SVG 格式不符")
        else:
            raise ValueError("意外图格式")
    common=[r for r in truth if r["rgb_history"] is not None and r["reference_history"] is not None and r["future"] is not None]
    return {"status":"verified","run":str(out),"run_index_sha256":file_sha(out/INDEX),
            "report_sha256":file_sha(out/REPORT),"source_file_sha256":file_sha(Path(__file__)),
            "verified_run_files":len(idx),"decoded_images":len(graph["outputs"]),"frozen_inputs":len(meta),
            "audited_actor_observations":points,"all_anchor_targets":len(truth),"coverage":cov,
            "known_site_common_target_anchors":len(common),"common_sequences":len({r["sequence"] for r in common}),
            "common_side_sequence_tracks":len({(r["side"],r["sequence"],r["gt_track_id"]) for r in common}),
            "recalculated_target_rows_per_seed_model":len(truth),"scored_arms_per_seed_model":count,
            "negative_control_forwards":18,"metrics":result,"checked_two_target_fixture":True}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root",type=Path,default=Path(os.getenv("OCCLUACTISAFE_DATASET_ROOT","H:/OccluActiSafeDataset")))
    parser.add_argument("--run",type=Path,help="已完成实际运行的目录名或绝对路径")
    parser.add_argument("--action",choices=("check","record"),default="check")
    args=parser.parse_args()
    root=args.dataset_root.resolve(strict=True)
    base=root/NODE/"02_运行产物"
    if args.run is None:
        matches=[p for p in base.glob("n22_spd_rc_*") if (p/INDEX).is_file() and (p/REPORT).is_file()]
        require(len(matches)==1, f"完成的 RC 运行数为 {len(matches)}，请核对实际 --run")
        source=matches[0]
    else:
        source=(base/args.run).resolve(strict=True)
    value=audit(root,source)
    if args.action=="record":
        directory=root/NODE/"03_验收证据"/("n22_spd_rc_audit_"+uuid4().hex)
        directory.mkdir(parents=True,exist_ok=False)
        report=directory/"双臂三种子预测与图来源独立核验.json"
        report.write_text(json.dumps(value,ensure_ascii=False,allow_nan=False,indent=2)+"\n",encoding="utf-8")
        print(directory, file_sha(report))
    print(value["status"], value["verified_run_files"], value["decoded_images"], value["all_anchor_targets"])


if __name__=="__main__":
    main()
