"""逐真实输入检查时间独立性、重算每个目标的物理误差，并核查 TFD 真正入模记录。"""
from collections import Counter,defaultdict
import json
import os
from pathlib import Path
from uuid import uuid4
from xml.etree import ElementTree

import numpy as np
from PIL import Image
from prepare_n22_spd_forecasts import ROOT,unique_finished
from occluactisafe.evaluation.projection_metrics import records,file_sha,dump
from occluactisafe.evaluation.spd_forecast_sources import N04,N07,verified


def asset(path,digests):
    return verified(path,digests[path.name])


def used_files(root,times):
    n07=root/N07
    n04=verified(root/N04/"split_manifest.json",times["n04_group_sha256"])
    splits={r["source_file"]:r for r in json.loads(n04.read_bytes())["files"]
            if r["original_split"]=="train" and r["project_role"] in ("train","model_val")}
    digests={"train":"fcab53cf22006bc008e6a638e550a70fad0d078c368d459f7b1dbe7b242b23fc",
             "model_val":"4b1022c7b863b7fc0286864cadae6eca52ff37ac5e122aacec5f83dbad7990b2"}
    locations=defaultdict(list)
    total={}
    for role,digest in digests.items():
        targets=json.loads(verified(n07/(role+"_targets.json"),digest).read_bytes())
        paths=set(r["source_file"] for r in targets)
        total[role]=dict(targets=len(targets),files=len(paths),target_index_sha256=digest)
        for path in paths:
            rec=splits[path]
            if rec["project_role"]!=role:
                raise ValueError("N07 入选目标跨组")
            site=rec["location_id"].split("#")[-1].split("-")[0]
            locations["yizhuang"+site.zfill(2),role].append(rec)
    output=[]
    for s in times["rows"]:
        r={k:s[k] for k in ("role","side","sequence","site","start_s","end_s")}
        for role in digests:
            listed=locations[s["site"],role]
            r[role]=dict(same_site=len(listed),overlap_by_published_interval=[q["source_file"] for q in listed
                if not (float(q["end_time"])<s["start_s"] or float(q["start_time"])>s["end_s"])])
        output.append(r)
    return dict(roles=total,spd_sequences=output,verification="按冻结的真实训练/验证对象来源逐记录核查。",
        limit="发布地点和时间的数值范围可比；未提供跨集统一目标身份或时钟桥，不能证明跨域独立泛化。")


def audit(dataset):
    base=dataset/ROOT
    run=unique_finished(base/"02_运行产物","n22_spd_gru_*","SPD实际预测汇总.json")
    sums=json.loads((run/"逐文件哈希.json").read_bytes())
    report=json.loads(asset(run/"SPD实际预测汇总.json",sums).read_bytes())
    inputs=Path(report["inputs"]);sc=verified(inputs/"预测输入与全对象资格核验.json",report["inputs_sha256"])
    refs=json.loads(sc.read_bytes())["checksums"]
    meta=list(records(asset(inputs/"逐个预测输入及真实来源.jsonl",refs)))
    truth=list(records(asset(inputs/"全锚点目标配对与离线未来.jsonl",refs)))
    for i,r in enumerate(meta):
        ts=np.array([p["capture_us"] for p in r["history"]]);due=r["cutoff_source_replay_us"]
        if not (r["index"]==i and len(ts)==50 and np.all(np.diff(ts)>0) and ts[-1]==r["capture_us"]
                and r["pose_source"]["pose_us"]<=ts[-1] and all(p["capture_us"]<=p["source_available_us"]<=due for p in r["history"])):
            raise ValueError("真实窗口有未来、身份或可用时刻问题")
    all_labels=Counter()
    physical_ids=defaultdict(set)
    for r in truth:
        all_labels[r["role"]]+=1;physical_ids[r["role"]].add((r["side"],r["sequence"],r["gt_track_id"]))
        if r["future"] is not None and not (len(r["future"])==50 and len(r["future_times_us"])==50 and
            min(r["future_times_us"])>r["ts"] and np.all(np.diff(r["future_times_us"])>0)):
            raise ValueError("真实未来要求50个后续时刻")
    proof={}
    for seed,config in report["forward"].items():
        rawrows=list(records(asset(run/f"种子{seed}_全目标逐臂评分与拒绝.jsonl",sums)))
        if len(rawrows)!=len(truth):
            raise ValueError("逐目标拒绝或评分退出分母")
        with np.load(asset(run/config["path"],sums),allow_pickle=False) as npz:
            pred=npz["predictions_world_xy_m"];log=npz["logits"]
        maximum=0.;metrics=defaultdict(list)
        for i,(r,v) in enumerate(zip(truth,rawrows)):
            if (i,r["key"],r["token"],r["reasons"])!=(v["index"],v["key"],v["token"],v["reasons"]):
                raise ValueError("逐目标行身份或拒绝原因变化")
            for a in ("reference","rgb"):
                idx=r[a+"_history"]
                if idx is None or r["future"] is None:
                    if a in v["metrics"]:
                        raise ValueError("缺失未来或历史仍被评分")
                    continue
                if meta[idx]["key"]!=r["key"] or meta[idx]["arm"]!=a or (
                    meta[idx]["source_track_id"]!=(r["pixel_track_id"] if a=="rgb" else r["gt_track_id"])):
                    raise ValueError("同目标同锚点关联不成立")
                distance=np.sqrt(np.square(pred[idx]-r["future"]).sum(axis=2))
                top=int(np.argmax(log[idx])); ade=distance.mean(axis=1);end=distance[:,-1]
                calc=dict(ADE_m=ade[top],FDE_m=end[top],minADE_m=ade.min(),minFDE_m=end.min(),miss=end.min()>2)
                current=v["metrics"][a]
                maximum=max(maximum,*[abs(float(value)-float(current[k])) for k,value in calc.items()])
                if len(v["metrics"])==2:
                    metrics[r["role"]+"/"+a].append(calc["minADE_m"])
        if maximum>1e-10:
            raise ValueError("逐对象误差与独立复算不符")
        proof[seed]=dict(recalculated_target_rows=len(rawrows),max_abs_difference=maximum,
            common={k:dict(n=len(vals),minADE_m=float(np.mean(vals))) for k,vals in metrics.items()})
    pics=json.loads(asset(run/"图表来源与哈希.json",sums).read_bytes())["outputs"]
    for r in pics:
        p=verified(run/r["file"],r["sha256"])
        if p.suffix==".svg":
            ElementTree.parse(p)
        else:
            with Image.open(p) as img: img.verify()
    overlaps=used_files(dataset,json.loads(asset(inputs/"分序列与TFD实际训练记录时间核对.json",refs).read_bytes()))
    out=base/"03_验收证据"/("n22_spd_forecast_audit_"+uuid4().hex)
    out.mkdir(parents=True)
    dump(out/"TFD实际入模来源与SPD逐序列核对.json",overlaps)
    dump(out/"SPD三种子来源坐标误差独立核验.json",dict(status="verified",run=str(run),source_sha256=file_sha(run/"逐文件哈希.json"),
        input_count=len(meta),anchor_targets=dict(all_labels),unique_side_sequence_track={k:len(ids) for k,ids in physical_ids.items()},
        seeds=proof,verified_images=len(pics),cross_dataset_sha256=file_sha(out/"TFD实际入模来源与SPD逐序列核对.json")))
    print(out,flush=True)


if __name__=="__main__":
    audit(Path(os.environ.get("OCCLUACTISAFE_DATASET_ROOT","H:/OccluActiSafeDataset")).resolve(strict=True))
