"""封存 N21 输入后，逐时与独立官方合并对照比对身份；不进入模型或配对器。"""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import polars as pl
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from prepare_n21_data import default_locations,output_root,write_json,file_sha,same_episode
from occluactisafe.prediction.rc_data import RCData, STEPS


def _valid_id(value):
    return value is not None and value not in ("","-1","None","null")


def score_identities(car_ids,road_ids,encoded,references):
    """一行一个车目标的当格来源 ID；缺少参考、歧义、不同、未配均单列。"""
    matched={}
    reverse=defaultdict(set)
    for frame,car,road in references:
        if not (_valid_id(car) and _valid_id(road)):
            continue
        matched.setdefault((car,frame),set()).add(road)
        reverse[(road,frame)].add(car)
    counts=Counter()
    for i,car in enumerate(car_ids):
        for j,idx in enumerate(encoded[i]):
            pred=road_ids[int(idx)-1] if idx else None
            truth=matched.get((car,j),set())
            if not truth:
                if pred is not None:
                    counts["accepted_without_reference"]+=1
                continue
            if len(truth)!=1 or len(reverse[(next(iter(truth)),j)])!=1:
                counts["ambiguous_published_reference"]+=1
                if pred is not None:
                    counts["accepted_with_ambiguous_reference"]+=1
                continue
            counts["unambiguous_published_target_times"]+=1
            if pred is None:
                counts["reference_pair_not_accepted"]+=1
            elif pred in truth:
                counts["accepted_agrees"]+=1
            else:
                counts["accepted_disagrees"]+=1
    return counts


def compare_one(args):
    row,enc,root,registered,role=args
    if row["road_file"] is None:
        return {"index":row["index"],"source_file":row["vehicle_file"],"status":"single_source_or_unregistered"}
    src=row["vehicle_file"]
    ref=src.replace("/vehicle-trajectories/","/cooperative-trajectories/")
    if ref not in registered or not same_episode(registered[src],registered[ref],role):
        return {"index":row["index"],"source_file":src,"status":"missing_registered_reference",
                "accepted_without_reference":int((enc>0).sum())}
    path=root/ref
    raw=path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=registered[ref]["sha256"]:
        raise ValueError(f"独立官方合并表身份改变：{path}")
    frame=pl.read_csv(raw,columns=["timestamp","car_side_id","road_side_id"],schema_overrides={
        "timestamp":pl.Float64,"car_side_id":pl.String,"road_side_id":pl.String})
    ticks=(frame["timestamp"].to_numpy()-float(registered[src]["start_time"]))*10
    window=(ticks>=-1e-5)&(ticks<=STEPS-1+1e-5)&(np.abs(ticks-np.rint(ticks))<=1e-5)
    records=zip(np.rint(ticks[window]).astype(int),frame["car_side_id"].to_numpy()[window],frame["road_side_id"].to_numpy()[window])
    counts=score_identities(row["actor_ids"],row["road_ids"],enc,records)
    return {"index":row["index"],"source_file":src,"status":"compared","reference":ref,"sha256":registered[ref]["sha256"],**counts}


def audit(root,cache,out):
    n04,_,_,_=default_locations(root)
    report=json.loads((cache/"manifest.json").read_bytes())
    for rel,expected in report["identity"]["assets"].items():
        p=(cache/rel).resolve()
        if not p.is_relative_to(cache.resolve()) or file_sha(p)!=expected:
            raise ValueError(f"N21封存资产哈希不符：{rel}")
    if file_sha(n04/"split_manifest.json")!=report["identity"]["dependencies"]["n04_split_sha256"]:
        raise ValueError("N04物理分组身份不符")
    registered={r["source_file"]:r for r in json.loads((n04/"split_manifest.json").read_bytes())["files"]
                if r["original_split"]=="train" and r["project_role"] in ("train","model_val")}
    out.mkdir(parents=True,exist_ok=False)
    result={}
    with (out/"逐场身份对照.jsonl").open("w",encoding="utf8") as stream:
        for role in ("train","model_val"):
            bank=RCData(cache,role)
            series=np.load(cache/role/"路端原始轨迹索引.npy",mmap_mode="r")
            rows=[json.loads(line) for line in (cache/role/"逐场独立源及配对索引.jsonl").read_bytes().splitlines()]
            if len(rows)!=len(bank):
                raise ValueError("全体场景分母不一致")
            counters=Counter()
            weighted_sum=np.zeros(12)
            measured=np.zeros(12,np.int64)
            for i in range(0,len(bank),32):
                x=bank.inputs(slice(i,i+32))
                source=x["observed_mask"]
                measured+=x["feature_mask"].sum((0,1,2,3))
                weighted_sum+=x["features"].sum((0,1,2,3),dtype=np.float64)
                if (source[:,:,:,1] & ~source[:,:,:,0]).any() or not np.array_equal(source[:,:,:,1],series[i:i+len(source)]!=0):
                    raise ValueError("来源掩码与真实配对发生冲突")
                if np.any(x["feature_mask"][...,9:]) or np.any(x["features"][~x["feature_mask"]]) or np.any(x["age_sec"]):
                    raise ValueError("未知质量、年龄或缺源污染了输入")
                counters["selected_vehicle"]+=int(source[...,0].sum())
                counters["selected_road"]+=int(source[...,1].sum())
                counters["target_vehicle"]+=int(source[:,0,:,0].sum())
                counters["target_road"]+=int(source[:,0,:,1].sum())
                counters["target_anchor_road"]+=int(source[:,0,-1,1].sum())
            if role=="train" and (not np.array_equal(measured,report["identity"]["train_scaler"]["count"]) or
                    np.any(np.abs(weighted_sum/np.maximum(measured,1))>1e-4)):
                raise ValueError("训练归一化有效字段计数/均值不符")
            args=((r,series[i],root/"V2X-Seq-TFD",registered,role) for i,r in enumerate(rows))
            with ThreadPoolExecutor(6) as pool:
                for row in pool.map(compare_one,args):
                    counters[row["status"]]+=1
                    for key in ("accepted_without_reference","ambiguous_published_reference","accepted_with_ambiguous_reference",
                                "unambiguous_published_target_times","reference_pair_not_accepted","accepted_agrees","accepted_disagrees"):
                        counters[key]+=row.get(key,0)
                    stream.write(json.dumps(dict(role=role,**row),separators=(",",":"))+"\n")
            if (counters["selected_road"]!=counters["accepted_agrees"]+counters["accepted_disagrees"]+
                    counters["accepted_without_reference"]+counters["accepted_with_ambiguous_reference"]):
                raise ValueError("每个接受的路端目标格需有唯一审计状态")
            counters["scenes"]=len(rows)
            result[role]=dict(counters)
    summary={"status":"verified","cache_sha256":report["data_sha256"],"coverage":result,
             "per_scene_sha256":file_sha(out/"逐场身份对照.jsonl"),"fit":"train only",
             "reference":"independent offline published fusion-track association; no measured receiver arrivals"}
    write_json(out/"真实双源逐格覆盖与身份核验.json",summary)
    plt.rcParams.update({"font.sans-serif":["Microsoft YaHei","SimHei","DejaVu Sans"],"axes.unicode_minus":False,"svg.fonttype":"none"})
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    x=np.arange(2)
    for i,(role,name) in enumerate((("train","训练"),("model_val","验证"))):
        row=result[role]
        axes[0].bar(x+(i-.5)*.35,[row["target_road"]/row["target_vehicle"]*100,
            row["selected_road"]/row["selected_vehicle"]*100],width=.35,label=name)
        fields=("accepted_agrees","accepted_disagrees","accepted_without_reference","accepted_with_ambiguous_reference")
        axes[1].bar(np.arange(4)+(i-.5)*.35,[row[k]/row["selected_road"]*100 for k in fields],width=.35,label=name)
    axes[0].set(xticks=x,xticklabels=["目标历史","目标与邻车历史"],ylabel="同时有匹配路端观测的格点（%）")
    axes[1].set(xticks=np.arange(4),xticklabels=["相同","不同","缺参考","歧义"],ylabel="全部接受匹配的比例（%）")
    for ax in axes:
        ax.legend()
    fig.suptitle("真实车路观测覆盖与官方合并表事后对照")
    outputs=[]
    for ext in ("png","svg"):
        dest=out/("真实双源覆盖与官方匹配核对."+ext)
        fig.savefig(dest,dpi=155)
        outputs.append({"file":dest.name,"sha256":file_sha(dest),"source":"真实双源逐格覆盖与身份核验.json"})
    plt.close(fig)
    write_json(out/"图表来源与哈希.json",{"source_sha256":file_sha(out/"真实双源逐格覆盖与身份核验.json"),"outputs":outputs})
    print(json.dumps(summary,ensure_ascii=False),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset-root",type=Path,default=Path(os.environ.get("OCCLUACTISAFE_DATASET_ROOT","H:/OccluActiSafeDataset")))
    p.add_argument("--output",type=Path)
    args=p.parse_args()
    r=args.dataset_root.resolve();cache=output_root(r)
    audit(r,cache,args.output or cache.parents[1]/"03_验收证据/n21_source_coverage_20261206")
