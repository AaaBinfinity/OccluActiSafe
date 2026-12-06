"""离线检查 N07/N20/N21 共同目标和邻车的原始 TFD 重复 ID，不改模型或输入。"""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import time

from prepare_n21_data import FROZEN,default_locations,file_sha,output_root,write_json
import numpy as np
import polars as pl


def duplicate_groups(raw, actor_ids, start):
    """只检查历史实际选入的对象以及目标未来；第一笔对应 N04 首行优先规则。"""
    frame=pl.read_csv(raw,columns=["timestamp","id","tag","x","y"],schema_overrides={
        "timestamp":pl.Float64,"id":pl.String,"tag":pl.String,"x":pl.Float64,"y":pl.Float64})
    frame=frame.with_row_index("csv_line",offset=2).filter(pl.col("x").is_finite() & pl.col("y").is_finite()
        & pl.col("id").is_in(actor_ids))
    frame=frame.filter(pl.struct("id","timestamp").is_duplicated())
    groups=defaultdict(list)
    for row in frame.iter_rows(named=True):
        value=(row["timestamp"]-start)*10
        tick=round(value)
        if not 0<=tick<100 or abs(value-tick)>1e-5 or (tick>=50 and row["id"]!=actor_ids[0]):
            continue
        groups[row["id"],tick].append([row["csv_line"],row["tag"],row["x"],row["y"]])
    result=[]
    for (actor,tick),rows in groups.items():
        rows.sort(key=lambda r:r[0])
        coords=np.array([r[2:] for r in rows])
        max_distance=float(np.linalg.norm(coords[:,None,:]-coords[None,:,:],axis=-1).max())
        tags={r[1] for r in rows}
        scope="target_future" if tick>=50 else ("target_history" if actor==actor_ids[0] else "neighbor_history")
        result.append({"id":actor,"tick":tick,"scope":scope,"rows":rows,"max_pair_distance_m":max_distance,
            "different_tags":len(tags)>1,"earliest_other_with_target_alternative":rows[0][1]!="TARGET_AGENT" and "TARGET_AGENT" in tags})
    return sorted(result,key=lambda r:(r["scope"],r["id"],r["tick"]))


def one(job):
    rawroot,meta,row=job
    raw=(rawroot/meta["source_file"]).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=meta["sha256"]:
        raise ValueError("TFD 原始车端字节与 N04 不一致："+meta["source_file"])
    dups=duplicate_groups(raw,row["actor_ids"],float(meta["start_time"]))
    return {"index":row["index"],"source_file":meta["source_file"],"sha256":meta["sha256"],
            "target_id":row["actor_ids"][0],"groups":dups}


def audit(root,out):
    started=time.perf_counter()
    n04,_,_,_=default_locations(root)
    frozen=n04/"split_manifest.json"
    if file_sha(frozen)!=FROZEN["n04/split_manifest.json"]:
        raise ValueError("N04 分组指纹不符")
    registered={r["source_file"]:r for r in json.loads(frozen.read_bytes())["files"] if r["original_split"]=="train"
                and r["project_role"] in ("train","model_val") and r["project_input_allowed"]}
    cache=output_root(root)
    stamp=json.loads((cache/"manifest.json").read_bytes())
    if stamp["data_sha256"]!="8b199534fd808a6435cfe6752de4f2242d920e3c2f0b66f5ffe7c41a6257eafe":
        raise ValueError("N21 输入版本变化")
    out.mkdir(parents=True,exist_ok=False)
    path=out/"逐目标重复身份与原始行.jsonl"
    result={}
    with path.open("w",encoding="utf8") as stream:
        for role in ("train","model_val"):
            log=cache/role/"逐场独立源及配对索引.jsonl"
            if file_sha(log)!=stamp["identity"]["assets"][f"{role}/{log.name}"]:
                raise ValueError("上下文索引哈希不符")
            records=[json.loads(line) for line in log.read_bytes().splitlines()]
            ctrs={k:Counter() for k in ("target_history","neighbor_history","target_future")}
            scenes=Counter()
            def jobs():
                for r in records:
                    m=registered[r["vehicle_file"]]
                    if m["project_role"]!=role:
                        raise ValueError("物理组角色不符")
                    yield root/"V2X-Seq-TFD",m,r
            with ThreadPoolExecutor(6) as pool:
                for i,row in enumerate(pool.map(one,jobs())):
                    if row["index"]!=i:
                        raise ValueError("封存对象顺序不同")
                    if row["groups"]:
                        stream.write(json.dumps(dict(role=role,**row),separators=(",",":"))+"\n")
                    affected={k:set() for k in ctrs}
                    for g in row["groups"]:
                        k=g["scope"]
                        stats=ctrs[k]
                        dist=g["max_pair_distance_m"]
                        cond={"duplicate":True,"over_0_1m":dist>.1,"over_1m":dist>1,
                              "different_tags":g["different_tags"],"first_other_target_alternative":g["earliest_other_with_target_alternative"]}
                        for name,ok in cond.items():
                            if ok:
                                stats[name+"_slots"]+=1
                                affected[k].add(name)
                        stats["max_pair_distance_m"]=max(stats["max_pair_distance_m"],dist)
                    for k,flags in affected.items():
                        for name in flags:
                            ctrs[k][name+"_scenes"]+=1
                    for name in set.union(*affected.values()):
                        scenes[name]+=1
                    if (i+1)%5000==0:
                        print(role,i+1,"个目标已核对",flush=True)
            stats=stamp["coverage"][role]
            denominators=dict(target_history=50*len(records),target_future=50*len(records),
                neighbor_history=stats["selected_vehicle_observations"]-50*len(records))
            result[role]={"targets":len(records),"affected_scenes":dict(scenes),"scopes":{
                k:{"observation_slots":denominators[k],**v} for k,v in ctrs.items()}}
    output={"status":"verified","scope":"按冻结样本计数，50格历史车端目标及实际入模邻车、50格未来监督目标。",
            "policy":"同一侧同一原始时间和 ID 若多笔有限 XY，则 N04 按源文件 CSV 行序保留第一笔。",
            "geometry":"最大两两欧氏间距（米）；不同角色或不同位置均记录，不解释为已确定的物理身份。",
            "source_row_columns":["csv_line","tag","world_x_m","world_y_m"],"roles":result,
            "cache_sha256":stamp["data_sha256"],"n04_split_sha256":file_sha(frozen),"cases_sha256":file_sha(path),
            "elapsed_s":time.perf_counter()-started}
    write_json(out/"同源重复身份全量核验.json",output)
    print(json.dumps(output,ensure_ascii=False),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset-root",type=Path,default=Path(os.environ.get("OCCLUACTISAFE_DATASET_ROOT","H:/OccluActiSafeDataset")))
    p.add_argument("--output",type=Path)
    args=p.parse_args()
    base=args.dataset_root.resolve()
    audit(base,args.output or output_root(base).parents[1]/"03_验收证据/n21_duplicate_ids_20261206")
