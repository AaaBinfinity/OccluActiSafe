"""定位全部与官方唯一参考不同的接受关联，保存三条真实历史的米制位置与图。"""
import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from prepare_n21_data import default_locations,output_root,file_sha,write_json


def published(root,meta):
    blob=(root/meta["source_file"]).read_bytes()
    if hashlib.sha256(blob).hexdigest()!=meta["sha256"]:
        raise ValueError("原始轨迹文件与 N04 身份不同")
    return list(csv.DictReader(io.StringIO(blob.decode("utf-8-sig"))))


def raw_history(data, track, start, last):
    """保留全部同格同ID的有效原始行与 CSV 行号；N04 采用源文件中第一笔有限观测。"""
    records=defaultdict(list)
    for line,row in enumerate(data,2):
        if row["id"]!=track:
            continue
        tick=(float(row["timestamp"])-start)*10
        slot=round(tick)
        try:
            xy=[float(row["x"]),float(row["y"])]
        except (TypeError,ValueError):
            continue
        if 0<=slot<=last and abs(tick-slot)<=1e-5 and np.isfinite(xy).all():
            records[slot].append({"csv_line":line,"tag":row["tag"],"xy_m":xy})
    return records


def run(root,out):
    cache=output_root(root)
    source=cache.parents[1]/"03_验收证据/n21_source_coverage_20261206"
    summary=json.loads((source/"真实双源逐格覆盖与身份核验.json").read_bytes())
    if file_sha(source/"逐场身份对照.jsonl")!=summary["per_scene_sha256"]:
        raise ValueError("身份对照来源不完整")
    rows=[r for line in (source/"逐场身份对照.jsonl").read_bytes().splitlines() if (r:=json.loads(line)).get("accepted_disagrees",0)]
    n04,_,_,_=default_locations(root)
    registry={r["source_file"]:r for r in json.loads((n04/"split_manifest.json").read_bytes())["files"]
              if r["original_split"]=="train" and r["project_role"] in ("train","model_val")}
    out.mkdir(parents=True,exist_ok=False)
    complete=[]
    plots=[]
    plt.rcParams.update({"font.sans-serif":["Microsoft YaHei","SimHei","DejaVu Sans"],"axes.unicode_minus":False,"svg.fonttype":"none"})
    for case in rows:
        role,i=case["role"],case["index"]
        file=cache/role/"逐场独立源及配对索引.jsonl"
        with file.open(encoding="utf8") as stream:
            log=next(json.loads(line) for n,line in enumerate(stream) if n==i)
        raw_dir=root/"V2X-Seq-TFD"
        names=(case["source_file"],log["road_file"],case["reference"])
        meta=[registry[n] for n in names]
        if len({(m["base_episode_id"],m["group_id"],m["project_role"],m["location_id"]) for m in meta})!=1:
            raise ValueError("案例中三份数据的来源角色不符")
        car,road,official=[published(raw_dir,m) for m in meta]
        start=float(meta[0]["start_time"])
        def time_slot(row):
            return int(round((float(row["timestamp"])-start)*10))
        refs={}
        for r in official:
            if r["car_side_id"] not in ("-1","") and r["road_side_id"] not in ("-1",""):
                refs.setdefault((r["car_side_id"],time_slot(r)),set()).add(r["road_side_id"])
        orig=np.load(cache/role/"路端原始轨迹索引.npy",mmap_mode="r")[i]
        for actor,t in zip(*np.where(orig)):
            cid=log["actor_ids"][actor]
            pred=log["road_ids"][int(orig[actor,t])-1]
            ref=refs.get((cid,int(t)),set())
            if len(ref)!=1 or pred in ref:
                continue
            oracle=next(iter(ref))
            if sum(oracle in v for (c,j),v in refs.items() if j==t)!=1:
                continue
            histories={k:raw_history(data,ident,start,int(t)) for k,data,ident in
                          (("vehicle",car,cid),("accepted_road",road,pred),("published_road",road,oracle))}
            history_rows={k:[[j,*v[0]["xy_m"]] for j,v in sorted(records.items())] for k,records in histories.items()}
            anchor=np.array(history_rows["vehicle"][-1][1:])
            measured=np.load(cache/role/"dynamics.npy",mmap_mode="r")[i,actor,t,:,:2]
            input_distance=float(np.linalg.norm(measured[0]-measured[1]))
            raw_distance=float(np.linalg.norm(anchor-histories["accepted_road"][t][0]["xy_m"]))
            if abs(input_distance-raw_distance)>1e-4 or raw_distance>2.0001:
                raise ValueError("原始行重建距离与封存输入或关联门槛不符")
            report={"role":role,"target_index":i,"actor_slot":int(actor),"time_slot":int(t),
                "timestamp_s":start+t*.1,"vehicle_id":cid,"accepted_road_id":pred,"official_road_id":oracle,
                "history_world_xy_m":history_rows,"sha256_by_source":{m["source_file"]:m["sha256"] for m in meta},
                "input_pair_distance_m":input_distance,"all_source_rows_at_slot":{k:d[t] for k,d in histories.items()},
                "distance_at_slot_m":{},"each_vehicle_row_to_road_m":[dict(csv_line=v["csv_line"],tag=v["tag"],
                    **{key:float(np.linalg.norm(np.array(v["xy_m"])-histories[key][t][0]["xy_m"]))
                    for key in ("accepted_road","published_road")}) for v in histories["vehicle"][t]]}
            fig,ax=plt.subplots(figsize=(6,5),layout="constrained")
            for label,key,marker in (("车端轨迹","vehicle","o"),("实际接受的路端","accepted_road","s"),("官方对照路端","published_road","^")):
                rec=np.array(history_rows[key]).reshape(-1,3)
                if len(rec):
                    xy=rec[:,1:]-anchor
                    # 图上只连相邻的真实采样格。
                    ax.scatter(*xy.T,label=label,s=18,marker=marker)
                    for j in np.flatnonzero(np.diff(rec[:,0])==1):
                        ax.plot(*xy[j:j+2].T,color="#888888",lw=.6,zorder=0)
                    if rec[-1,0]==t:
                        report["distance_at_slot_m"][key]=float(np.linalg.norm(xy[-1]))
            alternatives=[r for r in histories["vehicle"][t][1:]]
            if alternatives:
                xy=np.array([r["xy_m"] for r in alternatives])-anchor
                ax.scatter(*xy.T,label="同格同车端 ID 的其他原始行",marker="x",color="crimson",s=80)
            ax.set(aspect="equal",xlabel="相对本格车端目标的世界 X（米）",ylabel="相对本格车端目标的世界 Y（米）",
                   title=f"来源不一致 · {Path(names[0]).stem} · 目标 {cid} · 历史第 {t+1} 格")
            ax.legend()
            complete.append(report)
            for ext in ("png","svg"):
                dest=out/f"真实关联分歧_{role}_{i}_对象{actor}_格{t}.{ext}"
                fig.savefig(dest,dpi=150)
                plots.append({"file":dest.name,"sha256":file_sha(dest),"source":"来源不一致逐例原始记录.json"})
            plt.close(fig)
    if len(complete)!=sum(r["accepted_disagrees"] for r in rows):
        raise ValueError("未能还原全部独立不一致记录")
    write_json(out/"来源不一致逐例原始记录.json",{"cases":complete,"source_sha256":file_sha(source/"真实双源逐格覆盖与身份核验.json")})
    write_json(out/"图表来源与哈希.json",{"outputs":plots,"raw_sha256":file_sha(out/"来源不一致逐例原始记录.json")})
    print(f"已还原 {len(complete)} 个真实关联分歧：{out}")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset-root",type=Path,default=Path(os.environ.get("OCCLUACTISAFE_DATASET_ROOT","H:/OccluActiSafeDataset")))
    p.add_argument("--output",type=Path)
    args=p.parse_args()
    base=args.dataset_root.resolve()
    run(base,args.output or output_root(base).parents[1]/"03_验收证据/n21_source_disagreements_20261206_v2")
