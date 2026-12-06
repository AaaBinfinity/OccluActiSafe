"""从 N04 原始历史、N20 邻车清单和合法的独立路端轨迹准备 N21 输入。"""
import argparse
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import os
from pathlib import Path
import time
import traceback

os.environ.setdefault("POLARS_MAX_THREADS","2")
import numpy as np
import polars as pl

from prepare_n20_data import FROZEN, REPO, default_locations, file_sha, write_json
from occluactisafe.prediction.hivt_data import ACTORS, STEPS, ROLES, HiVTData, digest_json, local_to_world
from occluactisafe.prediction.rc_data import STORAGE, FIELDS, RCData, build_road_features, mutual_history
from occluactisafe.prediction.rc_lane_relations import RoadRelations


N20_ID = "b23013954eef2a644bcbb3c8675f2c7be4cd4ca7572a4e32987e6a6fc4f89aa9"


def output_root(dataset):
    return dataset/"artifacts/节点资料/N21_可靠性时空图预测/02_运行产物/n21_tfd_input_20261206_v1"


def same_episode(vehicle,road,role):
    return (vehicle["base_episode_id"]==road["base_episode_id"] and vehicle["location_id"]==road["location_id"]
            and vehicle["location_id"].startswith("PEK:") and vehicle["group_id"]==road["group_id"]
            and vehicle["project_role"]==road["project_role"]==role and vehicle["project_input_allowed"]
            and road["project_input_allowed"] and vehicle["original_split"]==road["original_split"]=="train")


def road_frame(path,entry):
    raw=path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=entry["sha256"]:
        raise ValueError(f"路侧原始文件 SHA 与 N04 不符：{path}")
    coords=["timestamp","x","y","v_x","v_y","theta"]
    frame=pl.read_csv(raw,columns=["id","city","intersect_id",*coords],schema_overrides={
        **{k:pl.Float64 for k in coords},"id":pl.String,"intersect_id":pl.String,"city":pl.String})
    city,site=entry["location_id"].split(":",1)
    if not len(frame) or frame.filter((pl.col("city")!=city)|(pl.col("intersect_id")!=site)).height:
        raise ValueError("路侧原始输入的坐标地点与物理组不符")
    return frame


def extract(args):
    path,expected,row,origin,road_info=args
    raw=path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=expected["input_sha256"]:
        raise ValueError(f"N04 输入文件指纹不符：{path}")
    with np.load(io.BytesIO(raw),allow_pickle=False) as ar:
        meta=json.loads(str(ar["metadata"]))
        if meta["input_hash"]!=row["input_hash"] or meta["input_hash"]!=expected["input_hash"]:
            raise ValueError("N20/N04 历史身份不一致")
        ids=meta["track_ids"]
        choose=np.array([ids.index(k) for k in row["actor_ids"]])
        hist=ar["features"]
        mask=ar["feature_mask"]
        observed=ar["observed_mask"]
        dt=ar["actual_dt"][choose]
        cat=ar["categories"][choose]
    if not np.array_equal(hist[choose[0],-1,:2],origin):
        raise ValueError("N04 到 N20 的米制锚点不符")
    pose=np.array(meta["anchor_pose"])
    physical_xy=local_to_world(hist[choose,-1,:2],pose)
    hist[:,:,:2]-=origin
    values=np.zeros((ACTORS,STEPS,2,8),np.float32)
    known=np.zeros(values.shape,bool)
    delta=np.zeros((ACTORS,STEPS,2),np.float32)
    n=len(choose)
    values[:n,:,0]=np.where(mask[choose,:,:8],hist[choose,:,:8],0)
    known[:n,:,0]=mask[choose,:,:8]
    delta[:n,:,0]=dt
    size=np.zeros((ACTORS,2),np.float32)
    size_mask=np.zeros((ACTORS,2),bool)
    size[:n]=hist[choose,-1,8:10]
    size_mask[:n]=mask[choose,-1,8:10]
    category=np.full(ACTORS,3,np.uint8)
    category[:n]=cat
    stats=Counter()
    rid=np.zeros((ACTORS,STEPS),np.uint16)
    road_ids=[]
    road_name=None
    if road_info:
        road_path,road_meta,vehicle_meta=road_info
        road_name=road_meta["source_file"]
        road_ids,data,field,seen,road_dt=build_road_features(road_frame(road_path,road_meta),
            float(vehicle_meta["start_time"]),pose,origin)
        match,measures=mutual_history(hist[:,:,:2],observed,data[:,:,:2],seen)
        stats.update(measures)
        selected=match[choose]
        actor,slot=np.where(selected>=0)
        ir=selected[actor,slot]
        if len(road_ids)>=np.iinfo(np.uint16).max:
            raise ValueError("路端独立轨迹索引超出可记录范围")
        rid[actor,slot]=ir+1
        values[actor,slot,1]=data[ir,slot]
        known[actor,slot,1]=field[ir,slot]
        delta[actor,slot,1]=road_dt[ir,slot]
        road_ids=road_ids.tolist()
    stats.update(scenes=1,eligible_road_files=int(road_info is not None),
                 selected_vehicle_observations=int(known[:,:,0,0].sum()),
                 selected_road_observations=int(known[:,:,1,0].sum()),
                 target_road_observations=int(known[0,:,1,0].sum()),
                 targets_with_road=int(known[0,:,1,0].any()),targets_with_road_at_anchor=int(known[0,-1,1,0]))
    bits=np.packbits(known,axis=-1,bitorder="little")[...,0]
    arrays={"dynamics":values,"known_bits":bits,"sample_dt":delta,"size_m":size,"size_mask":size_mask,"categories":category}
    return arrays,physical_xy,rid,road_ids,road_name,stats


def buffered(pool, iterable, width):
    tasks=deque()
    for item in iterable:
        tasks.append(pool.submit(extract,item))
        if len(tasks)>=width:
            yield tasks.popleft().result()
    while tasks:
        yield tasks.popleft().result()


def prepare(dataset,out,workers):
    n04,n07,maps,n20=default_locations(dataset)
    manifest=json.loads((n20/"manifest.json").read_bytes())
    if manifest["data_sha256"]!=N20_ID or file_sha(n04/"split_manifest.json")!=FROZEN["n04/split_manifest.json"]:
        raise ValueError("N04/N20 输入版本不符")
    if file_sha(n07/"input_inventory.jsonl")!=FROZEN["n07/input_inventory.jsonl"]:
        raise ValueError("N07 逐文件指纹清单不符")
    out.mkdir(parents=True,exist_ok=False)
    status=out/"数据准备状态.json"
    write_json(status,{"status":"running","pid":os.getpid()})
    start=time.perf_counter()
    try:
        indexed={}
        for p in sorted((n04/"samples").glob("*/index.jsonl")):
            if file_sha(p)!=manifest["identity"]["n04_indexes"][p.relative_to(n04).as_posix()]:
                raise ValueError("N04 输入索引不符")
            for line in p.read_bytes().splitlines():
                record=json.loads(line)
                if record["project_role"] in ROLES and record["status"]=="written":
                    indexed[record["source_file"]]=n04/record["sample_path"]
        inventory={e["source_file"]:e for line in (n07/"input_inventory.jsonl").read_bytes().splitlines()
                   if (e:=json.loads(line))["role"] in ROLES}
        frozen={r["source_file"]:r for r in json.loads((n04/"split_manifest.json").read_bytes())["files"]
                if r["original_split"]=="train" and r["project_role"] in ROLES}
        roads=RoadRelations.read(maps,manifest["identity"]["maps"])
        write_json(out/"道路边界车道编号.json",[entry[0] for entry in roads.roads])
        sums=np.zeros(12);squares=np.zeros(12);counts=np.zeros(12,np.int64)
        coverage={}
        source_root=dataset/"V2X-Seq-TFD"
        for role in ROLES:
            bank=HiVTData(n20,role)
            dest=out/role
            dest.mkdir()
            n=len(bank)
            assets={k:np.lib.format.open_memmap(dest/(k+".npy"),mode="w+",dtype=dtype,shape=(n,*shape))
                    for k,(dtype,shape) in STORAGE.items()}
            associations=np.lib.format.open_memmap(dest/"路端原始轨迹索引.npy",mode="w+",dtype=np.uint16,shape=(n,ACTORS,STEPS))
            rawlog=n20/role/"逐对象上下文索引.jsonl"
            if file_sha(rawlog)!=manifest["identity"]["assets"][f"{role}/逐对象上下文索引.jsonl"]:
                raise ValueError("N20 上下文索引改变")
            logs=[json.loads(line) for line in rawlog.read_bytes().splitlines()]
            origins=bank.inputs(slice(None))["target_origin"]
            def arguments():
                for i,row in enumerate(logs):
                    src=row["source_file"]
                    v=frozen[src]
                    if row["index"]!=i or row["track_id"]!=bank.keys[i]["track_id"] or v["group_id"]!=row["group_id"]:
                        raise ValueError("逐目标身份不一致")
                    road=None
                    if "/vehicle-trajectories/" in src:
                        raw=src.replace("/vehicle-trajectories/","/infrastructure-trajectories/")
                        candidate=frozen.get(raw)
                        if candidate and same_episode(v,candidate,role):
                            road=source_root/raw,candidate,v
                    yield indexed[src],inventory[src],row,origins[i],road
            total=Counter()
            with (dest/"逐场独立源及配对索引.jsonl").open("w",encoding="utf8") as stream, ThreadPoolExecutor(workers) as pool:
                for i,(arrays,xy,rid,road_ids,name,stats) in enumerate(buffered(pool,arguments(),workers*2)):
                    current=logs[i]
                    lanes,conflict,conf_known=roads.relations(xy,ACTORS)
                    arrays.update(unique_lane=lanes,conflict=conflict,conflict_known=conf_known)
                    for key,a in arrays.items():
                        assets[key][i]=a
                    associations[i]=rid
                    total.update(stats)
                    total.update(unique_actor_lane=int(np.sum(lanes>=0)),geometric_conflict_pairs=int(np.triu(conflict,1).sum()),
                                 retained_actors=len(xy),signal_known_segments=0)
                    if role=="train":
                        vals=arrays["dynamics"].astype(np.float64)
                        valid=np.unpackbits(arrays["known_bits"][...,None],axis=-1,bitorder="little").astype(bool)
                        valid_vals=np.where(valid,vals,0)
                        sums[:8]+=valid_vals.sum(axis=(0,1,2))
                        squares[:8]+=(valid_vals*valid_vals).sum(axis=(0,1,2))
                        counts[:8]+=valid.sum(axis=(0,1,2))
                        counts[8]+=valid[...,0].sum()
                    stream.write(json.dumps({"index":i,"vehicle_file":current["source_file"],"actor_ids":current["actor_ids"],
                         "road_file":name,"road_file_sha256":None if name is None else frozen[name]["sha256"],
                         "road_ids":road_ids,"pairing":stats},separators=(",",":"))+"\n")
                    if (i+1)%2000==0:
                        print(f"N21 {role} {i+1}/{n}, 双源关联 {total['selected_road_observations']}",flush=True)
            for a in assets.values():
                a.flush()
            associations.flush()
            coverage[role]=dict(total)
        mean=sums/np.maximum(counts,1)
        sd=np.sqrt(np.maximum(squares/np.maximum(counts,1)-mean**2,0))
        scale=np.where(sd>1e-8,sd,1)
        identity={"schema":1,"source_sha256":{p.relative_to(REPO).as_posix():file_sha(p) for p in
                    (Path(__file__).resolve(),REPO/"src/occluactisafe/prediction/rc_data.py",
                     REPO/"src/occluactisafe/prediction/rc_lane_relations.py")},
                  "dependencies":{"n20_data_sha256":N20_ID,"n20_manifest_sha256":file_sha(n20/"manifest.json"),
                                  "n04_split_sha256":FROZEN["n04/split_manifest.json"]},
                  "assets":{p.relative_to(out).as_posix():file_sha(p) for p in sorted(out.rglob("*")) if p.is_file() and p!=status},
                  "train_scaler":{"fields":FIELDS,"fit_role":"train","count":counts.tolist(),"mean":mean.tolist(),"scale":scale.tolist()},
                  "source_order":["vehicle","infrastructure"],"association_radius_m":2.,"nearest_margin_m":.75,
                  "required_consecutive_ticks":2,"clock":"offline_annotation_capture_grid; delivery time unknown"}
        report={"status":"completed","identity":identity,"data_sha256":digest_json(identity),"coverage":coverage,
                "n20_relative":Path(os.path.relpath(n20,out)).as_posix(),"elapsed_s":time.perf_counter()-start}
        write_json(out/"manifest.json",report)
        for role in ROLES:
            bank=RCData(out,role)
            bank.inputs([0,len(bank)-1]); bank.labels([0,len(bank)-1])
        write_json(status,{"status":"completed","manifest_sha256":file_sha(out/"manifest.json")})
        print(f"N21输入已完成 {report['data_sha256']}",flush=True)
    except BaseException:
        write_json(status,{"status":"failed","traceback":traceback.format_exc()})
        raise


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset-root",type=Path,default=Path(os.environ.get("OCCLUACTISAFE_DATASET_ROOT","H:/OccluActiSafeDataset")))
    p.add_argument("--output",type=Path)
    p.add_argument("--workers",type=int,default=6)
    args=p.parse_args()
    root=args.dataset_root.resolve()
    if not 1<=args.workers<=16:
        p.error("workers 取 1 至 16")
    prepare(root,(args.output or output_root(root)).resolve(),args.workers)
