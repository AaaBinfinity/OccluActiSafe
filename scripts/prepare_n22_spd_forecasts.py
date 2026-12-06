"""按预登记建立 N22 真实开发及验证的双臂输入，未来单独存放。"""
from bisect import bisect_right
from collections import Counter,defaultdict
import json
import os
from pathlib import Path
from uuid import uuid4

import numpy as np
from run_n22_spd_validation_rgb import N15,ROOT,SPLIT_SHA,WEIGHT_SHA
from occluactisafe.evaluation.projection_metrics import records,json_line,file_sha,dump
from occluactisafe.evaluation.spd_forecast_sources import (development,DEV_FILES,validate_rgb,verified,pose_at,
    offline_labels,tfd_overlap,N18,N07,SPDGeometry,VEHICLE)
from occluactisafe.prediction.spd_window import history,Point,nearest,input_digest
from occluactisafe.evaluation.spd_forecast import future,coverage

SCALE_SHA="db6486f4fe26f50885aec47e87a9134dc599b0777248db82c8cd3d4d30d1f7d7"


def unique_finished(parent,pattern,file):
    paths=[p for p in parent.glob(pattern) if (p/file).is_file() and json.loads((p/file).read_bytes())["status"]=="completed"]
    if len(paths)!=1:
        raise ValueError(f"必须有一个完整冻结来源：{pattern}，实有 {len(paths)}")
    return paths[0]


def pack(storage,ledger,arm,f,track,result,pose,nav):
    if result is None:
        return None
    inp,samples=result
    idx=len(storage)
    storage.append(inp)
    ledger.append(dict(index=idx,arm=arm,key=f["key"],source_track_id=track,capture_us=f["ts"],
        cutoff_source_replay_us=f["ready"],pose=pose,pose_source=nav,history=[
        dict(frame=p.frame,capture_us=p.capture_us,source_available_us=p.ready_us,xy_m=p.xy) for p in samples],
        input_sha256=input_digest(inp),role=f["role"],side=f["side"],sequence=f["seq"]))
    return idx


def windows(frames,g,groups,scaler):
    inputs=[];ledger=[];truth=[];anchors=[]
    reasons=Counter()
    pairmap=defaultdict(set)
    for p in g.document(g.base/"cooperative/data_info.json"):
        pairmap[p["infrastructure_sequence"]].add(p["vehicle_sequence"])
    for (role,side,seq),block in sorted(groups.items()):
        bytime=defaultdict(list)
        for f in block:
            bytime[f["ts"]].append(f)
        times=sorted(bytime)
        proposed=list(range(times[0],times[-1]+1,1_000_000))
        chosen=[]
        for want in proposed:
            t=nearest(times,want)
            if t is None:
                reasons["no_anchor_frame_within_40ms"]+=1
                anchors.append(dict(role=role,side=side,sequence=seq,proposed_us=want,key=None))
            else:
                for f in bytime[t]:
                    chosen.append(f)
                    anchors.append(dict(role=role,side=side,sequence=seq,proposed_us=want,key=f["key"],capture_us=t))
        car_seq=seq if side==VEHICLE else next(iter(pairmap[seq])) if len(pairmap[seq])==1 else None
        poses={f["key"]:pose_at(g,car_seq,f["ts"]) for f in chosen}
        photos=defaultdict(lambda:defaultdict(list))
        online={}
        for f in block:
            for t in f["tracks"]:
                if t["valid"]:
                    cat={"vehicle":0,"vulnerable_road_user":3}[t["category"]]
                    photos[t["track_id"]][f["ts"]].append(Point(f["ts"],round(t["source_available_s"]*1e6),
                        tuple(t["xy_m"]),cat,f["key"]))
        # 所有 RGB 当前轨迹独立生成预测输入；此段不可访问标签、官方关联或未来参考。
        for f in chosen:
            pos,nav=poses[f["key"]]
            for t in f["tracks"]:
                track=t["track_id"]
                if t["valid"] and len(bytime[f["ts"]])==1:
                    h,err=history(photos[track],f["ts"],f["ready"],pos,scaler)
                else:
                    h,err=None,(t["reason"] or "ambiguous_anchor_time")
                idx=pack(inputs,ledger,"rgb",f,track,h,pos,nav)
                online[f["key"],track]=(idx,err)
        # 此后仅构造离线参考臂、真值和 2D 匹配；以上 RGB 输入与身份均不能改写。
        past=defaultdict(lambda:defaultdict(list)); next_pos=defaultdict(lambda:defaultdict(list))
        targets={}
        for f in block:
            labels=offline_labels(g,f)
            targets[f["key"]]=labels
            for r in labels.values():
                if r["category"] is None:
                    continue
                track=r["id"];cat=0 if r["category"]=="vehicle" else 3
                for field,store in (("historical_xy",past),("reference_xy",next_pos)):
                    if r[field] is not None:
                        store[track][f["ts"]].append(Point(f["ts"],f["ts"],tuple(r[field]),cat,f["key"]))
        for f in chosen:
            pos,nav=poses[f["key"]]
            for token,r in targets[f["key"]].items():
                track=r["id"]
                matched,projection=f["offline_matches"].get(token,(None,"no_matching_track"))
                rid,rwhy=online.get((f["key"],matched),(None,projection or "no_matching_track"))
                if r["category"] is None:
                    h=ys=None; hwhy=ywhy="unsupported_category"
                elif len(bytime[f["ts"]])!=1:
                    h=ys=None; hwhy=ywhy="ambiguous_anchor_time"
                else:
                    h,hwhy=history(past[track],f["ts"],f["ts"],pos,scaler)
                    ys,ywhy=future(next_pos[track],f["ts"])
                ref=pack(inputs,ledger,"reference",f,track,h,pos,nav)
                cause=[name+"/"+s for name,s in (("rgb",rwhy),("reference",hwhy),("future",ywhy)) if s]
                truth.append(dict(role=role,side=side,sequence=seq,key=f["key"],ts=f["ts"],gt_track_id=track,
                    token=token,type=r["raw_type"],category=r["fine"],pixel_track_id=matched,pixel_matched=matched is not None,
                    metric_at_anchor=bool(matched and not projection),rgb_history=rid,reference_history=ref,reasons=cause,
                    future=None if ys is None else [list(p.xy) for p in ys],
                    future_times_us=None if ys is None else [p.capture_us for p in ys]))
    return inputs,ledger,truth,anchors,dict(reasons)


def run(dataset):
    runs=dataset/ROOT/"02_运行产物"
    val=unique_finished(runs,"n22_spd_validation_rgb_*","真实验证RGB回执.json")
    out=runs/("n22_spd_forecast_input_"+uuid4().hex)
    out.mkdir(parents=True)
    print(out,flush=True)
    setup=dataset/N15
    allowed={f"spd_{r['side']}_{r['sequence_id']}_{r['frame_id']}":r for r in
        json.loads(verified(setup,SPLIT_SHA).read_bytes())["files"] if r["project_input_allowed"] and r["project_role"] in ("train","model_val")}
    g=SPDGeometry(dataset/"V2X-Seq-SPD")
    frames=development(dataset)
    if any(allowed[k]["project_role"]!="train" for k in frames):
        raise ValueError("开发来源不再属于 N15 训练路口")
    for row in records(dataset/N18/"spd/逐帧逐目标离线定位评分.jsonl"):
        frames[row["key"]]["offline_matches"]={r["camera_token"]:(r["track_id"],r["reason"]) for r in row["references"]}
    with (out/"独立验证逐框实际标定与定位.jsonl").open("w",encoding="utf8") as stream:
        frames.update(validate_rgb(dataset,val,g,allowed,stream))
    groups=defaultdict(list)
    for f in frames.values():
        groups[f["role"],f["side"],f["seq"]].append(f)
    scaler=json.loads(verified(dataset/N07/"normalization.json",SCALE_SHA).read_bytes())
    x,rows,target,anchors,gaps=windows(frames,g,groups,scaler)
    np.savez_compressed(out/"独立两臂历史输入.npz",**{k:np.stack([z[k] for z in x]) for k in x[0]})
    for name,values in (("逐个预测输入及真实来源.jsonl",rows),("全锚点目标配对与离线未来.jsonl",target),
                        ("预登记时间网格与实际锚帧.jsonl",anchors)):
        with (out/name).open("w",encoding="utf8") as stream:
            for item in values:
                json_line(stream,item)
    dump(out/"实际读取的SPD标定与标签哈希.json",g.digests)
    dump(out/"分序列与TFD实际训练记录时间核对.json",tfd_overlap(dataset,frames))
    report=dict(status="completed",n15_split_sha256=SPLIT_SHA,normalization_sha256=SCALE_SHA,
        frozen_development_files=DEV_FILES,model_val_rgb=str(val),detector_weight_sha256=WEIGHT_SHA,
        frames=len(frames),groups=len(groups),anchor_gaps=gaps,inputs=len(rows),coverage=coverage(target),
        role_frame_counts=dict(Counter(f["role"] for f in frames.values())),
        source_projection_reasons=dict(Counter(f["role"]+"/"+f["projection"] for f in frames.values())),
        sources_by_role=dict(Counter(r["role"]+"/"+r["arm"] for r in rows)),
        checksums={p.name:file_sha(p) for p in sorted(out.iterdir()) if p.is_file()},
        code={name:file_sha(path) for name,path in (("prepare",__file__),("sources",offline_labels.__code__.co_filename),
                    ("window",history.__code__.co_filename),("scoring",coverage.__code__.co_filename))})
    dump(out/"预测输入与全对象资格核验.json",report)
    print(json.dumps({k:report[k] for k in ("coverage","sources_by_role","source_projection_reasons")},ensure_ascii=False),flush=True)


if __name__=="__main__":
    run(Path(os.environ.get("OCCLUACTISAFE_DATASET_ROOT","H:/OccluActiSafeDataset")).resolve(strict=True))
