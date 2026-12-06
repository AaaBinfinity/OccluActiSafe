"""N22 单轨迹 GRU 历史。输入只含源观测、当时截止、位姿及冻结归一化。"""
from bisect import bisect_left
from dataclasses import dataclass
import hashlib

import numpy as np

STEP=100_000
SLOTS=50
TOL=40_000


@dataclass(frozen=True)
class Point:
    capture_us: int
    ready_us: int
    xy: tuple
    category: int
    frame: str


def nearest(times,want,tolerance=TOL):
    i=bisect_left(times,want)
    candidates=sorted((abs(times[j]-want),times[j]) for j in (i-1,i) if 0<=j<len(times))
    if not candidates or candidates[0][0]>tolerance or (len(candidates)>1 and candidates[0][0]==candidates[1][0]):
        return None
    return candidates[0][1]


def local(xy,pose):
    x,y,yaw=pose
    c,s=np.cos(yaw),np.sin(yaw)
    return (np.asarray(xy,dtype=float)-[x,y])@np.array([[c,-s],[s,c]])


def world(xy,pose):
    x,y,yaw=pose
    c,s=np.cos(yaw),np.sin(yaw)
    return np.asarray(xy,dtype=float)@np.array([[c,s],[-s,c]])+[x,y]


def history(points,anchor_us,ready_us,pose,scaler,*,map_required=False,map_available=False):
    if map_required and not map_available:
        return None,"missing_required_map"
    if pose is None:
        return None,"missing_legal_ego_pose"
    if ready_us<anchor_us:
        return None,"invalid_decision_time"
    times=sorted(t for t,entries in points.items() if t<=anchor_us and
                 any(p.ready_us<=ready_us for p in entries))
    selected=[]
    for slot in range(1-SLOTS,1):
        t=nearest(times,anchor_us+slot*STEP)
        if t is None:
            return None,"incomplete_50_history"
        candidates=[p for p in points[t] if p.ready_us<=ready_us]
        if len(candidates)!=1:
            return None,"ambiguous_history_identity"
        selected.append(candidates[0])
    if selected[-1].capture_us!=anchor_us:
        return None,"missing_current_measurement"
    ts=np.array([p.capture_us for p in selected],dtype=np.int64)
    if np.any(np.diff(ts)<=0):
        return None,"invalid_history_time"
    xy=local([p.xy for p in selected],pose)
    if not np.isfinite(xy).all():
        return None,"invalid_measurement"
    dt=np.diff(ts)*1e-6
    vals=np.zeros((SLOTS,10))
    mask=np.zeros(vals.shape,bool)
    vals[:,:2]=xy; mask[:,:2]=True
    vals[1:,2:4]=np.diff(xy,axis=0)/dt[:,None]; mask[1:,2:4]=True
    vals[2:,4:6]=np.diff(vals[1:,2:4],axis=0)/dt[1:,None];mask[2:,4:6]=True
    scaled=(vals-np.asarray(scaler["mean"]))/np.asarray(scaler["scale"])
    inp=dict(features=np.where(mask,scaled,0).astype("f4"),feature_mask=mask,observed_mask=np.ones(SLOTS,bool),
        actual_dt=np.r_[0.,dt].astype("f4"),history_times=(np.arange(1-SLOTS,1)*.1).astype("f4"),
        categories=np.array(selected[-1].category,np.int64),anchor_position=xy[-1])
    return (inp,selected),None


def input_digest(inp):
    h=hashlib.sha256()
    for key,a in sorted(inp.items()):
        h.update(key.encode()+a.dtype.str.encode()+str(a.shape).encode()+a.tobytes())
    return h.hexdigest()
