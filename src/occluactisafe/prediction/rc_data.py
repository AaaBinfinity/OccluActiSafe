"""RC-STGT 真实双来源历史、静态道路及只在训练集拟合的变换。"""
import json
from pathlib import Path

import numpy as np

from .hivt_data import ACTORS, LANES, ROLES, STEPS, HiVTData, digest_json, rotation


FIELDS = ("x","y","vx","vy","ax","ay","sin_heading","cos_heading","observation_age_s",
          "detection_score","sigma_x","sigma_y")
STORAGE = {"dynamics":("float32",(ACTORS,STEPS,2,8)), "known_bits":("uint8",(ACTORS,STEPS,2)),
           "sample_dt":("float32",(ACTORS,STEPS,2)), "categories":("uint8",(ACTORS,)),
           "size_m":("float32",(ACTORS,2)), "size_mask":("bool",(ACTORS,2)),
           "unique_lane":("int32",(ACTORS,)), "conflict":("bool",(ACTORS,ACTORS)),
           "conflict_known":("bool",(ACTORS,ACTORS))}


def mutual_history(car_xy, car_seen, road_xy, road_seen):
    """逐时刻互为唯一最近候选，连续两次确认。只对同步观测作关联。"""
    # 布局为 actor,time；一次向量化处理所有格点，但每格只比较同格最近距离。
    v,t = car_seen.shape
    r = road_seen.shape[0]
    out = np.full((v,t),-1,dtype=np.int32)
    counters = {"vehicle_observations":int(car_seen.sum()),"roadside_observations":int(road_seen.sum()),
                "within_gate":0,"ambiguous_or_not_mutual":0,"first_observation_not_confirmed":0,"accepted":0}
    if not v or not r:
        return out, counters
    delta = car_xy.transpose(1,0,2)[:,:,None] - road_xy.transpose(1,0,2)[:,None]
    distances = np.linalg.norm(delta,axis=-1)
    distances[~(car_seen.T[:,:,None] & road_seen.T[:,None,:])] = np.inf
    best = np.argmin(distances,axis=2)
    ti,vi = np.indices(best.shape)
    first = distances[ti,vi,best]
    second = np.partition(distances,1,axis=2)[:,:,1] if r>1 else np.full_like(first,np.inf)
    other_first = distances.argmin(axis=1)[ti,best]
    other_second = (np.partition(distances,1,axis=1)[:,1,:][ti,best] if v>1 else np.full_like(first,np.inf))
    close = first <= 2.
    admissible = close & (other_first==vi) & (second>=first+.75) & (other_second>=first+.75)
    candidates = np.where(admissible,best,-1).T
    confirmed = (candidates[:,1:] == candidates[:,:-1]) & (candidates[:,1:] >= 0)
    out[:,1:] = np.where(confirmed,candidates[:,1:],-1)
    counters.update(within_gate=int(close.sum()), ambiguous_or_not_mutual=int((close & ~admissible).sum()),
                    first_observation_not_confirmed=int(admissible.sum()-confirmed.sum()),accepted=int(confirmed.sum()))
    return out, counters


def build_road_features(frame, start_s, pose, origin):
    """按独立路侧 ID 构建真实测量，有限差分只访问同一 ID 更早的测量。"""
    numeric = frame.select("timestamp","x","y","v_x","v_y","theta").to_numpy().astype(np.float64,copy=False)
    ticks = (numeric[:,0] - start_s) * 10
    win = np.isfinite(ticks) & (ticks >= -1e-5) & (ticks <= STEPS-1+1e-5)
    win &= np.abs(ticks-np.rint(ticks)) <= 1e-5
    rows = np.flatnonzero(win & np.isfinite(numeric[:,1:3]).all(1))
    raw_ids = np.asarray(frame["id"].to_list(),dtype=str)[rows]
    ids, encoded = np.unique(raw_ids,return_inverse=True)
    slots = np.rint(ticks[rows]).astype(np.int64)
    # 保留原始文件内最早出现的同 ID/同刻记录，与 N04 决策一致。
    _, first = np.unique(encoded*STEPS + slots,return_index=True)
    ix, tt = encoded[first], slots[first]
    vals = numeric[rows[first]]
    data = np.zeros((len(ids),STEPS,8),np.float64)
    mask = np.zeros_like(data,dtype=bool)
    seen = np.zeros((len(ids),STEPS),bool)
    seen[ix,tt] = True
    data[ix,tt,:2] = (vals[:,1:3]-pose[:2]) @ rotation(pose[2]) - origin
    mask[ix,tt,:2] = True
    speed_known = np.isfinite(vals[:,3:5]).all(1)
    data[ix[speed_known],tt[speed_known],2:4] = vals[speed_known,3:5] @ rotation(pose[2])
    mask[ix[speed_known],tt[speed_known],2:4] = True
    heading = np.full_like(seen,np.nan,dtype=np.float64)
    heading[ix,tt] = vals[:,5]-pose[2]
    dt = np.zeros(seen.shape,np.float32)
    last = np.full(len(ids),-1,dtype=int)
    for i in range(STEPS):
        actors = np.flatnonzero(seen[:,i] & (last>=0))
        prev = last[actors]
        gaps = (i-prev)*.1
        dt[actors,i] = gaps
        missing = ~mask[actors,i,2]
        ids_missing = actors[missing]
        data[ids_missing,i,2:4] = (data[ids_missing,i,:2]-data[ids_missing,prev[missing],:2])/gaps[missing,None]
        mask[ids_missing,i,2:4] = True
        usable = mask[actors,prev,2]
        adj = actors[usable]
        data[adj,i,4:6] = (data[adj,i,2:4]-data[adj,prev[usable],2:4])/gaps[usable,None]
        mask[adj,i,4:6] = True
        last[seen[:,i]] = i
    oriented = np.isfinite(heading) & (~mask[:,:,2] | (np.linalg.norm(data[:,:,2:4],axis=-1)>=.2))
    data[:,:,6] = np.where(oriented,np.sin(heading),0)
    data[:,:,7] = np.where(oriented,np.cos(heading),0)
    mask[:,:,6:8] = oriented[:,:,None]
    return ids, data, mask, seen, dt


class RCData:
    """同一目标清单，未来监督通过 N20 独立文件惰性加载。"""
    def __init__(self, cache_root, role):
        if role not in ROLES:
            raise ValueError("RC 训练只读取 train/model_val")
        self.root = Path(cache_root).resolve()
        self.manifest = json.loads((self.root/"manifest.json").read_bytes())
        self.cache_sha256 = self.manifest["data_sha256"]
        if self.manifest["status"]!="completed" or digest_json(self.manifest["identity"])!=self.cache_sha256:
            raise ValueError("RC 缓存未封存或身份有误")
        # 相对节点目录位置绑定，可随整块移动硬盘迁移。
        earlier = (self.root/self.manifest["n20_relative"]).resolve()
        self.base = HiVTData(earlier,role)
        if self.base.cache_sha256 != self.manifest["identity"]["dependencies"]["n20_data_sha256"]:
            raise ValueError("N20 可复用缓存身份改变")
        self.keys=self.base.keys
        self.arrays={k:np.load(self.root/role/(k+".npy"),mmap_mode="r") for k in STORAGE}
        self.means=np.asarray(self.manifest["identity"]["train_scaler"]["mean"],dtype=np.float32)
        self.scales=np.asarray(self.manifest["identity"]["train_scaler"]["scale"],dtype=np.float32)

    def __len__(self):
        return len(self.keys)

    def inputs(self, indices):
        base = self.base.inputs(indices)
        raw = {k:v[indices] for k,v in self.arrays.items()}
        dyn, bits = raw["dynamics"], raw["known_bits"]
        if dyn.ndim!=5:
            raise ValueError("RC inputs 需要一批索引")
        n=len(dyn)
        finite = ((bits[...,None] >> np.arange(8,dtype=np.uint8)) & 1).astype(bool)
        observed=finite[...,0]
        values=np.zeros((*bits.shape,12),np.float32)
        valid=np.zeros(values.shape,bool)
        valid[...,:8]=finite
        valid[...,8]=observed
        values[...,:8] = np.where(finite,(dyn-self.means[:8])/self.scales[:8],0)
        # 同步离线标注格与原始采集时刻对齐，物理观测 age=0。无真实到车延迟可作训练场。
        age=np.zeros(bits.shape,np.float32)
        current=dyn[:,:,-1,0]
        now=finite[:,:,-1,0]
        lanes=raw["unique_lane"]
        known=(lanes[:,:,None]>=0)&(lanes[:,None,:]>=0)
        position=base["lane_positions"]
        vector=base["lane_vectors"]
        lane_points=np.zeros((n,LANES,2,12),np.float32)
        lane_points[:,:,0,:2]=position
        lane_points[:,:,1,:2]=position+vector
        lane_points[:,:,:,2:4]=vector[:,:,None]
        for j,k in enumerate(("is_intersections","turn_directions","traffic_controls"),4):
            lane_points[:,:,:,j]=base[k][:,:,None]
        lane_mask=np.broadcast_to(base["lane_mask"][:,:,None],(n,LANES,2)).copy()
        return {"features":values,"feature_mask":valid,"state_mask":observed.copy(),"observed_mask":observed,
                "sample_dt":raw["sample_dt"],"age_sec":age,
                "history_times":np.broadcast_to(np.arange(-STEPS+1,1,dtype=np.float32)*.1,(n,STEPS)).copy(),
                "agent_mask":observed.any(axis=(-1,-2)), "anchor_position":current[...,:2],
                "anchor_velocity":current[...,2:4],"anchor_velocity_known":now[...,2]&now[...,3],
                "anchor_heading":np.arctan2(current[...,6],current[...,7]),"anchor_heading_known":now[...,6]&now[...,7],
                "anchor_age":age[:,:,-1,0],"anchor_age_known":observed[:,:,-1,0],
                "categories":raw["categories"].astype(np.int64),"size_m":raw["size_m"],"size_mask":raw["size_mask"],
                "same_lane":(lanes[:,:,None]==lanes[:,None,:])&known,"same_lane_known":known,
                "conflict":raw["conflict"],"conflict_known":raw["conflict_known"],
                "lane_vectors":lane_points,"lane_mask":lane_mask,"target_origin":base["target_origin"]}

    def labels(self, indices):
        return self.base.labels(indices)
