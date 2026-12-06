"""可靠性感知车路协同时空图 Transformer 及米制多模态监督。"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from .losses import multimodal_loss
from .map_encoder import MapCrossAttention, PolylineEncoder
from .source_fusion import MaskedSourceFusion
from .spatial import GraphAttentionBlock, relation_graph
from .temporal import TemporalEncoder


TARGET_FRAME_MIN_SPEED_MPS = 1.0


class RCSTGT(nn.Module):
    def __init__(self, *, historical_steps=50, future_steps=50, num_modes=6, map_features=12,
                 hidden_dim=128, dropout=.1, attention_heads=8, ffn_dim=256,
                 temporal_layers=2, spatial_layers=2, neighbor_radius_m=60.,
                 decoder="direct", future_dt_s=.1):
        super().__init__()
        if min(historical_steps,future_steps,num_modes,map_features,hidden_dim,attention_heads,ffn_dim,temporal_layers,spatial_layers)<1:
            raise ValueError("时域、层数、模式数及维度必须为正")
        if hidden_dim%attention_heads or neighbor_radius_m<=0:
            raise ValueError("头宽或邻接半径非法")
        if decoder not in ("direct", "incremental", "velocity_residual", "target_frame_residual"):
            raise ValueError("未知的轨迹解码方式")
        if isinstance(future_dt_s, bool) or not math.isfinite(future_dt_s) or future_dt_s <= 0:
            raise ValueError("未来采样间隔必须为有限正秒数")
        self.decoder = decoder
        self.future_dt_s = float(future_dt_s)
        self.historical_steps,self.future_steps,self.num_modes=historical_steps,future_steps,num_modes
        self.map_features,self.neighbor_radius_m=map_features,neighbor_radius_m
        self.fusion=MaskedSourceFusion(hidden_dim)
        self.temporal=TemporalEncoder(hidden_dim,attention_heads,ffn_dim,temporal_layers,dropout)
        self.static=nn.Sequential(nn.Linear(8,hidden_dim),nn.GELU(),nn.Linear(hidden_dim,hidden_dim))
        self.spatial=nn.ModuleList(GraphAttentionBlock(hidden_dim,attention_heads,ffn_dim,dropout) for _ in range(spatial_layers))
        self.map=PolylineEncoder(map_features,hidden_dim)
        self.cross=MapCrossAttention(hidden_dim,attention_heads,ffn_dim,dropout)
        self.mode=nn.Embedding(num_modes,hidden_dim)
        self.displacement=nn.Sequential(nn.Linear(hidden_dim,ffn_dim),nn.GELU(),nn.Linear(ffn_dim,2*future_steps))
        self.logits=nn.Linear(hidden_dim,num_modes)

    def forward(self,batch,return_diagnostics=False):
        device=self.mode.weight.device
        def field(key,dtype):
            a=torch.as_tensor(batch[key],device=device)
            if dtype==torch.bool and a.dtype!=torch.bool:
                raise ValueError(f"{key} 必须为布尔掩码")
            return a.to(dtype=dtype)
        def real(key):
            return field(key,torch.float32)
        def mask(key):
            return field(key,torch.bool)
        x=real("features")
        b,n,t,s,f=x.shape
        if t!=self.historical_steps or n<1:
            raise ValueError("历史步数与模型不符，或场景无目标槽")
        present=mask("agent_mask")
        if present.shape!=(b,n):
            raise ValueError("目标槽掩码形状不符")
        fields=mask("feature_mask") & present[:,:,None,None,None]
        observed=mask("observed_mask") & present[:,:,None,None]
        state=mask("state_mask") & present[:,:,None,None]
        fused,time_valid,gate=self.fusion(x,fields,observed,state,real("sample_dt"),real("age_sec"))
        z,usable=self.temporal(fused,time_valid,real("history_times"),present)
        size_mask=mask("size_mask") & usable[...,None]
        size=torch.where(size_mask,real("size_m"),0.)
        category=torch.where(usable,field("categories",torch.long),3)
        if not torch.isfinite(size).all() or ((category<0)|(category>3)).any():
            raise ValueError("车辆尺寸或类别非法")
        static=self.static(torch.cat((size,size_mask,F.one_hot(category,4)),dim=-1))
        z=torch.where(usable[...,None],z+static,0.)
        anchor=real("anchor_position")
        velocity = real("anchor_velocity")
        velocity_known = mask("anchor_velocity_known")
        adj,edges=relation_graph(usable,anchor,velocity,real("anchor_heading"),real("anchor_age"),
            velocity_known,mask("anchor_heading_known"),mask("anchor_age_known"),
            mask("same_lane"),mask("conflict"),mask("same_lane_known"),mask("conflict_known"),self.neighbor_radius_m)
        for block in self.spatial:
            z=block(z,usable,adj,edges)
        lanes,lane_valid=self.map(real("lane_vectors"),mask("lane_mask"))
        z=self.cross(z,usable,lanes,lane_valid)
        delta=self.displacement(z[:,:,None]+self.mode.weight).reshape(b,n,self.num_modes,self.future_steps,2)
        if self.decoder in ("velocity_residual", "target_frame_residual"):
            # 速度为米/秒，每格增加速度乘以秒数；缺测时保留学习到的逐步位移。
            known_velocity = torch.where((usable & velocity_known)[..., None], velocity, 0.)
            if self.decoder == "target_frame_residual":
                speed = torch.linalg.vector_norm(known_velocity, dim=-1)
                forward = known_velocity / speed.clamp_min(TARGET_FRAME_MIN_SPEED_MPS)[..., None]
                cos_yaw, sin_yaw = forward[:, :, None, None, :].unbind(-1)
                longitudinal, left = delta.unbind(-1)
                rotated = torch.stack((cos_yaw * longitudinal - sin_yaw * left,
                                       sin_yaw * longitudinal + cos_yaw * left), dim=-1)
                use_direction = speed >= TARGET_FRAME_MIN_SPEED_MPS
                delta = torch.where(use_direction[:, :, None, None, None], rotated, delta)
            delta = delta + known_velocity[:, :, None, None, :] * self.future_dt_s
        if self.decoder != "direct":
            delta = delta.cumsum(dim=3)
        pred=torch.where(usable[:,:,None,None,None],anchor[:,:,None,None,:]+delta,0.)
        logits=torch.where(usable[...,None],self.logits(z),0.)
        out=dict(pred=pred,mode_logits=logits,weights=logits.softmax(-1)*usable[:,:,None],prediction_valid=usable)
        if return_diagnostics:
            out.update(gate_weight=gate,time_valid=time_valid,adjacency=adj,edge_features=edges,lane_valid=lane_valid)
        return out


def scene_loss(output, truth, future_mask, target_mask=None, *, endpoint_weight=0.0):
    """只给第一个目标标注时使用同一既有 N07 损失，不把邻车当作负例。"""
    pred=output["pred"]
    truth=torch.as_tensor(truth,device=pred.device,dtype=pred.dtype)
    mask=torch.as_tensor(future_mask,device=pred.device)
    if truth.ndim==3:
        single={k:output[k][:,0] for k in ("pred","mode_logits","prediction_valid")}
        if target_mask is not None:
            target_mask=torch.as_tensor(target_mask,device=pred.device)
            if target_mask.ndim==2:
                target_mask=target_mask[:,0]
        return multimodal_loss(single,truth,mask,target_mask,endpoint_weight=endpoint_weight)
    if truth.ndim!=4 or truth.shape[:2]!=pred.shape[:2]:
        raise ValueError("场景监督必须对应场景第0目标或全部目标")
    flat={k:output[k].flatten(0,1) for k in ("pred","mode_logits","prediction_valid")}
    target=None if target_mask is None else torch.as_tensor(target_mask,device=pred.device).flatten()
    return multimodal_loss(flat,truth.flatten(0,1),mask.flatten(0,1),target,endpoint_weight=endpoint_weight)
