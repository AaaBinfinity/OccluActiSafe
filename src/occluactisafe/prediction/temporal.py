"""仅对有合法历史的目标作双向窗口注意力，按最后有效时刻池化。"""
import torch
from torch import nn


class TemporalEncoder(nn.Module):
    def __init__(self, width=128, heads=8, ffn=256, layers=2, dropout=.1):
        super().__init__()
        self.time = nn.Sequential(nn.Linear(1,width), nn.GELU(), nn.Linear(width,width))
        block = nn.TransformerEncoderLayer(width,heads,ffn,dropout=dropout,activation="gelu",batch_first=True,norm_first=True)
        self.encoder = nn.TransformerEncoder(block,layers,enable_nested_tensor=False)

    def forward(self, fused, time_valid, times, agent_mask):
        b,n,t,width = fused.shape
        if times.shape != (b,t) or not torch.isfinite(times).all() or (times>1e-7).any() or (times[:,1:]<=times[:,:-1]).any():
            raise ValueError("相对历史时刻必须有限、递增且不晚于决策时刻")
        usable = agent_mask & time_valid.any(-1)
        h = fused + self.time(times[...,None])[:,None]
        selected = h[usable]
        rows = time_valid[usable]
        result = h.new_zeros(b,n,width)
        if len(selected):
            encoded = self.encoder(selected,src_key_padding_mask=~rows)
            last = torch.where(rows,torch.arange(t,device=h.device),-1).amax(-1)
            result[usable] = encoded[torch.arange(len(last),device=h.device),last]
        return result,usable
