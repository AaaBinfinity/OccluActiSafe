"""在每个历史时刻按可用性、质量和物理观测年龄融合两个观测源。"""
import torch
from torch import nn
from torch.nn import functional as F


def masked_softmax(logits, valid, dim=-1):
    scores = logits.float().masked_fill(~valid, -torch.inf)
    maximum = scores.amax(dim=dim, keepdim=True)
    maximum = torch.where(torch.isfinite(maximum), maximum, 0.)
    exp = torch.exp(scores - maximum)
    return exp / exp.sum(dim=dim, keepdim=True).clamp_min(1e-12)


class MaskedSourceFusion(nn.Module):
    def __init__(self, width=128):
        super().__init__()
        self.source_embedding = nn.Embedding(2, 8)
        self.encoder = nn.Sequential(nn.Linear(35, width), nn.GELU(), nn.Linear(width, width), nn.LayerNorm(width))
        self.gate = nn.Sequential(nn.Linear(9, 32), nn.GELU(), nn.Linear(32, 1))
        self.age_penalty = nn.Parameter(torch.zeros(()))
        self.missing = nn.Parameter(torch.zeros(width))

    def forward(self, x, field_mask, observed, state, sample_dt, age_sec):
        if x.ndim != 5 or x.shape[-2:] != (2,12) or x.shape != field_mask.shape:
            raise ValueError("来源特征应为 [B,N,T,2,12]")
        if any(a.shape != x.shape[:-1] for a in (state, observed, sample_dt, age_sec)):
            raise ValueError("来源时刻、掩码和观测形状不一致")
        if any(a.dtype != torch.bool for a in (field_mask, observed, state)):
            raise ValueError("来源与字段掩码应为 bool")
        if not torch.isfinite(x[field_mask]).all():
            raise ValueError("有效来源字段含非有限数")
        valid_fields = state[...,None] & field_mask
        x = torch.where(valid_fields, x, 0.)
        observed = state & observed
        dt = torch.where(state, sample_dt, 0.)
        age = torch.where(state & field_mask[...,8], age_sec, 0.)
        if not (torch.isfinite(dt).all() & torch.isfinite(age).all()) or (dt<0).any() or (age<0).any():
            raise ValueError("有效观测年龄或时间间隔非法")
        tag = self.source_embedding.weight.expand(*x.shape[:-2],2,8)
        encoded = self.encoder(torch.cat((x,valid_fields,observed[...,None],state[...,None],dt[...,None],tag),-1))
        quality = torch.cat((x[...,8:12],valid_fields[...,8:12],observed[...,None]),-1)
        logits = self.gate(quality).squeeze(-1) - F.softplus(self.age_penalty) * age / .1
        weight = masked_softmax(logits, state)
        time_valid = state.any(-1)
        fused = (encoded * weight[...,None]).sum(-2)
        return torch.where(time_valid[...,None], fused, self.missing),time_valid,weight
