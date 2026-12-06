"""N22 的单因素模型对照。所有实验先构建同一 N21 网络，按臂移除相应计算。"""
import torch
from torch import nn

from occluactisafe.prediction.rc_stgt import RCSTGT


ARMS = ("vehicle_only", "equal_gate", "no_age", "no_relation_bias", "no_spatial", "no_map")


class EqualSourceFusion(nn.Module):
    """复用已初始化的来源编码器，在有效来源上取等权均值。"""
    def __init__(self, original):
        super().__init__()
        self.source_embedding = original.source_embedding
        self.encoder = original.encoder
        self.missing = original.missing

    def forward(self, x, field_mask, observed, state, sample_dt, age_sec):
        if x.ndim != 5 or x.shape[-2:] != (2, 12) or x.shape != field_mask.shape:
            raise ValueError("来源特征应为 [B,N,T,2,12]")
        if any(v.shape != x.shape[:-1] for v in (state, observed, sample_dt, age_sec)):
            raise ValueError("来源时刻、掩码和观测形状不一致")
        if any(v.dtype != torch.bool for v in (field_mask, state, observed)):
            raise ValueError("来源与字段掩码应为 bool")
        if not torch.isfinite(x[field_mask]).all():
            raise ValueError("有效来源字段含非有限数")
        fields = field_mask & state[..., None]
        values = torch.where(fields, x, 0.)
        dt = torch.where(state, sample_dt, 0.)
        age = torch.where(fields[..., 8], age_sec, 0.)
        if not (torch.isfinite(dt).all() & torch.isfinite(age).all()) or (dt < 0).any() or (age < 0).any():
            raise ValueError("有效观测年龄或时间间隔非法")
        tags = self.source_embedding.weight.expand(*x.shape[:-2], 2, 8)
        encoded = self.encoder(torch.cat((values, fields, (observed & state)[..., None],
                                          state[..., None], dt[..., None], tags), dim=-1))
        weight = state.to(encoded.dtype) / state.sum(dim=-1, keepdim=True).clamp_min(1)
        valid = state.any(-1)
        fused = (weight[..., None] * encoded).sum(-2)
        return torch.where(valid[..., None], fused, self.missing), valid, weight


class ZeroRelationBias(nn.Module):
    def __init__(self, heads):
        super().__init__()
        self.heads = heads

    def forward(self, edge):
        return edge.new_zeros((*edge.shape[:-1], self.heads))


class NoPolylines(nn.Module):
    def forward(self, points, mask):
        # 无地图臂不编码任何端点，也不物化一个隐藏维度的占位矩阵。
        return None, mask.new_zeros(mask.shape[:2])


class SkipMapAttention(nn.Module):
    def forward(self, agents, usable, lanes, lane_valid):
        return agents


class AblatedRCSTGT(RCSTGT):
    def __init__(self, arm, **settings):
        if arm not in ARMS:
            raise ValueError(f"未知的 N22 RC-STGT 消融 {arm}")
        super().__init__(**settings)
        self.arm = arm
        if arm == "equal_gate":
            self.fusion = EqualSourceFusion(self.fusion)
        elif arm == "no_relation_bias":
            for block in self.spatial:
                block.bias = ZeroRelationBias(block.heads)
        elif arm == "no_spatial":
            self.spatial = nn.ModuleList()
        elif arm == "no_map":
            self.map = NoPolylines()
            self.cross = SkipMapAttention()

    def forward(self, batch, return_diagnostics=False):
        if self.arm in ("vehicle_only", "no_age", "no_map"):
            batch = self._restrict_inputs(batch)
        return super().forward(batch, return_diagnostics=return_diagnostics)

    def _restrict_inputs(self, batch):
        inputs = batch.copy()
        if self.arm == "vehicle_only":
            for name in ("feature_mask", "state_mask", "observed_mask", "sample_dt", "age_sec"):
                value = torch.as_tensor(inputs[name]).clone()
                if name == "feature_mask":
                    value[..., 1, :] = False
                else:
                    value[..., 1] = 0
                inputs[name] = value
            vehicle_present = inputs["state_mask"][..., 0].any(-1)
            inputs["agent_mask"] = torch.as_tensor(inputs["agent_mask"]) & vehicle_present
        elif self.arm == "no_age":
            mask = torch.as_tensor(inputs["feature_mask"]).clone()
            mask[..., 8] = False
            inputs["feature_mask"] = mask
            for name in ("age_sec", "anchor_age", "anchor_age_known"):
                inputs[name] = torch.zeros_like(torch.as_tensor(inputs[name]))
        else:
            # 除道路折线外，车辆图还使用地图推得的同车道和冲突关系。
            for name in ("same_lane", "same_lane_known", "conflict", "conflict_known"):
                inputs[name] = torch.zeros_like(torch.as_tensor(inputs[name]))
        return inputs


def make_variant(arm, **settings):
    """返回原始完整模型或仅一处实验臂；模型接受原 N21 的输入/监督契约。"""
    if arm == "full":
        return RCSTGT(**settings)
    return AblatedRCSTGT(arm, **settings)
