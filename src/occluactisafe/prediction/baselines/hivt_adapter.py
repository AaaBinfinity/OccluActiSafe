"""从经版本与文件核验的清华 HiVT 源构建模型，适配项目历史、地图与目标坐标。"""
from dataclasses import dataclass
from functools import lru_cache
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import sys

import torch
from torch import nn


COMMIT = "8a5b4f82da5ab5c6eeacbf961aafbf2c883f437c"
TREE = "effb893df98a4bcd6ccb622462e101bfa6021959"


def _root(path):
    dataset = Path(os.environ.get("OCCLUACTISAFE_DATASET_ROOT","H:/OccluActiSafeDataset"))
    return Path(path or os.environ.get("N20_HIVT_ROOT",dataset/"environments/n20_hivt")).resolve()


def _sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


@lru_cache(maxsize=2)
def _runtime(root):
    manifest = root/"官方源码与版本.json"
    compat = root/"运行时兼容文件.json"
    if not manifest.is_file() or not compat.is_file():
        raise FileNotFoundError(f"请先运行 scripts/prepare_n20_hivt.py --dependencies：{root}")
    catalog = json.loads(manifest.read_bytes())
    changes = {r["file"]:r for r in json.loads(compat.read_bytes())}
    if (catalog["commit"],catalog["tree"]) != (COMMIT,TREE):
        raise ValueError("HiVT 官方提交身份改变")
    for r in catalog["files"]:
        if _sha(root/"upstream"/r["path"]) != r["sha256"]:
            raise ValueError(f"HiVT 原作者文件 SHA 不符：{r['path']}")
        if r["path"].startswith("projects/HiVT_plugin/"):
            plain = r["path"].removeprefix("projects/HiVT_plugin/")
            expected = changes[plain]["sha256"] if plain in changes else r["sha256"]
            if _sha(root/"compat"/plain) != expected:
                raise ValueError(f"HiVT 运行源 SHA 不符：{plain}")
    sys.path[:0] = [str(root/"compat"),str(root/"packages")]
    from models.hivt import HiVT
    from utils import TemporalData

    if not Path(sys.modules[HiVT.__module__].__file__).resolve().is_relative_to(root/"compat"):
        raise ImportError("检测到其他同名 HiVT 模型模块")
    return HiVT, TemporalData, dict(repo=catalog["repo"],commit=COMMIT,tree=TREE,
        manifest_sha256=_sha(manifest),compat_sha256=_sha(compat),
        dependencies={k:metadata.version(k) for k in ("torch","torch-geometric","pytorch-lightning","torchmetrics")})


def upstream_identity(upstream_root=None):
    return _runtime(_root(upstream_root))[2].copy()


@dataclass
class HiVTOutput:
    xy: torch.Tensor
    logits: torch.Tensor
    weights: torch.Tensor
    valid: torch.Tensor
    local_distribution: torch.Tensor
    rotation: torch.Tensor


class NoSupervisionError(ValueError):
    """本批没有可监督目标；调用方跳过优化更新并登记分母。"""


def scene_graph(batch, device, historical_steps, data_cls, radius=50.):
    """只从历史与静态地图打包；同图不同节点建边，掩码外的数值全部清零。"""
    def field(key, dtype):
        return torch.as_tensor(batch[key], dtype=dtype, device=device)

    pos, obs = field("positions",torch.float32),field("observed",torch.bool)
    if pos.ndim != 4 or pos.shape[-2:] != (historical_steps,2) or pos.shape[:-1] != obs.shape or pos.shape[1] < 1:
        raise ValueError("历史输入须为 [B,A,H,2] 并使用同形状观测掩码")
    pos = torch.where(obs.unsqueeze(-1),pos,0.)
    b,a,_ = obs.shape
    live = obs.any(-1)
    live[:,0] = True  # 无合法历史的目标仍占输出行；observed 全假，不伪造可见点。
    numbers = live.flatten().long().cumsum(0).view(b,a)-1
    targets = numbers[:,0]
    pairs = (live[:,:,None] & live[:,None,:]) & ~torch.eye(a,device=device,dtype=torch.bool)[None]
    ib,ii,ij = torch.where(pairs)
    edges = torch.stack((numbers[ib,ii],numbers[ib,ij]))
    coords = pos[live]
    seen = obs[live]
    bos = seen.clone()
    bos[:,1:] &= ~seen[:,:-1]
    x = torch.zeros_like(coords)
    x[:,1:] = torch.where((seen[:,1:] & seen[:,:-1]).unsqueeze(-1),coords[:,1:]-coords[:,:-1],0.)
    grid = torch.arange(historical_steps,device=device)[None].expand_as(seen)
    last = torch.where(seen,grid,-1).max(1).values
    prev = torch.where(seen & (grid < last[:,None]),grid,-1).max(1).values
    row = torch.arange(coords.shape[0],device=device)
    direction = coords[row,last.clamp_min(0)] - coords[row,prev.clamp_min(0)]
    angle = torch.where(prev >= 0,torch.atan2(direction[:,1],direction[:,0]),0.)

    lane_mask = field("lane_mask",torch.bool)
    lane_xy = field("lane_positions",torch.float32)
    vectors = field("lane_vectors",torch.float32)
    if lane_xy.shape != (*lane_mask.shape,2) or vectors.shape != lane_xy.shape or lane_xy.shape[0]!=b:
        raise ValueError("车道位置、方向及掩码形状不一致")
    lane_index = lane_mask.flatten().long().cumsum(0).reshape_as(lane_mask)-1
    delta = lane_xy[:,:,None] - pos[:,None,:,-1]
    il,l,n = torch.where(lane_mask[:,:,None] & obs[:,None,:,-1] & (delta.square().sum(-1)<radius**2))
    lane_edges = torch.stack((lane_index[il,l],numbers[il,n]))
    attrs = {k:field(k,torch.long)[lane_mask] for k in ("turn_directions","traffic_controls","is_intersections")}
    data = data_cls(x=x, positions=coords, edge_index=edges, y=None, num_nodes=len(coords), padding_mask=~seen,
                    bos_mask=bos, rotate_angles=angle, lane_vectors=vectors[lane_mask], lane_actor_index=lane_edges,
                    lane_actor_vectors=delta[il,l,n], **attrs)
    valid = obs[:,0,-1] & (obs[:,0].sum(-1)>=2)
    return data, targets, valid


class HiVTAdapter(nn.Module):
    def __init__(self, upstream_root=None, *, historical_steps=50, future_steps=50,
                 num_modes=6, embed_dim=64, dropout=.1):
        super().__init__()
        model, self.data_cls, _ = _runtime(_root(upstream_root))
        self.historical_steps, self.future_steps, self.num_modes = historical_steps, future_steps, num_modes
        self.network = model(historical_steps=historical_steps,future_steps=future_steps,num_modes=num_modes,
            rotate=True,node_dim=2,edge_dim=2,embed_dim=embed_dim,num_heads=8,dropout=dropout,
            num_temporal_layers=4,num_global_layers=3,local_radius=50.,parallel=True,lr=.0003,weight_decay=.01,T_max=64)

    def forward(self, batch):
        device = next(self.parameters()).device
        # 外层 nn.Module.to 会移动参数；Lightning 还独立追踪用于创建旋转矩阵的设备。
        if self.network.device != device:
            self.network.to(device)
        data, targets, valid = scene_graph(batch, device, self.historical_steps, self.data_cls)
        raw, logits = self.network(data)
        dist = raw[:,targets].permute(1,0,2,3)
        rot = data.rotate_mat[targets]
        xy = torch.matmul(dist[...,:2],rot[:,None].transpose(-1,-2))
        logits = logits[targets]
        return HiVTOutput(torch.where(valid[:,None,None,None],xy,0.), logits,
                          torch.softmax(logits,-1)*valid[:,None], valid, dist, rot)

    def loss(self, output, truth_relative, future_mask):
        """使用官方 Laplace/WTA 与软分类标签；项目比较只监督每场指定目标。"""
        dist = output.local_distribution
        mask = torch.as_tensor(future_mask,device=dist.device,dtype=torch.bool) & output.valid[:,None]
        target = torch.as_tensor(truth_relative,device=dist.device,dtype=dist.dtype)
        target = torch.bmm(torch.where(mask.unsqueeze(-1),target,0.),output.rotation)
        valid = mask.any(-1)
        if not valid.any():
            raise NoSupervisionError("没有具有合法历史和未来监督的目标")
        error = (torch.linalg.vector_norm(dist[...,:2]-target[:,None],dim=-1)*mask[:,None]).sum(-1)
        winner = error.argmin(-1)
        best = dist[torch.arange(len(dist),device=dist.device),winner]
        reg = self.network.reg_loss(best[mask],target[mask])
        soft = torch.softmax(-error[valid]/mask[valid].sum(-1,keepdim=True),-1).detach()
        cls = self.network.cls_loss(output.logits[valid],soft)
        return dict(loss=reg+cls,reg_loss=reg,cls_loss=cls)
