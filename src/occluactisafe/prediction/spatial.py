"""用米制位姿、可用关系和冲突边生成车辆图，再使用逐头关系偏置。"""
import torch
from torch import nn

from .source_fusion import masked_softmax


def relation_graph(usable, anchor, velocity, heading, age, velocity_known, heading_known, age_known,
                   same_lane, conflict, same_lane_known, conflict_known, radius):
    both = usable[:,:,None] & usable[:,None,:]
    def difference(v):
        return v[:,None] - v[:,:,None]
    def known_pair(v):
        return v[:,None,:] & v[:,:,None] & both
    xy = difference(torch.where(usable[...,None],anchor,0.))
    velocity = torch.where((usable & velocity_known)[...,None],velocity,0.)
    heading = torch.where(usable & heading_known,heading,0.)
    age = torch.where(usable & age_known,age,0.)
    if not all(torch.isfinite(v).all() for v in (xy, velocity, heading, age)) or (age<0).any():
        raise ValueError("有效空间状态不是有限的米制状态")
    distance = torch.linalg.vector_norm(xy,dim=-1)
    dk, hk = known_pair(velocity_known), known_pair(heading_known)
    da = difference(heading)
    same_known, conflict_known = same_lane_known & both, conflict_known & both
    compound = conflict & conflict_known
    adjacency = both & ((distance<=radius) | compound)
    age_j = age[:,None,:].expand_as(distance)
    age_k = age_known[:,None,:] & both
    # 10个关系特征及5个可用标记，未知量只清零，不制造道路或运动关系。
    features = torch.cat((xy,torch.where(dk[...,None],difference(velocity),0.),
        torch.stack((torch.where(hk,da.sin(),0.),torch.where(hk,da.cos(),0.),distance,age_j,
                     same_lane & same_known,compound,same_known,conflict_known,dk,hk,age_k),-1)),-1)
    return adjacency,torch.where(both[...,None],features,0.)


class GraphAttentionBlock(nn.Module):
    def __init__(self,width=128,heads=8,ffn=256,dropout=.1):
        super().__init__()
        self.heads,self.size=heads,width//heads
        self.q,self.k,self.v=(nn.Linear(width,width) for _ in range(3))
        self.bias=nn.Sequential(nn.Linear(15,32),nn.GELU(),nn.Linear(32,heads))
        self.out=nn.Linear(width,width)
        self.first,self.second=nn.LayerNorm(width),nn.LayerNorm(width)
        self.ffn=nn.Sequential(nn.Linear(width,ffn),nn.GELU(),nn.Dropout(dropout),nn.Linear(ffn,width))
        self.dropout=nn.Dropout(dropout)

    def forward(self,z,usable,adjacency,edge):
        b,n,width=z.shape
        def heads(layer):
            return layer(z).reshape(b,n,self.heads,self.size).transpose(1,2)
        scores=(heads(self.q) @ heads(self.k).transpose(-1,-2)) / self.size**.5
        logits=scores+self.bias(edge).permute(0,3,1,2)
        attn=masked_softmax(logits,adjacency[:,None],dim=-1)
        context=(attn @ heads(self.v)).transpose(1,2).reshape(b,n,width)
        z=self.first(z+self.dropout(self.out(context)))
        z=self.second(z+self.dropout(self.ffn(z)))
        return torch.where(usable[...,None],z,0.)
