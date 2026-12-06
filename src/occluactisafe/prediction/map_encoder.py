"""按点掩码池化车道折线，并显式提供空地图表示。"""
import torch
from torch import nn


class PolylineEncoder(nn.Module):
    def __init__(self,features=12,width=128):
        super().__init__()
        self.point=nn.Sequential(nn.Linear(features,width),nn.GELU(),nn.Linear(width,width))

    def forward(self,points,mask):
        if points.shape[:-1]!=mask.shape or mask.dtype!=torch.bool or not torch.isfinite(points[mask]).all():
            raise ValueError("有效车道点或车道掩码不合法")
        encoded=self.point(torch.where(mask[...,None],points,0.))
        mean=torch.where(mask[...,None],encoded,0.).sum(-2)/mask.sum(-1,keepdim=True).clamp_min(1)
        return mean,mask.any(-1)


class MapCrossAttention(nn.Module):
    def __init__(self,width=128,heads=8,ffn=256,dropout=.1):
        super().__init__()
        self.no_map=nn.Parameter(torch.zeros(1,1,width))
        self.attention=nn.MultiheadAttention(width,heads,dropout=dropout,batch_first=True)
        self.first,self.second=nn.LayerNorm(width),nn.LayerNorm(width)
        self.ffn=nn.Sequential(nn.Linear(width,ffn),nn.GELU(),nn.Dropout(dropout),nn.Linear(ffn,width))
        self.drop=nn.Dropout(dropout)

    def forward(self,z,usable,lanes,valid):
        b=z.shape[0]
        context=torch.cat((lanes,self.no_map.expand(b,-1,-1)),1)
        keys=torch.cat((valid,torch.ones(b,1,device=z.device,dtype=torch.bool)),1)
        h,_=self.attention(z,context,context,key_padding_mask=~keys,need_weights=False)
        result=self.first(z+self.drop(h))
        result=self.second(result+self.drop(self.ffn(result)))
        return torch.where(usable[...,None],result,0.)
