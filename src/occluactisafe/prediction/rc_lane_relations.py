"""用发布的车道边界唯一定位当前观测；未知路线不填为已证的冲突关系。"""
from collections import defaultdict
from functools import lru_cache
import json
from pathlib import Path

from matplotlib.path import Path as Polygon
import numpy as np

from .hivt_data import file_sha


def points(items):
    return np.array([list(map(float,p.strip("()").split(","))) for p in items],dtype=np.float64)


def cross(a,b):
    return a[...,0]*b[...,1]-a[...,1]*b[...,0]


def proper_cross(a,b):
    """中心线段的严格内部交叉；共线、端点相接不能用作横穿证据。"""
    start,stop=a[:-1,None],a[1:,None]
    lo,hi=b[None,:-1],b[None,1:]
    uv,st=stop-start,hi-lo
    p,q=cross(uv,lo-start),cross(uv,hi-start)
    r,s=cross(st,start-lo),cross(st,stop-lo)
    return bool(((p*q < -1e-8)&(r*s < -1e-8)).any())


class RoadRelations:
    def __init__(self, items):
        self.tile=20.
        self.tiles=defaultdict(list)
        self.roads=[]
        for name,center,left,right,intersection in items:
            if len(left)<2 or len(right)<2:
                continue
            if np.linalg.norm(left[0]-right[0]) < np.linalg.norm(left[0]-right[-1]):
                right=right[::-1]
            ring=np.concatenate([left,right,left[:1]])
            lower,upper=ring.min(0),ring.max(0)
            a,b=np.floor(lower/self.tile).astype(int),np.floor(upper/self.tile).astype(int)
            index=len(self.roads)
            self.roads.append((name,center,Polygon(ring),lower,upper,intersection,ring))
            for i in range(a[0],b[0]+1):
                for j in range(a[1],b[1]+1):
                    self.tiles[(i,j)].append(index)

    @classmethod
    def read(cls,root,identities):
        ordered=sorted(identities.items(),key=lambda p:int(Path(p[0]).stem.removeprefix("yizhuang_hdmap")))
        return cls.from_files(root, ordered)

    @classmethod
    def from_files(cls,root,ordered):
        """依据明确的发布顺序和文件 SHA 建立车道关系索引。"""
        unique={}
        for name,expected in ordered:
            path=root/name
            if file_sha(path)!=expected:
                raise ValueError("N21 所用路网与 N20 发布图身份不一致")
            for lane,row in json.loads(path.read_bytes())["LANE"].items():
                # N20 同 ID 发布中心线/模型属性已证相同；边界也固定采用同一最后来源。
                unique[lane]=(row["centerline"],row["left_boundary"],row["right_boundary"],row["is_intersection"])
        return cls((key,points(v[0]),points(v[1]),points(v[2]),v[3]) for key,v in sorted(unique.items()))

    def locate(self,xy):
        found=-1
        for i in self.tiles[tuple(np.floor(xy/self.tile).astype(int))]:
            _,_,polygon,lo,hi,_,ring=self.roads[i]
            if np.any(xy<lo) or np.any(xy>hi) or not polygon.contains_point(xy):
                continue
            d=np.diff(ring,axis=0)
            mag=np.maximum(np.einsum("ij,ij->i",d,d),1e-18)
            u=np.clip(np.einsum("ij,ij->i",xy-ring[:-1],d)/mag,0,1)
            dist2=np.sum((ring[:-1]+u[:,None]*d-xy)**2,axis=1)
            if np.min(dist2)<.1**2 or found>=0:
                return -1
            found=i
        return found

    @lru_cache(maxsize=65536)
    def conflict(self,a,b):
        if a==b:
            return False, True
        ca=self.roads[a]
        cb=self.roads[b]
        if not ca[5] or not cb[5]:
            return False,False
        return proper_cross(ca[1],cb[1]),True

    def relations(self,xy,slots):
        assigned=np.full(slots,-1,np.int32)
        assigned[:len(xy)]=[self.locate(p) for p in xy]
        values=np.zeros((slots,slots),bool)
        known=np.zeros_like(values)
        for i in np.flatnonzero(assigned>=0):
            for j in np.flatnonzero(assigned[i:]>=0)+i:
                val,k=self.conflict(*sorted((int(assigned[i]),int(assigned[j]))))
                values[i,j]=values[j,i]=val
                known[i,j]=known[j,i]=k
        return assigned,values,known
