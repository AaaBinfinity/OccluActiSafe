"""用冻结图像特征和相机几何，从不同物理序列的同类粗框检索尺度与底面中心。"""
from collections import defaultdict

import numpy as np


def spatial_features(x):
    """视线与世界竖轴夹角度量在光学系计算，避免绝对平移。"""
    x = np.atleast_2d(x).astype(np.float64)
    ray = np.column_stack((x[:,1],x[:,2],np.ones(len(x))))
    up = x[:,9:12]
    norm = np.linalg.norm(up,axis=1)*np.linalg.norm(ray,axis=1)
    vertical = np.einsum("ij,ij->i",ray,up)/norm
    return np.column_stack((x[:,1]/.20,vertical/.035,x[:,3]/.35,x[:,4]/.35))


def weighted_median(values,weights):
    order = np.argsort(values,kind="stable")
    cdf = np.cumsum(weights[order])
    return float(values[order[np.searchsorted(cdf,cdf[-1]*.5)]])


class AppearanceBank:
    def __init__(self, side, metadata, features, embeddings, targets):
        self.side = side
        self.metadata = metadata
        self.geometry = spatial_features(features)
        self.embeddings = embeddings
        self.targets = targets
        if (len(metadata)!=len(features) or len(features)!=len(embeddings) or
                targets.shape!=(len(metadata),3) or not np.isfinite(targets).all() or
                not np.isfinite(self.geometry).all()):
            raise ValueError("unaligned_reference_library")
        self.group = defaultdict(list)
        for i,row in enumerate(metadata):
            if row["array_index"]!=i or row["side"]!=side or row["group"]!="fit_selection":
                raise ValueError("illegal_reference_bank_row")
            self.group[row["site"],row["category"]].append(i)
        self.group = {k:np.asarray(v) for k,v in self.group.items()}
        self.seq = np.asarray([r["seq"] for r in metadata])

    def retrieve(self, seq, site, category, features, appearance):
        indices = self.group.get((site,category))
        if indices is None:
            return None,[],"no_matching_site_side_coarse_class"
        indices = indices[self.seq[indices]!=seq]
        if not len(indices):
            return None,[],"no_other_physical_sequence"
        dist = np.mean((self.geometry[indices]-spatial_features(features)[0])**2,axis=1)
        geo_order = np.lexsort((indices,dist))[:128]
        ids = indices[geo_order]
        matrix = np.asarray(self.embeddings[ids],np.float32)
        q = np.asarray(appearance,np.float32)
        q_norm = np.linalg.norm(q)
        norms = np.linalg.norm(matrix,axis=1)
        if not np.isfinite(q_norm) or q_norm<=0 or not np.all(np.isfinite(norms)&(norms>0)):
            raise ValueError("invalid_frozen_appearance_feature")
        cosine_distance = 1.-np.clip(np.einsum("ij,j->i",matrix,q)/(norms*q_norm),-1.,1.)
        color_order = np.lexsort((ids,cosine_distance))
        appearance_ranks = np.argsort(color_order)
        combined = (np.arange(len(ids))+appearance_ranks) / (2*max(len(ids)-1,1))
        order = np.lexsort((ids,combined))
        seen = set()
        refs = []
        for j in order:
            idx = int(ids[j])
            row = self.metadata[idx]
            identity = row["seq"],row["track_id"]
            if identity in seen or not row["track_id"] or row["track_id"]=="-1":
                continue
            seen.add(identity)
            refs.append(dict(seq=row["seq"],site=site,side=self.side,category=category,array_index=idx,
                             distance=float(combined[j]),geometric_distance=float(dist[geo_order[j]]),
                             appearance_distance=float(cosine_distance[j])))
            if len(refs)==5:
                break
        if len(refs)<3:
            return None,refs,"fewer_than_three_independent_reference_tracks"
        y=self.targets[[r["array_index"] for r in refs]]
        weights=1./(.1+np.array([r["distance"] for r in refs]))
        return [weighted_median(v,weights) for v in y.T],refs,None
