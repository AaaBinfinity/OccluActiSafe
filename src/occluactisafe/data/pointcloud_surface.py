"""SPD 原始 PCD、按扫描去动态物体后的道路地面、带真实支持域的三角网。"""
from collections import defaultdict
from io import BytesIO
import struct

import numpy as np
from scipy.spatial import Delaunay, QhullError


def _lzf(data, size):
    """PCD binary_compressed 的 LZF 字节流。复制允许重叠的反向引用。"""
    out = bytearray()
    i = 0
    while i < len(data):
        ctrl = data[i]
        i += 1
        if ctrl < 32:
            n = ctrl+1
            if i+n > len(data):
                raise ValueError("truncated_pcd_literal")
            out.extend(data[i:i+n])
            i += n
        else:
            n = ctrl >> 5
            if n == 7:
                if i >= len(data):
                    raise ValueError("truncated_pcd_extended_length")
                n += data[i]
                i += 1
            if i >= len(data):
                raise ValueError("truncated_pcd_reference")
            offset = ((ctrl & 31) << 8)+data[i]+1
            i += 1
            if offset > len(out):
                raise ValueError("invalid_pcd_reference")
            n += 2
            for _ in range(n):
                out.append(out[-offset])
        if len(out)>size:
            raise ValueError("pcd_decompression_overrun")
    if len(out)!=size:
        raise ValueError("pcd_decompression_size_mismatch")
    return bytes(out)


def read_pcd(raw):
    """返回与原点号顺序一致的 XYZ、附加逐点时钟字段（若有）及原始头字段。"""
    stream = BytesIO(raw)
    header = {}
    while stream.tell() < 65536:
        line = stream.readline()
        if not line:
            raise ValueError("truncated_pcd_header")
        parts = line.decode("ascii").strip().split()
        if not parts or parts[0].startswith("#"):
            continue
        header[parts[0].upper()] = parts[1:]
        if parts[0].upper() == "DATA":
            break
    fields = header["FIELDS"]
    counts = list(map(int,header.get("COUNT",["1"]*len(fields))))
    sizes = list(map(int,header["SIZE"]))
    types = header["TYPE"]
    n = int(header["POINTS"][0])
    if (len(set(fields))!=len(fields) or not len(fields)==len(counts)==len(sizes)==len(types)
            or n<1 or n!=int(header["WIDTH"][0])*int(header["HEIGHT"][0])):
        raise ValueError("invalid_pcd_layout")
    columns = {}
    dtypes = [np.dtype("<"+{"F":"f","I":"i","U":"u"}[t]+str(s)) for t,s in zip(types,sizes)]
    stride = sum(s*c for s,c in zip(sizes,counts))
    kind = header["DATA"][0].lower()
    if kind == "ascii":
        table = np.loadtxt(stream,ndmin=2)
        if table.shape != (n,sum(counts)):
            raise ValueError("ascii_pcd_length_mismatch")
        start = 0
        for name,count in zip(fields,counts):
            columns[name] = table[:,start:start+count]
            start += count
    elif kind == "binary":
        binary = stream.read(stride*n)
        padding = stream.read()
        if len(binary) != stride*n or len(padding)>4096 or any(padding):
            raise ValueError("binary_pcd_length_mismatch")
        header["ZERO_PADDING_BYTES"]=[str(len(padding))]
        dtype = np.dtype([(k,t,(c,)) for k,t,c in zip(fields,dtypes,counts)])
        array = np.frombuffer(binary,dtype=dtype,count=n)
        columns = {k:array[k] for k in fields}
    elif kind == "binary_compressed":
        compressed,plain = struct.unpack("<II",stream.read(8))
        payload = stream.read(compressed)
        padding = stream.read()
        if plain != n*stride or len(payload)!=compressed or plain>1024**3 or len(padding)>4096 or any(padding):
            raise ValueError("invalid_compressed_pcd_length")
        header["ZERO_PADDING_BYTES"]=[str(len(padding))]
        unpacked = _lzf(payload,plain)
        start = 0
        for name,dtype,count in zip(fields,dtypes,counts):
            columns[name] = np.frombuffer(unpacked,dtype=dtype,offset=start,count=count*n).reshape(n,count)
            start += count*n*dtype.itemsize
    else:
        raise ValueError("unsupported_pcd_storage")
    xyz = np.column_stack([columns[k].reshape(n) for k in ("x","y","z")]).astype(float)
    times = {key:columns[key].copy() for key in fields if key.lower() in ("t","time","timestamp","offset_time")}
    return xyz,times,header


def scan_ground(xyz, labels, lidar_to_world, lanes_tree):
    """按官方点云曝光位姿取静态世界点。逐点保留来自原 PCD 的零基序号。"""
    valid = np.isfinite(xyz).all(axis=1)
    finite_n = int(valid.sum())
    for label in labels:
        center = [label["3d_location"][k] for k in "xyz"]
        length,width,height = [label["3d_dimensions"][k] for k in "lwh"]
        delta = xyz-center
        c,s = np.cos(label["rotation"]),np.sin(label["rotation"])
        in_box = (np.abs(c*delta[:,0]+s*delta[:,1]) <= length/2+.35)
        in_box &= np.abs(-s*delta[:,0]+c*delta[:,1]) <= width/2+.35
        in_box &= np.abs(delta[:,2]) <= height/2+.20
        valid &= ~in_box
    valid_ids = np.flatnonzero(valid)
    world = xyz[valid_ids] @ lidar_to_world[:3,:3].T + lidar_to_world[:3,3]
    road = lanes_tree.query(world[:,:2])[0]<=4.
    world = world[road]
    raw_ids = valid_ids[road]
    indices = np.floor(world[:,:2]/2.).astype(np.int64)
    cells,groups = np.unique(indices,axis=0,return_inverse=True)
    order = np.argsort(groups,kind="stable")
    positions = np.r_[0,np.cumsum(np.bincount(groups,minlength=len(cells)))]
    surface = {}
    kept = []
    for idx,cell in enumerate(cells):
        members = order[positions[idx]:positions[idx+1]]
        if len(members)<3:
            continue
        heights = world[members,2]
        q = np.percentile(heights,10.)
        selected = members[(heights>=q-.12)&(heights<=q+.20)]
        if len(selected)<3:
            continue
        points = world[selected]
        center = np.median(points[:,2])
        surface[tuple(cell)] = (float(center),float(np.median(np.abs(points[:,2]-center))),len(selected))
        kept.extend(raw_ids[selected].tolist())
    return surface,np.asarray(kept,dtype=np.int64),dict(raw=len(xyz),finite=finite_n,
        inside_label_volume=finite_n-len(valid_ids),within_road_buffer=len(world),ground_candidates=len(kept))


class MeasuredSurface:
    """仅有多个扫描支持的地面单元参加三角化，限制坡度、跨孔跨度及查询区域。"""
    def __init__(self, scans):
        observations = defaultdict(list)
        for scan_id,cells in scans.items():
            for key, value in cells.items():
                observations[key].append((scan_id,*value))
        self.supports = []
        vertices = []
        sigma = []
        for cell,rows in observations.items():
            if len(rows)<2:
                continue
            z = np.array([r[1] for r in rows])
            if np.ptp(z)>.30:
                continue
            height = np.median(z)
            vertices.append([2*cell[0]+1.,2*cell[1]+1.,height])
            sigma.append(float(np.median(np.abs(z-height)) + np.median([r[2] for r in rows])))
            self.supports.append([r[0] for r in rows])
        self.vertices = np.asarray(vertices,dtype=float).reshape(-1,3)
        self.sigma = np.asarray(sigma)
        self.delaunay = None
        if len(vertices)<3:
            return
        try:
            self.delaunay = Delaunay(self.vertices[:,:2])
        except QhullError:
            return
        vs = self.vertices[self.delaunay.simplices]
        dv = vs[:,1:]-vs[:,:1]
        slope = np.linalg.solve(dv[:,:,:2],dv[:,:,2,None])[:,:,0]
        self.offset = vs[:,0,2] - np.sum(slope*vs[:,0,:2],axis=1)
        edges = np.linalg.norm(vs[:,:,:2]-np.roll(vs[:,:,:2],shift=1,axis=1),axis=2)
        self.valid = (edges.max(axis=1)<=3.25)&(np.linalg.norm(slope,axis=1)<=np.tan(np.deg2rad(15.)))
        self.slope = slope

    def valid_simplex(self, xy):
        if self.delaunay is None:
            return None
        idx = int(self.delaunay.find_simplex(xy))
        return idx if idx>=0 and self.valid[idx] else None

    def plane(self, i):
        return np.r_[-self.slope[i],1.,-self.offset[i]]

    def intersect(self, center, direction):
        if self.delaunay is None:
            return None
        dot = direction[2]-self.slope@direction[:2]
        numerator = self.offset+self.slope@center[:2]-center[2]
        t = np.divide(numerator,dot,out=np.full_like(dot,-1.),where=np.abs(dot)>1e-8)
        idx=np.flatnonzero(self.valid & (t>0))
        xy=center[:2]+t[idx,None]*direction[:2]
        transform=self.delaunay.transform[idx]
        bary=np.einsum("nij,nj->ni",transform[:,:2],xy-transform[:,2])
        inside=(bary.min(axis=1)>=-1e-8)&(bary.sum(axis=1)<=1+1e-8)
        idx=idx[inside]
        if not len(idx):
            return None
        i=int(idx[np.argmin(t[idx])])
        return center+t[i]*direction,i

    def audit(self):
        valid = [] if self.delaunay is None else self.delaunay.simplices[self.valid].tolist()
        return dict(vertices_xyz=self.vertices.tolist(),supported_by_scans=self.supports,
                    vertical_scatter_m=self.sigma.tolist(),valid_triangles=valid)
