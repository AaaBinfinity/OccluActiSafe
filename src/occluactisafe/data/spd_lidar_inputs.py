"""只读取作者 SPD train & val 分卷中已按项目拟合序列冻结的 PCD 成员。"""
import binascii
from collections import defaultdict
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import struct
import time
import zlib

import requests

from .adapters.spd import sha256_file


SPLIT_SHA = "c54497f364789bfa5140deb0ca404d54b316ac64e92f551a5c7239cb40fa9d03"
AUTHOR_README = "https://github.com/AIR-THU/DAIR-V2X#dataset-download"
FOLDER = "https://drive.google.com/drive/folders/1AomWNJjy5KMmjrb0BHHUfcelhEN5zuWn"
PARTS = {
    "infrastructure-side":("1kj0hI_Isy-_bLVgg2nhaIIska127INaL","1oYhVSj8IX8kYDHggDcMGsRyqwYaS8o4O"),
    "vehicle-side":("12m5AL8KQvsoOY_W2TA8MPGirKvd_ckYI","1xiOwP4UwazDGXlwgKasG6Ce3eZlLnTns"),
}


def select_fit_frames(root):
    split = root/"artifacts/节点资料/N17_检测器比较/01_最终结果/last_n17_site_20261205/partition/split.json"
    if sha256_file(split) != SPLIT_SHA:
        raise ValueError("拟合清单 SHA 不一致")
    cfg = json.loads(split.read_text("utf-8"))
    keys = set(cfg["train_keys"])
    base = root/"V2X-Seq-SPD/V2X-Seq-SPD"
    selection = []
    for side in PARTS:
        by_sequence = defaultdict(list)
        for row in json.loads((base/side/"data_info.json").read_text("utf-8")):
            key = f'spd_{side}_{row["sequence_id"]}_{row["frame_id"]}'
            if key in keys:
                by_sequence[row["sequence_id"]].append((key,row))
        for site, site_split in sorted(cfg["sites"].items()):
            episodes = sorted(site_split["fit_episodes"])[:-1]
            if not episodes:
                raise ValueError("该站没有可用于标定的拟合选择序列")
            samples = []
            for episode in dict.fromkeys((episodes[0],episodes[-1])):
                seq = episode.split("-")[-1]
                ordered = sorted(by_sequence[seq],key=lambda pair:int(pair[1]["pointcloud_timestamp"]))
                if len(episodes) == 1:
                    if int(ordered[-1][1]["pointcloud_timestamp"])-int(ordered[0][1]["pointcloud_timestamp"]) < 1_000_000:
                        raise ValueError("唯一拟合序列样本时距不足 1 秒")
                    samples.extend((ordered[0], ordered[-1]))
                else:
                    samples.append(ordered[len(ordered)//2])
            for key,row in samples:
                if row["intersection_loc"] != site:
                    raise ValueError("站点与发布元信息不一致")
                selection.append(dict(key=key,side=side,site=site,sequence_id=row["sequence_id"],frame_id=row["frame_id"],
                     pointcloud_timestamp_us=int(row["pointcloud_timestamp"]),image_timestamp_us=int(row["image_timestamp"]),
                     official_pointcloud_path=row["pointcloud_path"],calibration_role="fit_selection"))
    return selection


class PublicParts:
    def __init__(self, ids):
        self.ids = ids
        self.session = requests.Session()
        self.audit = []
        self.sizes = [self.fetch(index,0,0)[1] for index in range(len(ids))]

    def fetch(self, disk, start, end):
        # 服务器若忽略 Range，在读取正文前关闭。查询中带位置，避免中间缓存返回同一旧片段。
        if start < 0 or end < start or end - start > 8*1024*1024:
            raise ValueError("请求超出单段安全边界")
        params = dict(id=self.ids[disk],export="download",confirm="t",range_start=start,range_end=end)
        for attempt in range(5):
            try:
                with self.session.get("https://drive.usercontent.google.com/download",params=params,
                       headers={"Range":f"bytes={start}-{end}","Accept-Encoding":"identity"}, stream=True,
                       timeout=(10,30)) as response:
                    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range",""))
                    if response.status_code != 206 or not match or tuple(map(int,match.groups()[:2])) != (start,end):
                        raise IOError(f"服务器未返回指定范围：{response.status_code} {response.headers.get('Content-Range')}")
                    data = response.content
                    if len(data) != end-start+1:
                        raise IOError("Range 长度不符")
                    self.audit.append(dict(disk=disk,start=start,end=end,bytes=len(data),status=206))
                    return data,int(match[3])
            except (requests.RequestException,IOError) as err:
                if attempt == 4:
                    raise
                self.audit.append(dict(disk=disk,start=start,end=end,attempt=attempt+1,error=type(err).__name__))
                time.sleep(.3*(attempt+1))

    def read(self, disk, offset, length):
        if disk < 0 or disk >= len(self.sizes) or offset < 0 or length < 0:
            raise ValueError("无效分卷范围")
        parts = []
        while length:
            if disk >= len(self.sizes) or offset > self.sizes[disk]:
                raise ValueError("ZIP 指向分卷之外")
            size = min(self.sizes[disk]-offset,length,4*1024*1024)
            if size:
                data,current_size = self.fetch(disk,offset,offset+size-1)
                if current_size != self.sizes[disk]:
                    raise ValueError("下载中分卷大小改变")
                parts.append(data)
                offset += size
                length -= size
            if offset == self.sizes[disk]:
                disk += 1
                offset = 0
        return b"".join(parts)


def _extended(extra, uncompressed, compressed, offset, disk):
    pos = 0
    while pos+4 <= len(extra):
        tag,n = struct.unpack_from("<HH",extra,pos)
        payload = extra[pos+4:pos+4+n]
        pos += n+4
        if tag == 1:
            values = []
            k = 0
            for field, width in ((uncompressed,8),(compressed,8),(offset,8),(disk,4)):
                sentinel = 0xffff if width == 4 else 0xffffffff
                if field == sentinel:
                    if k+width > len(payload):
                        raise ValueError("ZIP64 扩展字段缺失")
                    field = int.from_bytes(payload[k:k+width],"little")
                    k += width
                values.append(field)
            return values
    return uncompressed,compressed,offset,disk


def directory(parts):
    last = len(parts.sizes)-1
    length = min(65557,parts.sizes[last])
    tail = parts.read(last,parts.sizes[last]-length,length)
    pos = tail.rfind(b"PK\x05\x06")
    if pos < 0:
        raise ValueError("没有标准 ZIP 目录结束标记")
    _,disk,cd_disk,_,entries,cd_size,cd_offset,comment_len = struct.unpack_from("<4s4H2IH",tail,pos)
    if pos+22+comment_len != len(tail):
        raise ValueError("ZIP 目录末尾身份不符")
    if pos >= 20 and tail[pos-20:pos-16] == b"PK\x06\x07":
        _,zip64_disk,zip64_offset,_ = struct.unpack_from("<4sIQI",tail,pos-20)
        fields = struct.unpack("<4sQ2H2I4Q",parts.read(zip64_disk,zip64_offset,56))
        if fields[0] != b"PK\x06\x06":
            raise ValueError("ZIP64 目录位置错误")
        _,_,_,_,disk,cd_disk,_,entries,cd_size,cd_offset = fields
    if disk != last or cd_size > 16*1024*1024 or entries > 100000:
        raise ValueError("分卷目录大小或身份异常")
    data = parts.read(cd_disk,cd_offset,cd_size)
    result = {}
    pos = 0
    for _ in range(entries):
        fields = struct.unpack_from("<4s6H3I5H2I",data,pos)
        signature,_,_,flags,method,_,_,crc,packed,size,n,e,c,source_disk,_,_,offset = fields
        if signature != b"PK\x01\x02":
            raise ValueError("中央目录成员错误")
        name = data[pos+46:pos+46+n]
        extra = data[pos+46+n:pos+46+n+e]
        pos += 46+n+e+c
        size,packed,offset,source_disk = _extended(extra,size,packed,offset,source_disk)
        path = PurePosixPath(name.decode("utf-8" if flags&0x800 else "cp437"))
        if path.suffix.lower() == ".pcd" and "__MACOSX" not in path.parts and not path.name.startswith("._"):
            if path.name in result:
                raise ValueError("PCD 文件名跨路径不唯一")
            result[path.name] = dict(name=name,disk=source_disk,offset=offset,compressed=packed,
                                     size=size,crc=crc,method=method,flags=flags)
    return result,dict(entries=entries,pcd_count=len(result),directory_bytes=cd_size,
                       directory_sha256=hashlib.sha256(data).hexdigest())


def member(parts, record):
    if record["flags"] & 1 or record["method"] not in (0,8) or not 0 < record["size"] <= 16*1024*1024:
        raise ValueError("不支持加密成员、压缩法或大小")
    if not 0 < record["compressed"] <= 16*1024*1024:
        raise ValueError("无效压缩成员大小")
    disk,offset = record["disk"],record["offset"]
    header = parts.read(disk,offset,30)
    signature,_,flags,method,_,_,_,_,_,n,e = struct.unpack("<4s5H3I2H",header)
    if signature != b"PK\x03\x04" or flags != record["flags"] or method != record["method"]:
        raise ValueError("本地文件头与中央目录不符")
    # 从成员开头读取恰好完整片段，同时兼容本地文件头横跨分卷的情况。
    blob = parts.read(disk,offset,30+n+e+record["compressed"])
    if blob[30:30+n] != record["name"]:
        raise ValueError("本地文件头名称错误")
    packed = blob[30+n+e:]
    raw = zlib.decompress(packed,-15) if method == 8 else packed
    if len(raw) != record["size"] or binascii.crc32(raw) != record["crc"]:
        raise ValueError("PCD 大小或独立 CRC32 失败")
    if b"FIELDS " not in raw[:2048] or b"DATA " not in raw[:2048] or b"POINTS " not in raw[:2048]:
        raise ValueError("PCD 头缺失")
    return raw
