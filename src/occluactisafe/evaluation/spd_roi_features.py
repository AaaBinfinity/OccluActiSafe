"""N18 SPD 冻结外观探针。只前向 YOLOv8x 骨干 0～6 层，按原行号保留特征。"""
import argparse
from collections import Counter
import hashlib
import io
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter
from uuid import uuid4

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import cv2
import numpy as np
from PIL import Image

from occluactisafe.data.adapters.spd import normalize_visible_box
from occluactisafe.evaluation.projection_metrics import file_sha, records
from occluactisafe.evaluation.spd_source_replay import dump, json_line
from occluactisafe.evaluation.spd_stereo_input import N17, SPLIT, SPLIT_SHA, WEIGHT, WEIGHT_SHA
from occluactisafe.experiments.detector_server import execution_lock


SIZES = {"fit_vehicle":19899, "fit_roadside":21432, "det":2619}
SIDES = {"vehicle-side":"fit_vehicle", "infrastructure-side":"fit_roadside"}
FAMILY = Path("artifacts/节点资料/N18_相机标定与视频融合/04_开发与复核")
MONO = FAMILY / "n18_spd_monocular_f7e0d726f4ec4240bf3e9f7878ffa133"
N15 = Path("artifacts/节点资料/N15_CARLA双视角标注与SPD审计/02_运行产物/n15_spd_44e46d24cda44ff7b3154c5d72abce5a/SPD冻结分组清单.json")
INPUTS = {SPLIT:SPLIT_SHA, WEIGHT:WEIGHT_SHA, N15:"8413b27634c834479931d3203a6275f6e286972e030c1104b1df492932e5431d",
          MONO/"选择序列逐标签拟合行号.jsonl":"d4dc384b52e8edb81ff9d4c59f2f789db9a66f7dfd6ac82ed5f747d1ed83c79d",
          MONO/"真实检测单目输出冻结.jsonl":"3da1a413e18e0a8d0a6707180cba6c59227be6627c5b04db90ca10441031111b",
          MONO/"选择序列特征与监督原值.npz":"c2223e7b020a52f77d367068229d9d131bf921fabaaa67752fe05223e579f72a"}
SIZE = 128
DIM = 3200
BATCH = 32


def crop_rgb(image, xyxy):
    x1,y1,x2,y2 = map(float, xyxy)
    if not all(map(math.isfinite,(x1,y1,x2,y2))) or x2 <= x1 or y2 <= y1:
        raise ValueError("裁片边框退化或含非有限值")
    h,w = image.shape[:2]
    dx,dy = .05*(x2-x1),.05*(y2-y1)
    left,top = max(0,math.floor(x1-dx)),max(0,math.floor(y1-dy))
    right,bottom = min(w,math.ceil(x2+dx)),min(h,math.ceil(y2+dy))
    if right <= left or bottom <= top:
        raise ValueError("裁片在图像之外")
    cw,ch = right-left,bottom-top
    scale = SIZE/max(cw,ch)
    rw,rh = max(1,round(cw*scale)),max(1,round(ch*scale))
    tile = np.full((SIZE,SIZE,3),114,dtype=np.uint8)
    px,py = (SIZE-rw)//2,(SIZE-rh)//2
    tile[py:py+rh,px:px+rw] = cv2.resize(image[top:bottom,left:right], (rw,rh), interpolation=cv2.INTER_LINEAR)
    return tile, dict(crop_ltrb_exclusive=[left,top,right,bottom], resized_wh=[rw,rh], pad_left_top=[px,py])


def pooled(feature):
    import torch
    from torch.nn import functional as f

    if feature.ndim != 4 or tuple(feature.shape[1:]) != (640,8,8) or feature.dtype != torch.float32:
        raise ValueError("冻结骨干第6层须返回 B×640×8×8 FP32")
    vector = torch.cat((feature.mean(dim=(2,3)), f.adaptive_avg_pool2d(feature,(2,2)).flatten(1)), dim=1)
    norm = torch.linalg.vector_norm(vector,dim=1,keepdim=True)
    if not torch.isfinite(norm).all() or (norm <= 0).any():
        raise ValueError("外观特征无法归一化")
    return vector/norm


def tensor_digest(tensors):
    h = hashlib.sha256()
    for name, value in sorted(tensors):
        arr = value.detach().cpu().contiguous().numpy()
        h.update(json.dumps([name,str(arr.dtype),arr.shape],separators=(",",":")).encode() + b"\n")
        h.update(arr.tobytes(order="C"))
    return h.hexdigest()


def group_for(row, allowed, episodes):
    key, side, site = row["key"],row["side"],row["site"]
    prefix, sensor, seq, fid = key.split("_")
    if (key not in allowed or prefix != "spd" or sensor != side or side not in SIDES
            or fid != row["frame"] or seq != row.get("sequence", row.get("seq"))):
        raise ValueError("帧缺少可核验的 train_keys 身份")
    return episodes[f"{site}-{seq}"]


def source_rows(dataset):
    split = json.loads((dataset/SPLIT).read_bytes())
    allowed = set(split["train_keys"])
    episodes = {}
    for info in split["sites"].values():
        ordered = sorted(info["fit_episodes"])
        for episode in ordered:
            episodes[episode] = "heldout_fit" if episode == ordered[-1] else "fit_selection"
    if Counter(episodes.values()) != {"fit_selection":19, "heldout_fit":4}:
        raise ValueError("19+4 整段序列分区异常")
    images = {f"spd_{r['side']}_{r['sequence_id']}_{r['frame_id']}":(r["source_file"],r["image_sha256"])
              for r in json.loads((dataset/N15).read_bytes())["files"]}
    fit_index = Counter()
    det_index = 0
    for fit, name in [(True,"选择序列逐标签拟合行号.jsonl"), (False,"真实检测单目输出冻结.jsonl")]:
        seen = set()
        for row in records(dataset/MONO/name):
            key,side = row["key"],row["side"]
            group = group_for(row,allowed,episodes)
            if key in seen:
                raise ValueError("同一分区出现重复帧")
            seen.add(key)
            image_path, rgb_sha = images[key]
            common = dict(key=key,side=side,group=group,site=row["site"],frame=row["frame"],
                          capture_us=row["image_us"],pose_support=row["pose_support"],size=row["size"])
            items = []
            if fit:
                if group != "fit_selection":
                    raise ValueError("禁止访问整段留出的标签裁片")
                directory = (dataset / "V2X-Seq-SPD/V2X-Seq-SPD" / side).resolve()
                path = (directory / row["relative_label"]).resolve()
                if not path.is_relative_to(directory):
                    raise ValueError("标签路径越界")
                raw = path.read_bytes()
                if hashlib.sha256(raw).hexdigest() != row["label_sha256"]:
                    raise ValueError("拟合框原件哈希改变")
                labels = {item["token"]:item for item in json.loads(raw)}
                for entry in row["labels"]:
                    if "array_index" not in entry:
                        continue
                    original = labels[entry["token"]]
                    if (entry["array_index"] != fit_index[side] or original["track_id"] != entry["track_id"]
                            or original["type"] != entry["raw_class"]):
                        raise ValueError("拟合样本身份与既有矩阵行号不匹配")
                    box = normalize_visible_box(original,*row["size"])["visible_box"]
                    items.append(dict(array=SIDES[side], array_index=fit_index[side], track_id=entry["track_id"],
                                      token=entry["token"], category=entry["coarse_class"],
                                      xyxy=[box[k] for k in ("xmin","ymin","xmax","ymax")]))
                    fit_index[side] += 1
                common["label_sha256"] = row["label_sha256"]
            else:
                if row["group"] != group:
                    raise ValueError("冻结检测与整段分组不一致")
                for track in row["tracks"]:
                    items.append(dict(array="det", array_index=det_index, track_id=track["track_id"],
                                      category=track["category"], xyxy=track["xyxy"]))
                    det_index += 1
            yield common, dataset/"V2X-Seq-SPD"/image_path, rgb_sha, items
    if {SIDES[s]:n for s,n in fit_index.items()} | {"det":det_index} != SIZES:
        raise ValueError("拟合或检测裁片总分母异常")


def extract(dataset, output):
    import torch
    from ultralytics import YOLO, __version__ as ultralytics_version

    if not torch.cuda.is_available():
        raise RuntimeError("N18 外观探针需要本机真实 CUDA")
    for relative, expected in INPUTS.items():
        if file_sha(dataset/relative) != expected:
            raise ValueError(f"冻结输入 SHA 改变：{relative}")
    with np.load(dataset/MONO/"选择序列特征与监督原值.npz") as old:
        for side, name in SIDES.items():
            if len(old[side+"_features"]) != SIZES[name]:
                raise ValueError("拟合行数不对应既有几何特征矩阵")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.cuda.set_device(0)
    model = YOLO(str(dataset/WEIGHT)).model.float().eval().requires_grad_(False)
    prefix = model.model[:7].to("cuda:0")
    if ([type(layer).__name__ for layer in prefix] != ["Conv","Conv","C2f","Conv","C2f","Conv","C2f"]
            or any(layer.f != -1 for layer in prefix) or prefix[6].cv2.conv.out_channels != 640):
        raise ValueError("官方骨干0～6层或通道结构改变")
    def state_hash():
        return dict(parameters=tensor_digest(model.named_parameters()), buffers=tensor_digest(model.named_buffers()))
    before = state_hash()
    model_info = dict(weight_sha256=WEIGHT_SHA, weight=str(dataset/WEIGHT), tensor_sha256_before=before,
        layers=[type(m).__name__ for m in prefix], input_size=SIZE, activation_shape=[640,8,8], feature_dim=DIM,
        pooling_order="global mean (C), adaptive2x2 (C,row,col), concatenate, L2 in FP32, cast float16",
        preprocessing="中心扩框1.1倍，左上floor、右下ceil及图界裁剪；等比线性插值，round取整最小1，奇数余量加在右/下；填充114；RGB/255。",
        gpu=torch.cuda.get_device_name(0), python=sys.version, platform=platform.platform(), torch=torch.__version__,
        ultralytics=ultralytics_version, cv2=cv2.__version__, batch=BATCH, train=False, detection_head_calls=0,
        git_commit=subprocess.check_output(["git","rev-parse","HEAD"], cwd=Path(__file__).resolve().parents[3],text=True).strip(),
        source_sha256=file_sha(__file__), input_sha256={k.as_posix():v for k,v in INPUTS.items()})
    dump(output/"裁片输入与冻结方案.json",model_info)
    arrays = {name:np.lib.format.open_memmap(output/(name+".npy"), mode="w+", dtype=np.float16, shape=(n,DIM))
              for name,n in SIZES.items()}
    pending, addresses = [], []
    batches = []
    def flush():
        if not pending:
            return
        tic = perf_counter()
        rgb = torch.from_numpy(np.stack(pending)).to(device="cuda:0",dtype=torch.float32).permute(0,3,1,2).div_(255.)
        vec = pooled(prefix(rgb.contiguous())).to(torch.float16).cpu().numpy()
        for (name, idx), v in zip(addresses,vec,strict=True):
            arrays[name][idx] = v
        batches.append(dict(batch=len(batches), crops=len(vec), transfer_forward_store_s=perf_counter()-tic))
        pending.clear()
        addresses.clear()
    counts = Counter()
    started = perf_counter()
    with torch.inference_mode(), (output/"查询裁片行号.jsonl").open("x",encoding="utf8") as queries, (
            output/"拟合裁片行号.jsonl").open("x",encoding="utf8") as fitted, (
            output/"逐帧RGB与来源.jsonl").open("x",encoding="utf8") as image_log:
        for row, path, image_sha, items in source_rows(dataset):
            raw = path.read_bytes()
            if hashlib.sha256(raw).hexdigest() != image_sha:
                raise ValueError(f"原生 RGB 与 N15 封存 SHA 不符：{row['key']}")
            with Image.open(io.BytesIO(raw)) as image:
                if image.format != "JPEG" or list(image.size) != row["size"]:
                    raise ValueError("JPEG 类型或真实尺寸与冻结记录不符")
                rgb = np.asarray(image.convert("RGB")) if items else None
            json_line(image_log,dict(**row,image=str(path), image_sha256=image_sha, boxes=len(items)))
            for item in items:
                tile, geometry = crop_rgb(rgb, item["xyxy"])
                index = dict(**item,key=row["key"], side=row["side"], group=row["group"], **geometry)
                is_det = item["array"] == "det"
                json_line(queries if is_det else fitted, index)
                pending.append(tile)
                addresses.append((item["array"],item["array_index"]))
                counts[item["array"]] += 1
                if len(pending) == BATCH:
                    flush()
        flush()
    for values in arrays.values():
        values.flush()
    elapsed = perf_counter()-started
    after = state_hash()
    if before != after or counts != SIZES:
        raise ValueError("模型参数/缓冲或裁片分母在前向期间发生变化")
    dump(output/"实际前向与参数核验.json",dict(tensor_sha256_after=after,model_sha_unchanged=True,batches=batches,
        crop_count=sum(counts.values()),counts=counts,wall_s=elapsed,peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),
        embedding_storage="little-endian float16 .npy; cast to float32 before inner product",input_tensor="float32 RGB/255",
        grad_steps=0,detector_head_calls=0))
    files = sorted(p for p in output.iterdir() if p.is_file())
    dump(output/"外观特征产物清单.json",dict(status="completed",files=[dict(file=p.name,bytes=p.stat().st_size,
                                                                        sha256=file_sha(p)) for p in files]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=Path(os.environ.get("OCCLUACTISAFE_DATASET_ROOT","H:/OccluActiSafeDataset")))
    args = parser.parse_args(argv)
    root = args.dataset_root.resolve(strict=True)
    with execution_lock(root/N17/".gpu_0.lock"):
        out = root/FAMILY/("n18_spd_roi_features_"+uuid4().hex)
        out.mkdir(parents=True,exist_ok=False)
        print(out,flush=True)
        try:
            extract(root,out)
        except Exception as exc:
            dump(out/"外观提取失败.json",dict(error=type(exc).__name__,message=str(exc)))
            raise


if __name__ == "__main__":
    main()
