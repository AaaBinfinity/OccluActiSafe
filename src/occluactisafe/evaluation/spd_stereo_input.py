"""N18 拟合集双侧 RGB。按官方对应与冻结 train_keys 选取窗口，封存像素输出。"""
from collections import Counter, defaultdict
from dataclasses import asdict
import io
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter
from uuid import uuid4

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from PIL import Image

from occluactisafe.common.config import PROJECT_ROOT
from occluactisafe.data.adapters.spd import resolve_index_path
from occluactisafe.experiments.detector_server import execution_lock
from occluactisafe.experiments.detector_vru import timed_detector_call
from occluactisafe.experiments.resolution_trial import CLASSES, ForwardBudget
from occluactisafe.experiments.run_store import append_json, manifest, now, read_json, sha256, write_json
from occluactisafe.perception.adapters.ultralytics import UltralyticsDetector
from occluactisafe.perception.nms_backend import locked_nms_backend
from occluactisafe.perception.tracker import ByteTrack
from occluactisafe.perception.types import TrackNamespace

SIDES = ("vehicle-side","infrastructure-side")
SPLIT_SHA = "c54497f364789bfa5140deb0ca404d54b316ac64e92f551a5c7239cb40fa9d03"
WEIGHT_SHA = "1af377ba4af101f93c2c602c99b78763a4954af424e96ba9129e483419403f3f"
OUTPUT_NAME = "拟合集双侧RGB推理.jsonl"
N17 = Path("artifacts/节点资料/N17_检测器比较")
WEIGHT = N17/"01_最终结果/last_n17_site_20261205_round01_yolov8x_seed17/YOLOv8x/seed_17/训练/weights/best.pt"
SPLIT = N17/"01_最终结果/last_n17_site_20261205/partition/split.json"


def contiguous(a, b):
    return all(int(b[s]["frame_id"]) == int(a[s]["frame_id"]) + 1
               and 0 < b[s]["timestamp_us"] - a[s]["timestamp_us"] <= 200_000 for s in SIDES)


def select_pairs(pairs, *, limit=8):
    """先取最长连续段，长度相同选较早段；不足上限再取次长，最终按采集时刻回放。"""
    ordered = sorted(pairs,key=lambda p:p[SIDES[0]]["timestamp_us"])
    segments = []
    for i, pair in enumerate(ordered):
        if i == 0 or not contiguous(ordered[i-1],pair):
            segments.append([])
        segments[-1].append(pair)
    picked = []
    for segment in sorted(segments,key=lambda rows:-len(rows)):
        picked.extend(segment[:limit-len(picked)])
        if len(picked) == limit:
            break
    picked.sort(key=lambda p:p[SIDES[0]]["timestamp_us"])
    segment_id = 0
    for i,row in enumerate(picked):
        if i == 0 or not contiguous(picked[i-1],row):
            segment_id += 1
        yield row,segment_id


def sample_plan(dataset):
    split_path = dataset/SPLIT
    if sha256(split_path) != SPLIT_SHA:
        raise ValueError("冻结分区 SHA 改变")
    split = read_json(split_path)
    allowed = set(split["train_keys"])
    spd = dataset/"V2X-Seq-SPD"
    official = spd/"V2X-Seq-SPD"
    meta, hashes = {}, {str(split_path):SPLIT_SHA}
    for side in SIDES:
        path = official/side/"data_info.json"
        hashes[str(path)] = sha256(path)
        for row in read_json(path):
            seq,fid = row["sequence_id"],row["frame_id"]
            key = f"spd_{side}_{seq}_{fid}"
            if key in allowed:
                if key in meta:
                    raise ValueError("拟合侧索引身份重复")
                meta[key] = dict(key=key,side=side,sequence_id=seq,frame_id=fid,
                                 timestamp_us=int(row["image_timestamp"]),relative_image=row["image_path"],
                                 site=row["intersection_loc"])
    pair_path = official/"cooperative/data_info.json"
    hashes[str(pair_path)] = sha256(pair_path)
    by_seq = defaultdict(list)
    for row in read_json(pair_path):
        seq = row["vehicle_sequence"]
        if seq != row["infrastructure_sequence"]:
            continue
        pair = {}
        for side,prefix in zip(SIDES,("vehicle","infrastructure")):
            key = f"spd_{side}_{seq}_{row[prefix+'_frame']}"
            if key in meta:
                pair[side] = meta[key]
        if len(pair) == 2:
            by_seq[seq].append(pair)
    work, episodes = [], []
    for site, groups in sorted(split["sites"].items()):
        fit = sorted(groups["fit_episodes"])
        for episode in fit:
            seq = episode.rsplit("-",1)[-1]
            group = "heldout_fit" if episode == fit[-1] else "fit_selection"
            selected = list(select_pairs(by_seq[seq]))
            info = dict(episode=episode,site=site,group=group,eligible_pairs=len(by_seq[seq]),
                        selected_pairs=len(selected),segments=len(set(seg for _,seg in selected)))
            episodes.append(info)
            if not selected:
                raise ValueError(f"没有两侧均属于 train_keys 的官方配对：{episode}")
            for pair,segment in selected:
                pair_id = ":".join((seq,pair[SIDES[0]]["frame_id"],pair[SIDES[1]]["frame_id"]))
                for side in SIDES:
                    frame = pair[side]
                    if frame["site"]!=site or frame["key"] not in allowed:
                        raise ValueError("帧的物理路口或冻结拟合来源不符")
                    image_path,_ = resolve_index_path(spd,side,frame["relative_image"],kind="image")
                    if image_path is None:
                        raise FileNotFoundError(frame["relative_image"])
                    work.append(dict(**frame,group=group,episode_id=episode,segment_id=segment,pair_id=pair_id,
                                     image=str(image_path),rgb_sha256=sha256(image_path),
                                     timestamp_s=frame["timestamp_us"]/1_000_000))
    if (len(episodes)!=23 or sum(e["group"]=="heldout_fit" for e in episodes)!=4
            or len(work)>368 or len({f["key"] for f in work})!=len(work)):
        raise ValueError("声明的23拟合序列/4留出序列/最多368个唯一RGB不符")
    return {"source_metadata_sha256":hashes,"episodes":episodes,"frames":work}


def infer(dataset, out, work):
    import torch
    from ultralytics import YOLO, __version__
    weight = dataset/WEIGHT
    if not torch.cuda.is_available() or sha256(weight)!=WEIGHT_SHA:
        raise RuntimeError("CUDA 或冻结权重不可用")
    torch.cuda.set_device(0)
    def load(row):
        from hashlib import sha256 as digest
        raw = Path(row["image"]).read_bytes()
        if digest(raw).hexdigest()!=row["rgb_sha256"]:
            raise ValueError("冻结拟合 RGB 改变")
        with Image.open(io.BytesIO(raw)) as im:
            return np.array(im.convert("RGB"))
    counts = Counter()
    with execution_lock(dataset/N17/".gpu_0.lock"), locked_nms_backend("torchvision") as backend:
        model = YOLO(str(weight))
        detector = UltralyticsDetector(model, class_map=dict(enumerate(CLASSES)), confidence=.01, imgsz=1280,
                                       device="0", predict_kwargs=dict(classes=list(range(len(CLASSES))),
                                       quantize=32,iou=.7,max_det=300,nms=True))
        guard = ForwardBudget(1280,out/"前向预算核验.json",scored_frames=len(work))
        trackers = {}
        try:
            guard.attach(model,CLASSES,__version__)
            def predict(rgb,row,namespace,phase):
                guard.begin(phase)
                result = detector.detect_for_scoring(rgb,frame_id=row["frame_id"],
                                                     timestamp_s=row["timestamp_s"],namespace=namespace)
                if result[0].status == "error":
                    raise RuntimeError(result[0].error_message)
                guard.finish()
                return result
            first = work[0]
            rgb = load(first)
            for _ in range(20):
                predict(rgb,first,TrackNamespace("spd",first["side"],"fit-warmup"),"warmup")
            guard.end_warmup()
            for row in work:
                rgb = load(row)
                namespace = TrackNamespace("spd",row["side"],row["episode_id"])
                chain = (namespace,row["segment_id"])
                if chain not in trackers:
                    trackers[chain] = ByteTrack()
                torch.cuda.synchronize()
                prediction,obs,t0,t1,tb = timed_detector_call(
                    lambda: predict(rgb,row,namespace,"model_val"),torch.cuda.synchronize)
                packet,raw = prediction
                tracks = []
                for t in trackers[chain].track(packet):
                    item = asdict(t)
                    item["track_id"] = f"{t.track_id}:segment-{row['segment_id']}"
                    tracks.append(item)
                torch.cuda.synchronize()
                elapsed = perf_counter() - t0
                record = dict(**row,namespace=asdict(namespace),width=packet.width,height=packet.height,
                      status=packet.status,error=None,detections=[asdict(d) for d in raw],tracks=tracks,
                      vru_observation=dict(source_id=WEIGHT_SHA+"/"+row["key"],**obs),
                      detector_ms=1000*(t1-t0),vru_end_to_end_ms=1000*(tb-t0),detection_tracking_ms=1000*elapsed)
                append_json(out/OUTPUT_NAME,record)
                counts[row["group"]] += 1
            guard.verify_complete()
            return dict(weight_sha256=WEIGHT_SHA,weight=str(weight),forward=guard.report(),
                        backend=str(backend),gpu=torch.cuda.get_device_name(0),torch=torch.__version__,
                        ultralytics=__version__,group_counts=dict(counts),model_training_attempts=0,
                        ledger_sha256=sha256(out/OUTPUT_NAME))
        finally:
            guard.close()


def run(dataset):
    root = Path(dataset).expanduser().resolve(strict=True)
    run_id = "n18_spd_stereo_input_"+uuid4().hex
    out = root/"artifacts/节点资料/N18_相机标定与视频融合/04_开发与复核"/run_id
    out.mkdir(parents=True,exist_ok=False)
    print(out,flush=True)
    status = {"status":"running","started_at":now(),"run_id":run_id,"platform":platform.platform(),
              "python":sys.version,"executable":sys.executable}
    try:
        paths = [Path(__file__).resolve(), *(PROJECT_ROOT/"src/occluactisafe"/part for part in (
            "experiments/detector_vru.py","experiments/resolution_trial.py","perception/nms_backend.py",
            "perception/adapters/ultralytics.py","experiments/detector_server.py","perception/tracker.py",
            "perception/types.py","data/adapters/spd.py","experiments/run_store.py"))]
        status["commit"] = subprocess.check_output(["git","rev-parse","HEAD"],cwd=PROJECT_ROOT,text=True).strip()
        status["source_sha256"] = {p.relative_to(PROJECT_ROOT).as_posix():sha256(p) for p in paths}
        plan = sample_plan(root)
        plan_path = out/"拟合双端分区与图像冻结.json"
        write_json(plan_path,plan)
        status.update(plan_sha256=sha256(plan_path), partition="SPD fit only",
                      counter_phase="N17 ForwardBudget internally calls scored RGB 'model_val'")
        os.environ.update(YOLO_OFFLINE="true",YOLO_AUTOINSTALL="false",YOLO_CONFIG_DIR=str(out/"框架配置"))
        status.update(result=infer(root,out,plan["frames"]),status="completed")
    except BaseException as exc:
        status.update(status="failed", reason=repr(exc))
        raise
    finally:
        status["finished_at"] = now()
        write_json(out/"双侧RGB推理收尾.json",status)
        write_json(out/"产物清单.json",manifest(out))
    return out


if __name__ == "__main__":
    run(os.environ.get("OAS_DATASET_ROOT","H:/OccluActiSafeDataset"))
