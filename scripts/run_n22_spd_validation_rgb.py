"""在 N15 模型验证路口逐帧复用 N17 冻结权重和 N18 双侧 RGB 检测跟踪。"""
from collections import defaultdict
import json
import os
from pathlib import Path
import sys
import traceback
from uuid import uuid4

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from occluactisafe.evaluation.spd_stereo_input import infer,OUTPUT_NAME,WEIGHT_SHA
from occluactisafe.experiments.run_store import sha256,write_json

ROOT=Path("artifacts/节点资料/N22_预测模型统一比较")
N15=Path("artifacts/节点资料/N15_CARLA双视角标注与SPD审计/02_运行产物/n15_spd_44e46d24cda44ff7b3154c5d72abce5a/SPD冻结分组清单.json")
SPLIT_SHA="8413b27634c834479931d3203a6275f6e286972e030c1104b1df492932e5431d"
FINAL="亦庄08双侧原图检测与像素轨迹.jsonl"


def validation_frames(dataset):
    split=dataset/N15
    if sha256(split)!=SPLIT_SHA:
        raise ValueError("N15 划分身份变化")
    groups=defaultdict(list)
    for r in json.loads(split.read_bytes())["files"]:
        if r["project_role"]=="model_val":
            if not r["project_input_allowed"] or r["intersection_loc"]!="yizhuang08":
                raise ValueError("验证路口或权限与冻结元信息不同")
            groups[r["sequence_id"],r["side"]].append(r)
    frames=[]
    for (seq,side),group in sorted(groups.items()):
        last_time=last_fid=None
        segment=0
        for r in sorted(group,key=lambda item:(int(item["image_timestamp"]),item["frame_id"])):
            ts=int(r["image_timestamp"])
            fid=r["frame_id"]
            if last_time is not None and (not 0<ts-last_time<=200000 or int(fid)!=int(last_fid)+1):
                segment+=1
            last_time,last_fid=ts,fid
            frames.append(dict(key=f"spd_{side}_{seq}_{fid}",side=side,sequence_id=seq,frame_id=fid,group="model_val",
                site=r["intersection_loc"],image=str(dataset/"V2X-Seq-SPD"/r["source_file"]),
                rgb_sha256=r["image_sha256"],timestamp_us=ts,timestamp_s=ts/1e6,
                episode_id=f"yizhuang08-{seq}",segment_id=segment))
    if len(frames)!=2885 or len({r["key"] for r in frames})!=len(frames):
        raise ValueError("原划分的 2,885 张唯一图不齐")
    return frames


def run(dataset):
    out=dataset/ROOT/"02_运行产物"/("n22_spd_validation_rgb_"+uuid4().hex)
    frames=validation_frames(dataset)
    out.mkdir(parents=True,exist_ok=False)
    status={"status":"running","detector_weight_sha256":WEIGHT_SHA,"n15_split_sha256":SPLIT_SHA,"frames":len(frames),
            "source_sha256":sha256(Path(__file__).resolve()),"pixel_inference_sha256":sha256(Path(infer.__code__.co_filename))}
    path=out/"真实验证RGB回执.json"
    write_json(path,status)
    print(out,flush=True)
    try:
        os.environ.update(YOLO_OFFLINE="true",YOLO_AUTOINSTALL="false",YOLO_CONFIG_DIR=str(out/"框架配置"))
        write_json(out/"验证原图输入冻结.json",frames)
        status["inference"]=infer(dataset,out,frames)
        (out/OUTPUT_NAME).rename(out/FINAL)
        status.update(status="completed",ledger=FINAL,manifest_sha256=sha256(out/"验证原图输入冻结.json"))
    except BaseException:
        status.update(status="failed",traceback=traceback.format_exc())
        raise
    finally:
        write_json(path,status)


if __name__=="__main__":
    run(Path(os.environ.get("OCCLUACTISAFE_DATASET_ROOT","H:/OccluActiSafeDataset")).resolve(strict=True))
