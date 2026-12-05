"""N18 基础投影研究的统一入口。保留原始观测、各项门槛及失败现场。"""
import argparse
from importlib.metadata import version
import os
from pathlib import Path
import platform
import runpy
import subprocess
import sys
import traceback
from uuid import uuid4

import yaml

from occluactisafe.common.config import PROJECT_ROOT
from occluactisafe.experiments.run_store import manifest, now, read_json, sha256, write_json
from .carla_projection import METADATA_SHA, PREDICTION_SHA, WEIGHT_SHA


NODE = Path("artifacts/节点资料/N18_相机标定与视频融合")
N17 = Path("artifacts/节点资料/N17_检测器比较/01_最终结果/last_n17_site_20261205")
CARLA_SCORE = "n18_carla_localization_98b5f14ed27d467695d23dfea9297ab9"
SCORE_SHA = "4ad9d36c81477042f9cb863ccb7981925b3259c6e9109a37335b3c75f279e9ba"
SPLIT_SHA = "c54497f364789bfa5140deb0ca404d54b316ac64e92f551a5c7239cb40fa9d03"


def verify(path, expected):
    actual = sha256(path)
    if actual != expected:
        raise ValueError(f"输入 SHA-256 不符 {path}，实测 {actual}")
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": actual}


def source_identity():
    # 同一工作树可能同时有用户的训练选项。核查本次使用的代码与配置。
    paths = ["scripts/check_video_projection.py", "src/occluactisafe/common",
             "src/occluactisafe/communication", "src/occluactisafe/fusion",
             "src/occluactisafe/perception", "src/occluactisafe/evaluation/carla_map_samples.py",
             "src/occluactisafe/evaluation/carla_projection.py",
             "src/occluactisafe/evaluation/video_projection_study.py",
             "src/occluactisafe/evaluation/projection_figures.py",
             "src/occluactisafe/evaluation/projection_metrics.py",
             "src/occluactisafe/evaluation/detection_metrics.py",
             "src/occluactisafe/data/spd_projection.py", "src/occluactisafe/data/spd_perception.py",
             "src/occluactisafe/data/adapters/spd.py", "src/occluactisafe/experiments/detector_vru.py",
             "src/occluactisafe/experiments/run_store.py", "src/occluactisafe/experiments/visual_fonts.py",
             "tests/unit/test_n18_video_fusion.py", "configs/perception/n16.yaml", "uv.lock"]
    def git(*args):
        return subprocess.check_output(["git", "-C", str(PROJECT_ROOT), *args], encoding="utf-8")
    if git("status", "--porcelain", "--untracked-files=no", "--", *paths).strip():
        raise ValueError("本次使用的已跟踪源码有未提交修改")
    files = git("ls-files", "-z", "--", *paths).split("\0")
    if any(name.endswith((".py", ".yaml", ".lock")) and name not in files for name in paths):
        raise ValueError("运行需要的代码或配置尚未提交")
    return {"commit": git("rev-parse", "HEAD").strip(),
            "files": {name: sha256(PROJECT_ROOT / name) for name in files if name}}


def audit_inputs(dataset):
    site = dataset / N17
    dev = site / "joint_vru_evaluation/development"
    seed = dev / "baseline/seed_17"
    return {
        "partition": verify(site / "partition/split.json", SPLIT_SHA),
        "index": verify(dev / "验证数据元信息/逐帧数据索引.jsonl", METADATA_SHA),
        "predictions": verify(seed / "逐帧预测跟踪与计时.jsonl", PREDICTION_SHA),
        "weight": verify(site / "round01_yolov8x/seed_17/YOLOv8x/seed_17/训练/weights/best.pt", WEIGHT_SHA)
    }


def run_mechanisms(folder):
    from .carla_projection import write_geometry_evidence

    checks = write_geometry_evidence(folder)
    # 使用与单元回归同一套明确的测试输入，保存实际 N08/N09 时钟与关联快照。
    case = runpy.run_path(str(PROJECT_ROOT / "tests/unit/test_n18_video_fusion.py"))["discovery_case"]
    for when, lead in ((1.2, 0.8), (2.2, 0.0)):
        result = case(when)
        write_json(folder / f"路侧消息在{when}秒可用.json", result)
        targets = {r["target_id"]: r for r in result["evaluation"]["targets"]}
        checks[f"paired_{when}"] = (abs(targets["matched"]["lead_s"] - lead) < 1e-10
                                    and targets["unseen"]["lead_s"] is None
                                    and result["evaluation"]["eligible_targets"] == 3)
    return checks


def assess(mechanisms, spd, carla, limits):
    distances = spd["location"]["by_distance"]
    checks = {f"SPD_{band}": (distances[band[:-1]]["valid_count"] > 0
                              and distances[band[:-1]]["p95_m"] <= limit)
              for band, limit in limits.items()}
    for band, limit in limits.items():
        row = carla["bins"][band]
        checks[f"CARLA_{band}"] = row["valid_pairs"] > 0 and row["p95_m"] <= limit
    return {"mechanism_passed": all(mechanisms.values()), "distance_checks": checks,
            "video_control_eligible": all(mechanisms.values()) and all(checks.values())}


def run_study(dataset_root):
    from .carla_projection import run_carla_projection
    from .projection_figures import write_study_figures
    from .projection_metrics import run_spd_projection

    dataset = Path(dataset_root).expanduser().resolve(strict=True)
    development = dataset / N17 / "joint_vru_evaluation/development"
    if not development.is_dir():
        raise FileNotFoundError(development)
    run_id = "n18_projection_" + uuid4().hex
    output = dataset / NODE / "02_运行产物" / run_id
    output.mkdir(parents=True, exist_ok=False)
    status = output / "运行状态.json"
    report = {"run_id": run_id, "started_at": now(), "status": "running", "stages": {},
              "environment": {"python": sys.version, "executable": sys.executable,
                              "platform": platform.platform(), "numpy": version("numpy"),
                              "opencv": version("opencv-python"), "torch": version("torch")},
              "detector_training_attempts": 0}
    write_json(status, report)
    print(output, flush=True)

    def stage(name, action):
        detail = report["stages"][name] = {"started_at": now(), "status": "running"}
        write_json(status, report)
        try:
            value = action()
            detail["status"] = "completed"
            return value
        except Exception as error:
            detail.update(status="failed", error=str(error), traceback=traceback.format_exc())
            return None
        finally:
            detail["ended_at"] = now()
            write_json(status, report)
            print(name, detail["status"], flush=True)

    try:
        report["source"] = source_identity()
        report["inputs"] = audit_inputs(dataset)
        config = yaml.safe_load((PROJECT_ROOT / "configs/perception/n16.yaml").read_text(encoding="utf-8"))
        limits = config["proposed_validation_gates"]["projection_error_p95_m_by_distance"]
        report["n16_p95_limits_m"] = limits
        mechanisms = stage("mechanisms", lambda: run_mechanisms(output / "机制证据"))
        historical = stage("carla_archive", lambda: run_carla_projection(dataset, development, output / "carla"))
        score_path = output.parent / CARLA_SCORE / "真实补采双视角定位评测.json"
        def checked_score():
            report["carla_capture_score"] = verify(score_path, SCORE_SHA)
            result = read_json(score_path)
            if result["weight_sha256"] != WEIGHT_SHA:
                raise ValueError("补采评分模型权重身份不匹配")
            return result
        capture = stage("carla_independent_score", checked_score)
        spd = stage("spd", lambda: run_spd_projection(dataset / "V2X-Seq-SPD", development, output / "spd"))
        if spd is not None and historical is not None:
            stage("figures", lambda: write_study_figures(output, dataset, development))
        if all(item is not None for item in (mechanisms, spd, capture)):
            report["assessment"] = assess(mechanisms, spd, capture, limits)
        if any(s["status"] != "completed" for s in report["stages"].values()):
            report["status"] = "failed"
        else:
            report["status"] = "completed" if report["assessment"]["video_control_eligible"] else "gates_failed"
    except Exception as error:
        report.update(status="failed", error=str(error), traceback=traceback.format_exc())
    finally:
        report["ended_at"] = now()
        write_json(status, report)
        write_json(output / "产物清单.json", manifest(output))
    print(f"{report['status']}  {output}", flush=True)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=os.environ.get("OAS_DATASET_ROOT", "H:/OccluActiSafeDataset"))
    args = parser.parse_args(argv)
    result = run_study(args.dataset_root)
    return {"completed": 0, "gates_failed": 2, "failed": 1}[result["status"]]
