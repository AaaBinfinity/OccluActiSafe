"""N17 研究单图检测。默认复核并返回已交付的种子17开发样例。指定新输出目录或个人图片可运行检测。"""

import argparse
from dataclasses import asdict
import hashlib
import io
import json
import os
from pathlib import Path
import sys
from uuid import uuid4
from n17_site_runtime import check_runtime

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from occluactisafe.experiments import detector_site_evaluation as site
from occluactisafe.experiments.detector_vru import OPERATING, NMS, VRU, timed_detector_call
from occluactisafe.experiments.resolution_trial import CLASSES, ForwardBudget
from occluactisafe.experiments.run_store import sha256, write_json
from occluactisafe.experiments.source_version import PROJECT_ROOT, historical_source
from occluactisafe.experiments.visual_fonts import chinese_font
from occluactisafe.perception.adapters.ultralytics import UltralyticsDetector
from occluactisafe.perception.nms_backend import locked_nms_backend
from occluactisafe.perception.types import TrackNamespace, ZeroAreaPrediction

DEFAULT_KEY = "spd_infrastructure-side_0004_001124"
# 已交付 seed17 单图。结果 JSON 同时签定原始输入、权重、三份阶段证据和两张 PNG。
DEFAULT_RESULT_SHA256 = "d2ceb2fa3a3350ebe1cb335d8c06ab07d05ea935f6f984edc1cef22183de3440"
DEFAULT_FORWARD_SHA256 = "d6163001b04ebf7ad852c09f57f5b73d3f13f708f44ff4d9803269721a12b03a"
SCOPE = {"ALL": "全部标注尺度", ">32": "真实框最长边大于32像素", ">96": "真实框最长边大于96像素"}
LABEL = {
    "vehicle": "车辆",
    "pedestrian": "行人",
    "cyclist": "骑行者",
    "barrowlist": "手推车类",
    "traffic_cone": "交通锥",
    VRU: "弱势交通参与者",
}
COLORS = {
    "vehicle": "#f6b943",
    "pedestrian": "#4fea99",
    "cyclist": "#58d6fc",
    VRU: "#42e0b4",
    "traffic_cone": "#f484a0",
    "barrowlist": "#cf9bff",
}
RUNTIME_MODULES = (
    "perception/adapters/ultralytics.py",
    "perception/nms_backend.py",
    "perception/types.py",
    "experiments/detector_vru.py",
    "experiments/detector_evaluation.py",
    "experiments/resolution_trial.py",
)
require = site.require


def verified_runtime(commit):
    require(
        isinstance(commit, str) and len(commit) == 40 and all(c in "0123456789abcdef" for c in commit),
        "真实确认运行的Git提交身份不符",
    )
    hashes = {}
    for relative in RUNTIME_MODULES:
        name = "src/occluactisafe/" + relative
        text = (PROJECT_ROOT / name).read_text(encoding="utf8")
        expected = historical_source(commit, name)
        require(
            text == expected.replace("\r\n", "\n").replace("\r", "\n"),
            "当前推理实现与确认源码不符 " + name,
        )
        hashes[name] = hashlib.sha256(text.encode("utf8")).hexdigest()
    return hashes


def qualify(q):
    fine = q["fine_widest_scope"]
    broad = q["vru_all_scales"]
    require(
        (fine is None or fine in SCOPE) and type(broad) is bool and (fine is not None or broad),
        "联合确认未产生研究资格",
    )
    return {
        "fine_widest_scope": fine,
        "vru_all_scales": broad,
        "fine_display": "已确认细分类，" + SCOPE[fine] if fine else "行人和骑行者的细分仅供诊断",
        "broad_display": "已确认车辆与弱势交通参与者，全尺度"
        if broad
        else "车辆与弱势交通参与者大类仅供诊断",
    }


def verify_admission(node):
    runtime, report = check_runtime(PROJECT_ROOT, node, admit=True)
    require(
        report["confirmed_eval_commit"] == runtime["source_commit"]
        and report["algorithm_sha256"] == runtime["algorithm_sha256"]
        and report["vru_algorithm_sha256"] == runtime["vru_algorithm_sha256"],
        "联合确认实测与冻结评分源不符",
    )
    return dict(report, verified_scoring_runtime=runtime)


def verified_model(node, seed):
    require(seed in site.ev.SEEDS, "训练种子未知")
    report = verify_admission(node)
    keys = {f"seed_{s}" for s in site.ev.SEEDS}
    require(
        set(report["weights"]) == set(report["weight_paths"]) == keys
        and len(set(report["weights"].values())) == 3,
        "三种子联合确认权重不完整",
    )
    state = qualify(report["qualification"])
    arm = f"seed_{seed}"
    path = Path(report["weight_paths"][arm]).resolve()
    require(path.is_file() and sha256(path) == report["weights"][arm], "权重实物SHA不符")
    digests = (
        "algorithm_sha256",
        "vru_algorithm_sha256",
        "selection_sha256",
        "confirmation_sha256",
        "v1_sha256",
        "dev_index_sha256",
    )
    require(
        all(
            isinstance(report[k], str)
            and len(report[k]) == 64
            and all(c in "0123456789abcdef" for c in report[k])
            for k in digests
        ),
        "联合开发、一次确认和V1来源哈希不完整",
    )
    require(
        type(report["original_v1_eligible"]) is bool
        and report["selected_group"] in ("baseline", "warm"),
        "原V1或选组身份不符",
    )
    split = site.read_confirmed(node / "02_运行产物" / site.STUDY / "partition/split.json", site.SPLIT)
    require(
        min(split["dev_keys"]) == DEFAULT_KEY and split["confirmation_sha256"] == site.CONFIRMATION,
        "开发首帧或冻结身份不符",
    )
    proof = {
        k: report[k]
        for k in (
            *digests,
            "selected_group",
            "original_v1_eligible",
            "confirmed_eval_commit",
            "gpu_uuid",
            "verified_scoring_runtime",
        )
    }
    proof.update(
        model=site.MODEL,
        seed=seed,
        weight_sha256=report["weights"][arm],
        qualified_outputs=state,
        dev_index_path=str(Path(report["dev_index_path"]).resolve()),
        runtime_utf8_lf_sha256=verified_runtime(report["confirmed_eval_commit"]),
    )
    return path, proof


def input_image(node, supplied, proof):
    requested = (PROJECT_ROOT / supplied.expanduser()).resolve() if supplied is not None else None
    if requested is not None and not requested.is_relative_to(node.resolve().parents[2]):
        require(requested.is_file(), "找不到用户图片")
        return requested, None, None
    index = Path(proof["dev_index_path"])
    require(sha256(index) == proof["dev_index_sha256"], "开发快照SHA不符")
    with index.open(encoding="utf8") as fp:
        for line in fp:
            r = json.loads(line)
            if r["domain"] != "SPD" or r["role"] != "model_val":
                continue
            paths = [
                Path(r[k]).resolve()
                for k in ("image", "source_image", "original_source_image")
                if r.get(k)
            ]
            if (requested is None and r["key"] == DEFAULT_KEY) or requested in paths:
                return requested or paths[0], r["key"], r["image_sha256"]
    raise ValueError("项目数据只接受已登记的SPD开发图")


def verified_default_example(node):
    """从交付哈希查回实际帧、选组、模型、资格和两幅图。此路径只有文件读取。"""
    study = node / "02_运行产物" / site.STUDY
    target = study / "单图示例/seed_17_登记开发样例"
    result_path = target / "单图检测结果.json"
    require(
        result_path.is_file() and not (target / "单图执行失败.json").exists(),
        "默认单图示例缺失或未完成",
    )
    result = site.read_confirmed(result_path, DEFAULT_RESULT_SHA256)
    require(
        result["seed"] == 17 and result["development_key"] == DEFAULT_KEY, "登记示例种子或开发帧不同"
    )

    joint = study / "joint_vru_evaluation"
    selection = site.read_confirmed(joint / "开发选组.json", result["selection_sha256"])
    confirm = site.read_confirmed(
        joint / "selected/confirm/阶段结果.json", result["confirmation_sha256"]
    )
    v1 = site.read_confirmed(joint / "selected/v1/阶段结果.json", result["v1_sha256"])
    require(
        selection["selected_group"]
        == confirm["selected_group"]
        == v1["selected_group"]
        == result["selected_group"]
        and confirm["selection_sha256"] == v1["selection_sha256"] == result["selection_sha256"]
        and selection["weights"] == confirm["weights"] == v1["weights"]
        and selection["weights"]["seed_17"] == result["weight_sha256"]
        and qualify(confirm["qualification"]) == result["qualified_outputs"]
        and v1["eligible"] is result["original_v1_eligible"],
        "登记示例与开发选组、联合确认或原 V1 证据不一致",
    )
    require(sha256(Path(result["weights"])) == result["weight_sha256"], "登记示例权重实物 SHA 不符")
    image, key, registered = input_image(node, None, result)
    require(
        key == DEFAULT_KEY
        and image == Path(result["input_file"]).resolve()
        and sha256(image) == registered == result["image_sha256"],
        "登记开发原图或来源 SHA 不符",
    )
    ledger = site.read_confirmed(target / "实际前向计数.json", DEFAULT_FORWARD_SHA256)
    require(
        ledger == result["actual_forward"]
        and ledger["observed_forward_starts"] == {"warmup": 0, "model_val": 1}
        and ledger["maximum_forward_starts"] == 1
        and ledger["warmup_frames_requested"] == 0
        and ledger["pending_phase"] is None,
        "登记示例前向账本与一次单图执行记录不一致",
    )
    images = result["images_sha256"]
    require(set(images) == {"原始细类检测图.png", "确认用途检测图.png"}, "登记示例须包含两张交付图")
    for name, expected_sha in images.items():
        require(sha256(target / name) == expected_sha, "登记示例图片 SHA 不符：" + name)
    return result_path


class SingleForward(ForwardBudget):
    def __init__(self, path):
        super().__init__(1280, path, scored_frames=1)
        self.warmup_complete = True

    def report(self):
        return dict(super().report(), maximum_forward_starts=1, warmup_frames_requested=0)

    def verify_complete(self):
        require(
            self.phase is None and self.counts == {"warmup": 0, "model_val": 1}, "实际单图前向次数不符"
        )
        self.save()


def source_rows(raw, obs):
    require(obs["raw_count"] == len(raw), "大类映射丢失原分母")
    kept = {p["raw_index"]: p for p in obs["detections"]}
    others = {p["raw_index"]: p for p in obs["extras"]}
    suppressed = dict(obs["suppressed"])
    all_indices = set(kept) | set(others) | set(suppressed)
    require(
        len(all_indices) == len(kept) + len(others) + len(suppressed)
        and all_indices == {i for i, d in enumerate(raw) if d.score >= OPERATING},
        "保留、额外类、抑制与操作点的原始序号分区不符",
    )
    rows = []
    for raw_index, item in enumerate(raw):
        left, top, right, bottom = item.xyxy
        width, height = right - left, bottom - top
        owner = suppressed.get(raw_index)
        group = None
        if raw_index in kept:
            disposition = "retained"
            group = kept[raw_index]["class_id"]
        elif raw_index in suppressed:
            disposition = "suppressed_overlap"
            if owner is not None:
                group = kept[owner]["class_id"]
        elif raw_index in others:
            disposition = "extra_fine_class"
        else:
            disposition = "below_score"
        rows.append(
            dict(
                **asdict(item),
                raw_index=raw_index,
                accepted=item.score >= OPERATING,
                broad_disposition=disposition,
                broad_class=group,
                suppressed_by_raw_index=owner,
                predicted_width_px=width,
                predicted_height_px=height,
                predicted_longest_side_px=max(width, height),
                localizable=not isinstance(item, ZeroAreaPrediction),
            )
        )
    return rows


def render(rgb, rows, obs, q, dest):
    h, w = rgb.shape[:2]
    font = ImageFont.truetype(str(chinese_font()), max(12, round(w / 114)))
    files = {}
    fine = [r for r in rows if r["accepted"]]
    title = "车辆和弱势交通参与者" if q["vru_all_scales"] else "已确认细分类"
    output_views = [
        ("原始细类检测图", fine, "模型原始细分类", q["fine_display"]),
        (
            "确认用途检测图",
            obs["detections"] if q["vru_all_scales"] else fine,
            title,
            q["broad_display"] if q["vru_all_scales"] else q["fine_display"],
        ),
    ]
    for fname, boxes, name, status in output_views:
        canvas = Image.new("RGB", (w, h + font.size * 4 + 12), "#142532")
        canvas.paste(Image.fromarray(rgb), (0, 0))
        draw = ImageDraw.Draw(canvas)
        for box in boxes:
            class_id = box["class_id"]
            left, top, right, bottom = box["xyxy"]
            color = COLORS[class_id]
            draw.rectangle((left, top, right, bottom), outline=color, width=2)
            if right == left or bottom == top:
                draw.line((left - 3, top - 3, left + 3, top + 3), fill=color, width=2)
                draw.line((left + 3, top - 3, left - 3, top + 3), fill=color, width=2)
            label = f"{box['raw_index']} {LABEL[class_id]} {box['score']:.2f}"
            draw.text(
                (left, max(0, top - font.size - 3)),
                label,
                font=font,
                fill="white",
                stroke_width=2,
                stroke_fill="black",
            )
        for j, txt in enumerate(
            (
                name + "　｜　" + status,
                "编号为同一次模型输出的原框序号，工作点 0.25",
                "已知四路口独立序列离线研究；本帧未判定碰撞或制动。",
            )
        ):
            draw.text((6, h + 2 + j * (font.size + 2)), txt, font=font, fill="white")
        image_path = dest / (fname + ".png")
        canvas.save(image_path)
        files[image_path.name] = sha256(image_path)
    return files


def run(seed=17, supplied=None, output=None):
    node = site.ev.ROOT.resolve()
    if seed == 17 and supplied is None and output is None:
        return verified_default_example(node)
    weight, proof = verified_model(node, seed)
    image, key, registered = input_image(node, supplied, proof)
    content = image.read_bytes()
    im_sha = hashlib.sha256(content).hexdigest()
    require(registered is None or im_sha == registered, "开发图片实物SHA不符")
    with Image.open(io.BytesIO(content)) as im:
        rgb = np.array(im.convert("RGB"))
    root = node / "02_运行产物" / site.STUDY / "单图示例"
    name = f"seed_{seed}_登记开发样例" if supplied is None else f"seed_{seed}_单图_{uuid4().hex}"
    target = (root / (output or name)).resolve()
    require(
        target.is_relative_to(root.resolve()) and target != root.resolve(), "须在单图示例下使用独立目录"
    )
    with site.ev.execution_lock(node / ".gpu_0.lock"):
        target.mkdir(parents=True, exist_ok=False)
        try:
            os.environ.update(
                YOLO_OFFLINE="true",
                YOLO_AUTOINSTALL="false",
                YOLO_CONFIG_DIR=str(node / "04_开发与复核/Ultralytics设置"),
            )
            import torch
            from ultralytics import YOLO, __version__

            require(torch.cuda.is_available(), "示例推理需要CUDA")
            torch.cuda.set_device(0)
            require(
                str(torch.cuda.get_device_properties(0).uuid) == proof["gpu_uuid"]
                and sha256(weight) == proof["weight_sha256"],
                "实测GPU或权重身份不同",
            )
            model = YOLO(str(weight))
            ids = dict(enumerate(CLASSES))
            detector = UltralyticsDetector(
                model,
                class_map=ids,
                device="0",
                imgsz=1280,
                confidence=0.01,
                predict_kwargs=dict(classes=list(ids), quantize=32, iou=0.7, max_det=300, nms=True),
            )
            guard = SingleForward(target / "实际前向计数.json")

            def predict():
                strict, raw = detector.detect_for_scoring(
                    rgb,
                    frame_id=key or "用户图片",
                    timestamp_s=0.0,
                    namespace=TrackNamespace("研究单图", "输入相机", "单帧"),
                )
                require(strict.status != "error", strict.error_message or "YOLO检测失败")
                return strict, raw, None

            try:
                with locked_nms_backend("torchvision") as calls:
                    guard.attach(model, CLASSES, __version__)
                    guard.begin("model_val")
                    torch.cuda.synchronize()
                    packet, obs, t0, t1, t2 = timed_detector_call(predict, torch.cuda.synchronize)
                    raw = packet[1]
                    guard.finish()
                    guard.verify_complete()
                    require(
                        calls["postprocess_calls"] == 1
                        and int(bool(raw)) <= calls["kernel_calls"] <= 1,
                        "实测单图NMS次数不符",
                    )
            finally:
                guard.close()
            obs = dict(obs, source_id=proof["weight_sha256"] + "/" + (key or im_sha))
            rows = source_rows(raw, obs)
            pictures = render(rgb, rows, obs, proof["qualified_outputs"], target)
            f = target / "单图检测结果.json"
            write_json(
                f,
                dict(
                    **proof,
                    input_file=str(image),
                    development_key=key,
                    image_sha256=im_sha,
                    pixels=[rgb.shape[1], rgb.shape[0]],
                    weights=str(weight),
                    retained_raw_count=len(rows),
                    operating_indices=[r["raw_index"] for r in rows if r["accepted"]],
                    raw_predictions=rows,
                    broad_observation=obs,
                    actual_forward=guard.report(),
                    actual_nms=calls,
                    fine_cold_ms=(t1 - t0) * 1000,
                    broad_cold_ms=(t2 - t0) * 1000,
                    operating_score=OPERATING,
                    broad_nms_iou_strictly_above=NMS,
                    qualification_sites=sorted(site.SITES),
                    inference=dict(
                        imgsz=1280, batch=1, arithmetic="CUDA FP32", raw_retention=0.01, warmup=0
                    ),
                    interpretation="原细类与补充大类共享一次当前RGB前向。各自资格和适用尺度见qualified_outputs。预测框的尺寸不用于过滤该帧目标。",
                    images_sha256=pictures,
                ),
            )
            return f
        except BaseException as exc:
            write_json(
                target / "单图执行失败.json", dict(**proof, error=repr(exc), input_sha256=im_sha)
            )
            raise


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, choices=site.ev.SEEDS, default=17)
    p.add_argument("--input", type=Path, help="独立图片或项目内已登记的SPD开发图片")
    p.add_argument("--output", type=Path, help="本研究单图示例下的新目录")
    p.add_argument(
        "--check-runtime",
        action="store_true",
        help="核对冻结源码和配置，并验证必要的Git行尾恢复；只读，不打开媒体或运行检测",
    )
    args = p.parse_args(argv)
    if args.check_runtime:
        proof, _ = check_runtime(PROJECT_ROOT, site.ev.ROOT)
        print(json.dumps(proof, ensure_ascii=False, indent=2), flush=True)
    else:
        print(run(args.seed, args.input, args.output), flush=True)


if __name__ == "__main__":
    main()
