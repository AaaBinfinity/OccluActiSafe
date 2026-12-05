"""从单目开发对照的逐目标原值复算分母和分位数，并验证图集。"""
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import re
import xml.etree.ElementTree as ET

from PIL import Image


BANDS = ("0_20", "20_40", "40_plus")
ARMS = ("baseline", "monocular")
TABLE = "冻结单目深度开发对照结果.json"
RAW = {"fit": "选择折逐目标原值.jsonl", "heldout": "整段留出逐目标原值.jsonl"}
GROUND_FIELDS = ("gt_track_id", "camera_token", "fine_class", "gt_xyxy", "ground_truth_xy_m",
                 "distance_band", "occlusion", "truncation")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _quantile(values, p):
    if not values:
        return None
    rank = (len(values) - 1) * p
    lower = int(rank)
    upper = min(lower + 1, len(values) - 1)
    return values[lower] + (rank - lower) * (values[upper] - values[lower])


def _check(actual, expected, field):
    if expected is None:
        ok = actual is None
    elif isinstance(expected, int):
        ok = type(actual) is int and actual == expected
    else:
        ok = (type(actual) in (int, float) and math.isfinite(actual)
              and math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-9))
    if not ok:
        raise ValueError(f"{field}：报告为 {actual!r}、原值复算为 {expected!r}")


def _validate_error(ref, key):
    error = ref["error_m"]
    if ref["valid_projection"] != (error is not None):
        raise ValueError(f"有效性与定位误差冲突：{key}")
    if error is None:
        return
    if ref["track_id"] is None or type(error) not in (int, float) or not math.isfinite(error) or error < 0:
        raise ValueError(f"无匹配或非法的定位误差：{key}")
    pred_xy, true_xy = ref["projected_xy_m"], ref["ground_truth_xy_m"]
    if len(pred_xy) != 2 or len(true_xy) != 2:
        raise ValueError(f"平面坐标必须为二维：{key}")
    _check(error, math.dist(pred_xy, true_xy), f"{key} 米制欧氏误差")


def _coverage_comparison(paired):
    groups = defaultdict(list)
    for arms in paired.values():
        band, baseline = arms["baseline"]
        _, monocular = arms["monocular"]
        if baseline is not None and monocular is not None:
            groups[band, "common_baseline"].append(baseline)
            groups[band, "common_monocular"].append(monocular)
        elif baseline is not None:
            groups[band, "baseline_only"].append(baseline)
        elif monocular is not None:
            groups[band, "monocular_only"].append(monocular)
    result = {}
    for band in BANDS:
        result[band] = {}
        for group in ("common_baseline", "common_monocular", "baseline_only", "monocular_only"):
            errors = sorted(groups[band, group])
            result[band][group] = dict(valid_count=len(errors), p95_m=_quantile(errors, .95))
    return result


def _audit_fold(path, reported):
    errors = defaultdict(list)
    counts, matches = Counter(), Counter()
    identities = {arm: {} for arm in ARMS}
    paired = defaultdict(dict)
    sequences = set()
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            arm, key = row["arm"], row["key"]
            frame = re.fullmatch(r"spd_(vehicle-side|infrastructure-side)_(\d+)_(\d+)", key)
            if arm not in identities or frame is None or key in identities[arm]:
                raise ValueError(f"非规范或重复的 arm / frame：{arm}/{key}")
            if row["side"] != frame[1]:
                raise ValueError(f"相机与原始帧标识冲突：{key}")
            sequences.add(frame[2])
            refs = []
            for ref in row["references"]:
                band = ref["distance_band"]
                distance = ref["sensor_distance_m"]
                expected_band = "0_20" if distance < 20 else "20_40" if distance < 40 else "40_plus"
                if not math.isfinite(distance) or distance < 0 or band != expected_band:
                    raise ValueError(f"定位参考距离或分层错误：{key}/{band}")
                counts[arm, band] += 1
                matches[arm, band] += ref["track_id"] is not None
                _validate_error(ref, key)
                if ref["error_m"] is not None:
                    errors[arm, band].append(ref["error_m"])
                instance = paired[key, ref["camera_token"]]
                if arm in instance:
                    raise ValueError(f"同一帧重复标注 token：{key}/{ref['camera_token']}")
                instance[arm] = (band, ref["error_m"])
                # 两种方法必须使用同一批物理参考和同一组像素匹配。
                refs.append(json.dumps({k: ref[k] for k in (*GROUND_FIELDS, "track_id")}, sort_keys=True))
            identities[arm][key] = (sorted(refs), sorted(row["extras"]), row["out_of_scope"])
    if not identities["baseline"] or identities["baseline"] != identities["monocular"]:
        raise ValueError("两种方法的帧集、像素匹配或逐目标参考分母不一致")

    result = {}
    for arm in ARMS:
        result[arm] = {}
        for band in BANDS:
            values = sorted(errors[arm, band])
            computed = dict(reference_count=counts[arm, band], matched_count=matches[arm, band],
                            valid_count=len(values), p50_m=_quantile(values, .50), p95_m=_quantile(values, .95))
            for name, value in computed.items():
                _check(reported[arm]["by_distance"][band][name], value, f"{path.name}/{arm}/{band}/{name}")
            result[arm][band] = computed
    return dict(frames_per_arm=len(identities["baseline"]), sequences=sorted(sequences),
                raw_sha256=digest(path), by_arm=result, paired_coverage_by_distance=_coverage_comparison(paired))


def _resolve(root, manifest, value):
    relative = Path(value)
    options = [relative] if relative.is_absolute() else [root / relative, manifest.parent / relative]
    hits = {p.resolve() for p in options if p.is_file()}
    if len(hits) != 1:
        raise ValueError(f"图表文件缺失或来源歧义：{value}")
    return hits.pop()


def _audit_figures(root):
    manifests = list(root.rglob("单目图表来源与哈希.json"))
    if len(manifests) != 1:
        raise ValueError("应有一份单目图表来源与哈希清单")
    manifest = manifests[0]
    graph = json.loads(manifest.read_text("utf-8"))
    if not graph["sources"] or not graph["assets"]:
        raise ValueError("图表或原值清单为空")
    for key, expected in graph["sources"].items():
        if digest(_resolve(root, manifest, key)) != expected:
            raise ValueError(f"图表来源 SHA 不符：{key}")
    pairs = defaultdict(set)
    for row in graph["assets"]:
        path = _resolve(root, manifest, row["path"])
        if not path.is_relative_to(root.resolve()) or digest(path) != row["sha256"]:
            raise ValueError(f"图表文件 SHA 或归档目录不符：{row['path']}")
        ext = path.suffix.lower()
        extensions = pairs[path.with_suffix("")]
        if ext in extensions:
            raise ValueError("重复登记同一图表")
        extensions.add(ext)
        if ext == ".png":
            with Image.open(path) as image:
                if image.format != "PNG":
                    raise ValueError("归档 PNG 类型不符")
                image.load()
        elif ext == ".svg":
            if ET.parse(path).getroot().tag.split("}")[-1] != "svg":
                raise ValueError("归档 SVG 根节点错误")
        else:
            raise ValueError(f"未知图表类型：{ext}")
    if any(exts != {".png", ".svg"} for exts in pairs.values()):
        raise ValueError("图表未同时保留 PNG 与 SVG")
    return dict(source_files=len(graph["sources"]), file_count=len(graph["assets"]),
                figure_pairs=len(pairs), manifest_sha256=digest(manifest))


def audit(directory):
    root = Path(directory)
    table = json.loads((root / TABLE).read_text("utf-8"))
    folds = {fold: _audit_fold(root / name, table[fold]) for fold, name in RAW.items()}
    if set(folds["fit"]["sequences"]) & set(folds["heldout"]["sequences"]):
        raise ValueError("选择折与整段留出共享物理序列")
    return dict(status="passed", report_sha256=digest(root / TABLE), folds=folds, figures=_audit_figures(root))
