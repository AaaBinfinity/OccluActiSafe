"""从原始输出复算 N18 快门敏感性与理想框诊断，写单独回执。"""
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image

from occluactisafe.evaluation.projection_metrics import dump, file_sha, records


def audit(run):
    run=Path(run)
    catalog=json.loads((run/"复算产物核验清单.json").read_bytes())
    for row in catalog["files"]:
        path=run/row["file"]
        if path.stat().st_size!=row["bytes"] or file_sha(path)!=row["sha256"]:
            raise ValueError("immutable_file_changed")
        if path.suffix==".png":
            with Image.open(path) as im:
                im.verify()
        if path.suffix==".svg" and not ET.parse(path).getroot().tag.endswith("svg"):
            raise ValueError("invalid_svg")
    table=json.loads((run/"快门与名义时刻同分母定位.json").read_bytes())
    counts=Counter()
    valid=defaultdict(list)
    for frame in records(run/"逐目标同分母参考复算.jsonl"):
        bracketed=frame["shutter_camera_to_world"] is not None
        if frame["support_status"]=="offline_bracketed":
            ta,tb=[r[0] for r in frame["source_time_us_frame"]]
            if not ta<frame["capture_us"]<tb or tb-ta>200_000:
                raise ValueError("invalid_bracket")
        for r in frame["targets"]:
            if bracketed != (r["shutter_xy_m"] is not None):
                raise ValueError("shutter_support_mismatch")
            if (r["shutter_error_m"] is not None) != (r["nominal_error_m"] is not None and bracketed):
                raise ValueError("different_scoring_population")
            for arm,source in (("nominal_all","nominal"),("nominal_common","nominal"),("shutter_common","shutter")):
                if arm!="nominal_all" and not bracketed:
                    continue
                key=(arm,r["distance_band"])
                counts[key]+=1
                error=r[source+"_error_m"]
                if error is not None:
                    actual=math.dist(r["projected_xy_m"],r[source+"_xy_m"])
                    if not math.isclose(actual,error,abs_tol=1e-8):
                        raise ValueError("xy_distance_mismatch")
                    valid[key].append(actual)
    for (arm,band),n in counts.items():
        expected=table[arm]["by_distance"][band]
        if (n,len(valid[arm,band])) != (expected["reference_count"],expected["valid_count"]):
            raise ValueError("coverage_mismatch")
        if valid[arm,band] and not np.allclose(np.percentile(valid[arm,band],[50,95]),
                                               [expected["p50_m"],expected["p95_m"]],atol=1e-8):
            raise ValueError("reference_error_quantile_mismatch")
    fit=json.loads((run/"拟合框与深度诊断摘要.json").read_bytes())
    groups=defaultdict(list)
    totals=defaultdict(Counter)
    for r in records(run/"选择序列逐框接点与误差分解.jsonl"):
        for side in (r["side"],"both"):
            totals[side,r["distance_band"]][r["reason"]]+=1
            if r["reason"]=="scored":
                for metric in ("ground_plane_m","known_optical_depth_m","perturbation_m"):
                    for arm,value in r[metric].items():
                        if value is not None:
                            groups[side,r["distance_band"],metric,arm].append(value)
    for r in fit["denominators"]:
        if dict(totals[r["side"],r["band"]])!=r["counts"]:
            raise ValueError("fit_reference_count_mismatch")
    for r in fit["error_summary"]:
        v=groups[r["side"],r["band"],r["metric"],r["arm"]]
        if len(v)!=r["valid"] or (v and not np.allclose(np.percentile(v,[50,95]),[r["p50"],r["p95"]])):
            raise ValueError("fit_error_quantile_mismatch")
    receipt=dict(verified=True,catalog_sha256=file_sha(run/"复算产物核验清单.json"),
                 source_sha256=file_sha(Path(__file__)),files_verified=len(catalog["files"]),
                 development_arm_distance_cells=len(counts),fit_metric_cells=len(fit["error_summary"]),
                 total_targets=sum(n for (arm,_),n in counts.items() if arm=="nominal_all"))
    dump(run/"快门评分独立复核.json",receipt)
    return receipt
