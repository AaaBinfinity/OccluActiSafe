"""N18 离线配对评分。物理目标身份和帧标签只在在线输出已确定后使用。"""
from collections import Counter, defaultdict
from itertools import combinations

from occluactisafe.communication.protocol import finite


def audit_associations(result, truth_by_observation):
    """按同一 N09 快照的来源键及原采集时刻查离线身份，逐对核验错并/漏并。"""
    by_truth = defaultdict(list)
    decisions = []
    counts = Counter(correct_merge=0, false_merge=0, missed_merge=0, unscored_merge=0)
    for agent in result.agents:
        sources = []
        for source in agent["sources"]:
            _, source_id, _, sensor_id, track_id = source["key"]
            key = (source_id, sensor_id, track_id, source["observation_time"])
            truth = truth_by_observation.get(key)
            item = (key, truth, agent["unified_id"])
            if truth is not None:
                by_truth[truth].append(item)
            sources.append(item)
        for (left, lt, _), (right, rt, _) in combinations(sources, 2):
            if left[0] == right[0]:
                continue
            if lt is None or rt is None:
                kind = "unscored_merge"
            else:
                kind = "correct_merge" if lt == rt else "false_merge"
            counts[kind] += 1
            decisions.append({"kind": kind, "left": left, "right": right,
                              "physical_ids": [lt, rt], "unified_ids": [agent["unified_id"]]})
    for truth, group in by_truth.items():
        for (left, _, first), (right, _, second) in combinations(group, 2):
            if left[0] != right[0] and first != second:
                counts["missed_merge"] += 1
                decisions.append({"kind": "missed_merge", "left": left, "right": right,
                                  "physical_ids": [truth, truth], "unified_ids": [first, second]})
    return {"state_time_s": result.state_time, "counts": dict(counts), "pairs": decisions,
            "feature_sha256": result.feature_sha256}


def evaluate_paired_discovery(rows, *, common_clock_verified):
    """覆盖分母来自离线定义的目标×同步帧，含两端都漏检的行。

    每行需要 sequence_id,target_id,frame_id,common_start_s，以及 vehicle / roadside 两侧的
    *_track_id 和 *_usable_s。轨迹 ID 仅填离线匹配且位置有效的来源轨迹；时间只填已被当前
    接收端合法采用的观测可用时间，真实收发时刻未知填 None。两侧同步源观测覆盖另列。
    """
    if type(common_clock_verified) is not bool:
        raise ValueError("必须明确共同时间参考核验状态")
    by_target = defaultdict(list)
    seen = set()
    for row in rows:
        key = (row["sequence_id"], row["target_id"], row["frame_id"])
        if any(v is None or v == "" for v in key) or key in seen:
            raise ValueError("需要唯一的序列/物理目标/帧")
        seen.add(key)
        start = row["common_start_s"]
        if start is not None:
            finite(start, "common_start_s")
        for side in ("vehicle", "roadside"):
            when = row[f"{side}_usable_s"]
            if when is not None:
                if row[f"{side}_track_id"] is None:
                    raise ValueError("无有效匹配轨迹不能填写发现时刻")
                finite(when, "usable_s", minimum=start if start is not None else 0)
        by_target[key[:2]].append(row)
    results = []
    counts = Counter(both_sources=0, vehicle_only=0, roadside_only=0, neither=0)
    vehicle_frames = union_frames = roadside_frames = comparable = 0
    leads = []
    for (seq, target), frames in sorted(by_target.items()):
        starts = {f["common_start_s"] for f in frames}
        if len(starts) != 1:
            raise ValueError("同一物理目标两分支须有相同观察起点")
        start = starts.pop()
        times = {}
        for side in ("vehicle", "roadside"):
            times[side] = [f[f"{side}_usable_s"] for f in frames if f[f"{side}_track_id"] is not None]
        vehicle, roadside = times["vehicle"], times["roadside"]
        if vehicle and roadside:
            group = "both_sources"
        elif vehicle:
            group = "vehicle_only"
        elif roadside:
            group = "roadside_only"
        else:
            group = "neither"
        counts[group] += 1
        union_count = sum(f["vehicle_track_id"] is not None or f["roadside_track_id"] is not None
                          for f in frames)
        vehicle_frames += len(vehicle)
        roadside_frames += len(roadside)
        union_frames += union_count

        def first_verified(values):
            if values and None not in values and common_clock_verified and start is not None:
                return min(values)
            return None

        first_vehicle = first_verified(vehicle)
        first_cooperative = first_verified(vehicle + roadside)
        lead = None
        if first_vehicle is not None and first_cooperative is not None:
            lead = first_vehicle - first_cooperative
            leads.append(lead)
            comparable += 1
        results.append({"sequence_id": seq, "target_id": target, "common_start_s": start,
                        "source_discovery_group": group, "eligible_frames": len(frames),
                        "vehicle_tracked_frames": len(vehicle), "roadside_tracked_frames": len(roadside),
                        "source_union_tracked_frames": union_count, "first_vehicle_usable_s": first_vehicle,
                        "first_cooperative_usable_s": first_cooperative, "lead_s": lead})
    total = len(results)
    frame_total = len(seen)
    def rate(n, d):
        return {"numerator": n, "denominator": d, "fraction": n / d if d else None}

    return {"common_clock_verified": common_clock_verified, "targets": results,
            "source_discovery_groups": dict(counts), "eligible_targets": total,
            "vehicle_source_discovery": rate(counts["vehicle_only"] + counts["both_sources"], total),
            "roadside_source_discovery": rate(counts["roadside_only"] + counts["both_sources"], total),
            "source_union_discovery": rate(total - counts["neither"], total),
            "vehicle_tracking_coverage": rate(vehicle_frames, frame_total),
            "roadside_tracking_coverage": rate(roadside_frames, frame_total),
            "source_union_tracking_coverage": rate(union_frames, frame_total),
            "comparable_targets": comparable, "mean_verified_lead_s": sum(leads) / comparable if comparable else None}
