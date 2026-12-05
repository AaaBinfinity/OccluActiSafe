"""N17 可见弱势交通参与者补充输出，因果映射与离线可见检测评分。"""
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter, perf_counter_ns

import numpy as np
from occluactisafe.evaluation.detection_metrics import _match, box_iou

VEHICLE = "vehicle"
VRU = "vulnerable_road_user"
PRIMARY = (VEHICLE, "pedestrian", "cyclist")
BROAD = (VEHICLE, VRU)
EXTRAS = ("barrowlist", "traffic_cone")
RAW_CLASSES = PRIMARY + EXTRAS
OPERATING = .25
NMS = .70
MATCH = .50
PROTOCOL = "same-frame-v1"


def broad_class(cls):
    if cls == VEHICLE:
        return VEHICLE
    if cls in ("pedestrian","cyclist"):
        return VRU
    if cls in EXTRAS:
        return None
    raise ValueError(f"未知原细类 {cls}")


@dataclass(frozen=True)
class Box:
    xyxy: tuple
    score: float
    class_id: str
    original_class: str
    source_id: str
    raw_index: int


@dataclass(frozen=True)
class Mapping:
    raw: tuple
    kept: tuple
    suppressed: tuple  # (被抑制的原序号, 保留下来的原序号)
    extras: tuple


def _box(item, index, source, *, truth):
    cls=item["class_id"]
    coarse=broad_class(cls)
    xy=tuple(float(v) for v in item["xyxy"])
    score=1.0 if truth else float(item["score"])
    if (len(xy)!=4 or not all(math.isfinite(v) for v in xy) or xy[2]<xy[0] or xy[3]<xy[1]
            or not math.isfinite(score) or not 0<=score<=1):
        raise ValueError("非法原图边界或预测置信度")
    # 允许合法退化框，IoU=0，运行操作点的退化预测计FP。
    return Box(xy,score,coarse or cls,cls,source,index)


def map_predictions(detections,source_id):
    """仅从检测器原始输出生成补充类别。原序号在相同分数时决定次序。"""
    if not isinstance(source_id,str) or not source_id.strip():
        raise ValueError("需传入来源身份")
    raw=tuple(_box(d,i,source_id,truth=False) for i,d in enumerate(detections))
    working=[d for d in raw if d.score>=OPERATING]
    selected=[]
    removed=[]
    for cls in BROAD:
        kept=[]
        for d in sorted((d for d in working if d.class_id==cls),key=lambda v:-v.score):
            owner=next((v for v in kept if box_iou(d.xyxy,v.xyxy)>NMS),None)
            if owner is None:
                kept.append(d)
            else:
                removed.append((d.raw_index,owner.raw_index))
        selected.extend(kept)
    return Mapping(raw,tuple(selected),tuple(removed),tuple(d for d in working if d.original_class in EXTRAS))


def _payload(mapped):
    """返回已可供消费者使用的输出，文件序列化在计时结束后进行。"""
    def one(box):
        return dict(raw_index=box.raw_index, original_class=box.original_class, class_id=box.class_id,
                    score=box.score, xyxy=list(box.xyxy))
    return dict(protocol=PROTOCOL, raw_count=len(mapped.raw),
                detections=[one(item) for item in mapped.kept],
                suppressed=[list(pair) for pair in mapped.suppressed],
                extras=[one(item) for item in mapped.extras])


def observe_detections(detections):
    """当前帧的原图框、分数和原细类依输入次序生成结果，不接收图像、标注或场景身份。"""
    items = [dict(xyxy=d.xyxy, score=d.score, class_id=d.class_id) for d in detections]
    return _payload(map_predictions(items, "current_frame"))


def timed_detector_call(predict, synchronize, *, clock=perf_counter):
    """单次已绑定当前RGB的 GPU 调用，共同起点分别计至原细类和补充输出。"""
    start = clock()
    packet = predict()
    synchronize()
    fine_ready = clock()
    observation = observe_detections(packet[1])
    synchronize()
    broad_ready = clock()
    return packet, observation, start, fine_ready, broad_ready


def count_frame(ground_truth,mapped):
    """原细类及大类均在全帧一对一配对，再按GT细类分解结果。"""
    gt=[_box(item,i,"GT",truth=True) for i,item in enumerate(ground_truth)]
    targets=[g for g in gt if g.original_class in PRIMARY]
    predictions=mapped.kept
    matches,missing,extra=_match(targets,predictions,MATCH)
    hit={i:j for i,j in matches}
    work=[d for d in mapped.raw if d.score>=OPERATING]
    # 原细类Hungarian用相同配对契约，完整保留候选，包括两个额外类别。
    def fine(d):
        return Box(d.xyxy,d.score,d.original_class,d.original_class,d.source_id,d.raw_index)
    original,_,original_fp=_match([fine(d) for d in gt],[fine(d) for d in work],MATCH)
    old={gt[i].raw_index for i,j in original}
    c=Counter()
    for j in original_fp:
        c[work[j].original_class,"original_fine_fp"]+=1
    for d in work:
        c[d.original_class,"original_fine_pred"]+=1
    events=[]
    for i,g in enumerate(targets):
        c[g.class_id,"gt"]+=1
        c[g.original_class,"source_gt"]+=1
        old_hit=g.raw_index in old
        c[g.original_class,"original_fine_tp" if old_hit else "original_fine_fn"]+=1
        if i in hit:
            d=predictions[hit[i]]
            same=d.original_class==g.original_class
            result="matched_same_fine" if same else "matched_other_fine"
            c[g.class_id,"tp"]+=1
            c[g.original_class,"broad_tp"]+=1
            c[g.original_class,"fine_tp_still_broad_tp" if old_hit else "fine_fn_now_broad_tp"]+=1
        else:
            d=None
            c[g.class_id,"fn"]+=1
            c[g.original_class,"broad_fn"]+=1
            c[g.original_class,"fine_tp_now_broad_fn" if old_hit else "fine_fn_still_broad_fn"]+=1
            work_geo=[p for p in work if box_iou(g.xyxy,p.xyxy)>=MATCH]
            if any(p.class_id==g.class_id for p in work_geo):
                result="unmatched_correct_broad_geometry_at_operating"
            elif work_geo:
                result="only_other_broad_geometry_at_operating"
            else:
                result="no_any_geometry_at_operating"
                c[g.original_class,"low_only_geometry" if any(box_iou(g.xyxy,p.xyxy)>=MATCH for p in mapped.raw)
                  else "no_any_retained_geometry"]+=1
        c[g.original_class,result]+=1
        events.append(dict(gt_index=g.raw_index,gt_class=g.original_class,original_fine_matched=old_hit,
                           status=result,raw_index=d.raw_index if d else None,
                           predicted_fine=d.original_class if d else None))
    for j in extra:
        c[predictions[j].class_id,"fp"]+=1
    for d in predictions:
        c[d.class_id,"pred"]+=1
    return c,events


def ratio(n,d):
    return n/d if d else None


def report_counts(c):
    coarses={}
    for k in BROAD:
        tp,fp,fn=c[k,"tp"],c[k,"fp"],c[k,"fn"]
        if tp+fp!=c[k,"pred"] or tp+fn!=c[k,"gt"]:
            raise ValueError("大类计数不守恒")
        coarses[k]=dict(tp=tp,fp=fp,fn=fn,gt=tp+fn,pred=tp+fp,precision=ratio(tp,tp+fp),
                        recall=ratio(tp,tp+fn),f1=ratio(2*tp,2*tp+fp+fn))
    fine={}
    keys=("source_gt","original_fine_tp","original_fine_fn","original_fine_fp","original_fine_pred","broad_tp","broad_fn","matched_same_fine",
          "matched_other_fine","unmatched_correct_broad_geometry_at_operating","only_other_broad_geometry_at_operating",
          "no_any_geometry_at_operating","low_only_geometry","no_any_retained_geometry",
          "fine_tp_still_broad_tp","fine_fn_now_broad_tp","fine_tp_now_broad_fn","fine_fn_still_broad_fn")
    for k in PRIMARY:
        row={field:c[k,field] for field in keys}
        if (row["source_gt"]!=row["broad_tp"]+row["broad_fn"] or
                row["source_gt"]!=row["original_fine_tp"]+row["original_fine_fn"] or
                row["original_fine_pred"]!=row["original_fine_tp"]+row["original_fine_fp"] or
                row["no_any_geometry_at_operating"]!=row["low_only_geometry"]+row["no_any_retained_geometry"]):
            raise ValueError("细类诊断计数不守恒")
        row["detected_as_broad_recall"]=ratio(row["broad_tp"],row["source_gt"])
        row["original_fine_precision"]=ratio(row["original_fine_tp"],row["original_fine_pred"])
        row["original_fine_recall"]=ratio(row["original_fine_tp"],row["source_gt"])
        fine[k]=row
    f=[c["f1"] for c in coarses.values()]
    return dict(broad=coarses,by_gt_fine=fine,macro_f1=sum(f)/2 if all(v is not None for v in f) else None)


class StageAccumulator:
    """开发回放和在线完整计时分列。每次 add 调用仅评分一张图，不把磁盘读盘计为检测。"""
    def __init__(self):
        self.by_domain=defaultdict(Counter)
        self.by_side=defaultdict(Counter)
        self.frames=Counter()
        self.groups=Counter()
        self.seen=set()
        self.negative=0
        self.negative_broad=0
        self.negative_extras=0
        self.negative_original=Counter()
        self.live=defaultdict(list)
        self.joined=defaultdict(list)
        self.map_times=defaultdict(list)

    def add(self,row,record,source):
        key=row["key"]
        domain=row["domain"]
        if (key in self.seen or key!=record["key"] or domain not in ("SPD","CARLA") or domain!=record["domain"]
                or record["status"] not in ("ok","empty") or record["error"]):
            raise ValueError("重复、未知域、错帧或错误预测")
        base=record["detector_ms"]
        if not isinstance(base,(int,float)) or not math.isfinite(base) or base<0:
            raise ValueError("原实测耗时异常")
        if (record["status"]=="empty")!= (len(record["detections"])==0):
            raise ValueError("预测状态与候选数不符")
        begin=perf_counter_ns()
        mapped=map_predictions(record["detections"],source+"/"+key)
        ms=(perf_counter_ns()-begin)*1e-6
        if "vru_observation" in record:
            expected = dict(source_id=source+"/"+key, **_payload(mapped))
            end = record["vru_end_to_end_ms"]
            delta = record["vru_mapping_ms"]
            if (record["vru_observation"] != expected
                    or not math.isfinite(end) or not math.isfinite(delta) or not 0 <= base <= end
                    or delta < 0 or not math.isclose(delta, end - base, abs_tol=1e-7)
                    or end > record["detection_tracking_ms"]):
                raise ValueError("同一帧实测时间或实际大类输出无法从原候选和权重复核")
            # 正式复核只保留当时在线产生的时钟。当前离线复算耗时不能改变不可变评分。
            ms = float(delta)
        for item in mapped.raw:
            a,b,c,d=item.xyxy
            if not (0<=a<=c<=row["width"] and 0<=b<=d<=row["height"]):
                raise ValueError("候选框超出原图")
        counts,events=count_frame(row["gt"],mapped)
        self.seen.add(key);self.frames[domain]+=1;self.by_domain[domain].update(counts)
        self.map_times[domain].append(ms)
        self.joined[domain].append(float(record.get("vru_end_to_end_ms", float(base)+ms)))
        if "vru_observation" in record:
            self.live[domain].append(float(record["vru_end_to_end_ms"]))
        if domain=="CARLA" and not row["gt"]:
            self.negative+=1;self.negative_broad+=len(mapped.kept);self.negative_extras+=len(mapped.extras)
            self.negative_original.update(d.original_class for d in mapped.raw if d.score>=OPERATING)
        side=row["camera_side"]
        epi=row["namespace"]["episode_id"]
        site=epi.partition("-")[0] if domain=="SPD" else "CARLA"
        for kind,value in (("side",side),("site",site),("site_side",site+"/"+side)):
            group=(domain,kind,value)
            self.by_side[group].update(counts);self.groups[group]+=1
        return mapped,events,ms

    def finish(self,expected):
        if set(expected)!={"SPD","CARLA"} or self.frames!=Counter(expected) or expected["CARLA"]!=300 or self.negative!=60:
            raise ValueError("双域或CARLA空帧分母不符")
        def p95(vals): return float(np.percentile(vals,95)) if vals else None
        timing={d:{"frames":self.frames[d],"mapping_p95_ms":p95(self.map_times[d]),
                   "joined_component_p95_ms":p95(self.joined[d]),
                   "same_run_frames":len(self.live[d]),"same_run_e2e_p95_ms":p95(self.live[d])
                   if len(self.live[d])==self.frames[d] else None} for d in ("SPD","CARLA")}
        return dict(frames=dict(self.frames),negative_frames=self.negative,negative_fp_all=self.negative_broad+self.negative_extras,
                    negative_fp_broad=self.negative_broad,negative_fp_extras=self.negative_extras,timing=timing,
                    negative_original_by_fine={k:self.negative_original[k] for k in RAW_CLASSES},
                    scores={d:report_counts(c) for d,c in self.by_domain.items()},
                    strata={"/".join(g):dict(frames=self.groups[g],**report_counts(c)) for g,c in self.by_side.items()})


def gates(arm,official):
    if arm["frames"]!=official["frames"] or arm["negative_frames"]!=official["negative_frames"] or arm["negative_frames"]!=60:
        raise ValueError("官方/候选评测分母不一致")
    if "protocol" in arm or "protocol" in official:
        shared=("protocol","model","config_sha256","data_index_sha256","algorithm_sha256")
        if (any(arm[k]!=official[k] for k in shared) or official["stage"]!="pretrained"
                or official["seed"] is not None or arm["stage"]!="finetuned" or arm["seed"] not in (17,29,43)):
            raise ValueError("需要同模型、同数据配置与同映射的正式官方和候选评分")
    a,o=arm["scores"]["SPD"],official["scores"]["SPD"]
    def at_least(v): return v is not None and v>=.5
    rules={f"{c}_{metric}":at_least(a["broad"][c][metric]) for c in BROAD for metric in ("precision","recall")}
    rules.update({c+"_as_vru_recall":at_least(a["by_gt_fine"][c]["detected_as_broad_recall"]) for c in ("pedestrian","cyclist")})
    rules["macro_f1_over_official"]=(a["macro_f1"] is not None and o["macro_f1"] is not None and a["macro_f1"]>o["macro_f1"])
    rules["carla_empty_fp_at_most_6"]=arm["negative_fp_all"]<=6
    for d in ("SPD","CARLA"):
        p=arm["timing"][d]["same_run_e2e_p95_ms"]
        rules[d+"_same_run_e2e_p95_ms_at_most_100"]=None if p is None else p<=100
    return dict(checks=rules,score_and_empty_pass=all(v for k,v in rules.items() if "same_run" not in k),
                qualified=all(v is True for v in rules.values()))


def score_sealed_vru(rows, raw_path, metrics):
    """核验原生完整同次计时、逐帧输出与原始细类证据，并独立计算本补充门槛需要的计数。"""
    if metrics.get("status")!="completed" or metrics.get("errors") or metrics.get("vru_protocol")!=PROTOCOL:
        raise ValueError("需要完整运行并带有同帧大类输出的实测原指标")
    weight=metrics["weight_sha256"]
    if not isinstance(weight,str) or len(weight)!=64 or any(c not in "0123456789abcdef" for c in weight):
        raise ValueError("权重SHA-256无效")
    index={row["key"]: row for row in rows}
    if len(index)!=len(rows) or len(index)!=metrics["actual_frames"] or len(index)!=metrics["expected_frames"]:
        raise ValueError("输入帧身份或实测分母不符")
    acc=StageAccumulator()
    digest=hashlib.sha256()
    with Path(raw_path).open("rb") as stream:
        for line in stream:
            digest.update(line)
            record=json.loads(line)
            key=record["key"]
            if key not in index or "vru_observation" not in record:
                raise ValueError("未知帧身份或缺少真实大类输出")
            acc.add(index[key],record,weight)
    if acc.seen!=set(index):
        raise ValueError("逐帧原始记录不完整")
    expected={d: metrics["domains"][d]["frames"] for d in ("SPD","CARLA")}
    score=acc.finish(expected)
    for domain,n in expected.items():
        clock=metrics["domains"][domain]["latency"]["vru_end_to_end_ms"]
        measured=score["timing"][domain]
        if (clock["count"]!=n or clock["unit"]!="ms" or measured["same_run_frames"]!=n
                or not math.isclose(measured["same_run_e2e_p95_ms"],clock["p95"],abs_tol=1e-9)):
            raise ValueError("实测大类p95或分母与原封存记录不符")
    return dict(**score, model=metrics["family"], stage=metrics["stage"], seed=metrics["seed"],
                config_sha256=metrics["config_sha256"],data_index_sha256=metrics["data_index_sha256"],
                weight_sha256=weight, predictions_sha256=digest.hexdigest(),
                algorithm_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                protocol=PROTOCOL)
