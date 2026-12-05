"""N17 同路口研究评分。固定分数和全帧匹配后，再按原图最长边作离线分层。"""
from collections import Counter, defaultdict
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from occluactisafe.evaluation.detection_metrics import _match
from occluactisafe.perception.types import Detection, ZeroAreaPrediction
from .detector_evaluation import gt_from_row
from .detector_research_evaluation import PRIMARY, SEEDS, class_counts
from .resolution_trial import CLASSES, require


SCOPES = ('ALL', '>32', '>96')
BANDS = ('<=32', '(32,96]', '>96')
SPLITS = {'ALL': BANDS, '>32': BANDS[1:], '>96': BANDS[2:]}
SIDES = ('infrastructure-side', 'vehicle-side')


def _band(box):
    x1,y1,x2,y2 = box
    size = max(x2-x1,y2-y1)
    return BANDS[0] if size <= 32 else BANDS[1] if size <= 96 else BANDS[2]


def _accepted(record, width, height):
    accepted = []
    for item in record['detections']:
        box = item['xyxy']
        require(len(box)==4 and 0 <= box[0] <= box[2] <= width and 0 <= box[1] <= box[3] <= height
                and item['class_id'] in CLASSES, '预测框超出原图或类别未知')
        cls = ZeroAreaPrediction if box[0]==box[2] or box[1]==box[3] else Detection
        detection = cls(**item)
        if detection.score >= .25:
            accepted.append(detection)
    return accepted


def frame_counts(gt, predictions):
    """输入为全帧GT和已过.25的全部类预测，返回分层TP、FP、FN原值。"""
    matches, missing, extra = _match(gt,predictions,.5)
    counts = Counter()
    for gt_index,_ in matches:
        obj = gt[gt_index]
        counts[obj.class_id,_band(obj.xyxy),'tp'] += 1
    for gt_index in missing:
        obj = gt[gt_index]
        counts[obj.class_id,_band(obj.xyxy),'fn'] += 1
    for det_index in extra:
        obj = predictions[det_index]
        counts[obj.class_id,_band(obj.xyxy),'fp'] += 1
    return counts


def _counts(counts, bands, cls):
    tp,fp,fn = (sum(counts[cls,b,k] for b in bands) for k in ('tp','fp','fn'))
    return dict(gt=tp+fn,pred=tp+fp,tp=tp,fp=fp,fn=fn,precision=tp/(tp+fp) if tp+fp else None,
                recall=tp/(tp+fn) if tp+fn else None, f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None)


def _summary(counts, frames):
    by_size = {name:{c:_counts(counts,bands,c) for c in PRIMARY} for name,bands in SPLITS.items()}
    bands = {name:{c:_counts(counts,[name],c) for c in PRIMARY} for name in BANDS}
    return dict(frames=frames, scopes=by_size, bands=bands)


def score_arm(rows, predictions_path, metrics):
    """读取封存的逐帧原始预测，检验完整覆盖、.25工作点、60负帧与双域p95。"""
    require(metrics['status']=='completed' and not metrics['errors'] and metrics['split']=='model_val',
            '需要完整无错误的本阶段评分')
    by_key = {row['key']: row for row in rows}
    require(len(by_key)==len(rows)==metrics['actual_frames']==metrics['expected_frames'], '评分分母或唯一性不符')
    seen, counts, groups, denominators = set(), Counter(), defaultdict(Counter), Counter()
    times = {'SPD':[],'CARLA':[]}
    negative = negative_fp = 0
    source = hashlib.sha256()
    with Path(predictions_path).open('rb') as stream:
        for line in stream:
            source.update(line)
            pred = json.loads(line)
            key = pred['key']
            require(key in by_key and key not in seen, '逐帧预测缺少身份、未知或重复')
            seen.add(key)
            row = by_key[key]
            domain = row['domain']
            require(domain in times and pred['domain']==domain and pred['status'] in ('ok','empty')
                    and not pred['error'], '逐帧域、预测状态或错误回执不符')
            duration = pred['detector_ms']
            require(type(duration) in (int,float) and math.isfinite(duration) and duration>=0,'逐帧检测耗时无效')
            times[domain].append(duration)
            accepted = _accepted(pred,row['width'],row['height'])
            if domain=='CARLA':
                if not row['gt']:
                    negative += 1
                    negative_fp += len(accepted)
                continue
            site,_,episode = row['namespace']['episode_id'].partition('-')
            side = row['camera_side']
            require(site and episode and side in SIDES,'SPD 路口、片段或视角身份无效')
            frame = frame_counts(gt_from_row(row),accepted)
            counts.update(frame)
            for group in ((site,None),(None,side),(site,side)):
                groups[group].update(frame)
                denominators[group] += 1
    require(seen==set(by_key) and all(times.values()),'预测未覆盖冻结帧或缺少一域实测')
    domains = metrics['domains']
    carla = domains['CARLA']
    require(len(times['CARLA'])==carla['frames']==300 and negative==carla['negative_frames']==60
            and negative_fp==carla['false_positives_in_negative_frames'] and negative_fp/negative==metrics['carla_empty_frame_fp'],
            'CARLA共同负帧分母或固定分数误报与实际评分不符')
    p95 = {d:float(np.percentile(ms,95)) for d,ms in times.items()}
    require(all(len(times[d])==domains[d]['frames'] and math.isclose(p95[d],domains[d]['latency']['detector_ms']['p95'],
                rel_tol=1e-12,abs_tol=1e-12) for d in times),'逐帧资源分母或p95未能复现')
    summary = _summary(counts,len(times['SPD']))
    for cls,record in summary['scopes']['ALL'].items():
        require(class_counts(domains['SPD'],cls)=={k:record[k] for k in ('gt','tp','fp','fn')},
                '全尺度三类计数无法复现相同的固定工作点')
    sites = sorted({site for site,side in groups if site is not None and side is None})
    def subset(group):
        return _summary(groups[group],denominators[group])
    return dict(model=metrics['family'],seed=metrics['seed'],stage=metrics['stage'],weight_sha256=metrics['weight_sha256'],
                data_index_sha256=metrics['data_index_sha256'],config_sha256=metrics['config_sha256'],
                predictions_sha256=source.hexdigest(),sample_size={d:len(ms) for d,ms in times.items()},
                confidence=.25,iou=.5,scale_measure='原图框最长边，单位px',summary=summary,
                by_site={s:subset((s,None)) for s in sites},by_camera={d:subset((None,d)) for d in SIDES},
                by_site_camera={s:{d:subset((s,d)) for d in SIDES} for s in sites},
                detector_p95_ms=p95,carla_negative_frames=negative,carla_negative_fp=negative_fp)


def _fraction(row):
    denom = 2*row['tp']+row['fp']+row['fn']
    return Fraction(2*row['tp'],denom) if denom else None


def _comparison(candidate, official, scope):
    rows = candidate['summary']['scopes'][scope]
    baseline = official['summary']['scopes'][scope]
    require(all(rows[k]['gt']==baseline[k]['gt'] for k in PRIMARY), '候选与官方类别样本分母不同')
    reasons = [k+'精确率或召回率未达到0.50' for k,r in rows.items()
               if not r['gt'] or not r['pred'] or r['tp'] < max(r['fn'],r['fp'])]
    f1, ref = [[_fraction(table[k]) for k in PRIMARY] for table in (rows,baseline)]
    macro = None if None in f1 else sum(f1)/len(f1)
    base_macro = None if None in ref else sum(ref)/len(ref)
    if macro is None or base_macro is None or macro <= base_macro:
        reasons.append('三类宏F1未高于同架构官方基线')
    pedestrian = list(PRIMARY).index('pedestrian')
    if f1[pedestrian] is None or ref[pedestrian] is None or f1[pedestrian] < ref[pedestrian]:
        reasons.append('行人F1低于官方基线或无法估计')
    if 10*candidate['carla_negative_fp'] > candidate['carla_negative_frames']:
        reasons.append('每个CARLA负帧的误报超过0.10')
    if max(candidate['detector_p95_ms'].values()) > 100:
        reasons.append('检测p95超过100毫秒')
    return dict(eligible=not reasons,reasons=reasons,macro_f1=float(macro) if macro is not None else None,
                official_macro_f1=float(base_macro) if base_macro is not None else None,
                classes=rows,official=baseline)


def score_stage(phase, official, seed_scores):
    """同一阶段同一三seed家族与官方模型，三个预设范围均完整报告。"""
    require(phase in ('dev','confirm') and set(seed_scores)==set(SEEDS) and official['seed'] is None
            and official['stage']=='pretrained', '阶段、官方模型或三seed身份不符')
    for seed,candidate in seed_scores.items():
        require(candidate['stage']=='finetuned' and candidate['seed']==seed
                and all(candidate[k]==official[k] for k in ('model','data_index_sha256','config_sha256','sample_size','confidence','iou')),
                '候选与官方的架构、seed或阶段评测条件不符')
    weights = {f'seed_{s}':seed_scores[s]['weight_sha256'] for s in SEEDS}
    require(len(set(weights.values())|{official['weight_sha256']})==4,'三份种子和官方权重须各自独立')
    scopes = {}
    for scope in SCOPES:
        arms = {f'seed_{s}':_comparison(seed_scores[s],official,scope) for s in SEEDS}
        scopes[scope] = dict(eligible=all(r['eligible'] for r in arms.values()), decisions=arms)
    return dict(phase=phase,model=official['model'],weights=weights,official_sha256=official['weight_sha256'],
                data_index_sha256=official['data_index_sha256'],config_sha256=official['config_sha256'],
                sample_size=official['sample_size'],scopes=scopes)


def score_study(development, confirmation):
    """只有同一范围在两阶段的所有种子都通过，才有该范围研究资格。"""
    require(development['phase']=='dev' and confirmation['phase']=='confirm'
            and all(development[k]==confirmation[k] for k in ('model','weights','official_sha256'))
            and development['data_index_sha256']!=confirmation['data_index_sha256'], '两阶段、权重或数据身份不符')
    scopes = {k:dict(development=development['scopes'][k]['eligible'],confirmation=confirmation['scopes'][k]['eligible'],
                     eligible=development['scopes'][k]['eligible'] and confirmation['scopes'][k]['eligible']) for k in SCOPES}
    return dict(model=development['model'],weights=development['weights'],official_sha256=development['official_sha256'],
                scopes=scopes,widest_qualified_scope=next((k for k in SCOPES if scopes[k]['eligible']),None))
