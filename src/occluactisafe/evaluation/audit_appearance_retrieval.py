"""从冻结帧、选择库行号和先前独立参考复核外观检索的隔离、来源及定位误差。"""
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
import xml.etree.ElementTree as ET

from PIL import Image
from occluactisafe.evaluation.audit_monocular_calibration import _check, _quantile, digest


INPUT_SHA = 'f02fbfe19a72f4ad79278121f3719401f700b8c0450ef76e24fd82ce5ee6acd4'
LABEL_SHA = 'd4dc384b52e8edb81ff9d4c59f2f789db9a66f7dfd6ac82ed5f747d1ed83c79d'
PREVIOUS_SHA = 'f739b36730965982a31107d33b319db8b69476f042d57b28bf9931b16dc98282'
PREVIOUS = 'n18_spd_monocular_f7e0d726f4ec4240bf3e9f7878ffa133'
STEREO = 'n18_spd_stereo_3e670bf386404998ac4b7225527d2b0b'
SOURCE_SHA = 'd64ca89dc4dfe8f5080ad2b925ab46ae47184c6850cf5c66e4faa865e7ebbc7e'
GROUPS = ('fit_selection', 'heldout_fit')
KINDS = ('nominal','shutter')
BANDS = ('0_20','20_40','40_plus')


def _rows(path):
    with path.open(encoding='utf-8-sig') as stream:
        yield from map(json.loads,stream)


def _assets(root, manifest):
    base = root.resolve()
    files = json.loads(manifest.read_bytes())['files']
    seen = set()
    for item in files:
        relative = item.get('file',item.get('path',item.get('name')))
        p = (base/relative).resolve()
        if p in seen or not p.is_relative_to(base) or p.stat().st_size!=item['bytes'] or digest(p)!=item['sha256']:
            raise ValueError(f'封存文件越界、重复、尺寸或哈希不一致：{relative}')
        seen.add(p)
    return seen


def _inputs(frozen_input, previous):
    frame_file=frozen_input/'拟合双端分区与图像冻结.json'
    library=previous/'选择序列逐标签拟合行号.jsonl'
    previous_manifest=previous/'单目标定产物清单.json'
    if (digest(frame_file),digest(library),digest(previous_manifest))!=(INPUT_SHA,LABEL_SHA,PREVIOUS_SHA):
        raise ValueError('冻结帧、拟合行号或独立参考的输入版本不符')
    sealed=_assets(previous,previous_manifest)
    data=json.loads(frame_file.read_bytes())
    frames={r['key']:r for r in data['frames']}
    folds={g:{f['sequence_id'] for f in frames.values() if f['group']==g} for g in GROUPS}
    if (len(frames)!=368 or len(data['frames'])!=368 or len(folds[GROUPS[0]])!=19 or
            len(folds[GROUPS[1]])!=4 or folds[GROUPS[0]] & folds[GROUPS[1]]
            or Counter(f['group'] for f in frames.values())!={'fit_selection':304,'heldout_fit':64}):
        raise ValueError('选择与留出分区或368帧的共同分母不符')
    anchors={}
    selected_episodes={f['sequence_id']:f['site'] for f in frames.values() if f['group']=='fit_selection'}
    for row in _rows(library):
        if (selected_episodes.get(row['sequence'])!=row['site'] or row['side'] not in ('vehicle-side','infrastructure-side')
                or row['key']!=f"spd_{row['side']}_{row['sequence']}_{row['frame']}"):
            raise ValueError('拟合行号来自错误序列或站点')
        for lab in row['labels']:
            idx=lab.get('array_index')
            if idx is None:continue
            key=(row['side'],idx)
            if key in anchors:raise ValueError('重复参考库数组行')
            anchors[key]=(row['sequence'],row['site'],lab['coarse_class'],lab['track_id'])
    references={}
    for name, group in [('选择折逐目标原值.jsonl',GROUPS[0]),('整段留出逐目标原值.jsonl',GROUPS[1])]:
        f=previous/name
        if f.resolve() not in sealed:raise ValueError('独立参考明细未封存')
        for row in _rows(f):
            if row['arm']!='baseline':continue
            key=row['key']
            if key in references or frames[key]['group']!=group:raise ValueError('独立参考分区或键冲突')
            refs={r['camera_token']:r for r in row['references']}
            if len(refs)!=len(row['references']):raise ValueError('独立参考存在重复物理标签')
            references[key]=refs
    if references.keys()!=frames.keys():raise ValueError('独立参考的帧集合不同')
    return frames,anchors,references


def _xy(value):
    if value is None:return None
    if len(value)!=2 or not all(math.isfinite(float(x)) for x in value):raise ValueError('米制坐标无效')
    return tuple(value)


def _same_xy(reported, expected, atol=1e-7):
    a,b=_xy(reported),_xy(expected)
    if a is None or b is None:
        if a!=b:raise ValueError('坐标有效性与封存预测或参考不符')
    elif not all(math.isclose(x,y,abs_tol=atol,rel_tol=0) for x,y in zip(a,b,strict=True)):
        raise ValueError('坐标原值与封存预测或独立参考不一致')


def _neighbor_check(q, site, side, seq, anchors):
    physical=set()
    refs=q['neighbors']
    if len(refs)>5:raise ValueError('超过五个参考轨迹')
    last=-math.inf
    for n in refs:
        ref_seq,ref_site,category,track=anchors[side,n['array_index']]
        if (ref_seq==seq or (n['seq'],n['site'],n['side'],n['category'])!=(ref_seq,ref_site,side,category)
                or (ref_site,category)!=(site,q['category'])):raise ValueError('参考库身份、站点、大类、侧别或序列隔离不符')
        if (ref_seq,track) in physical:raise ValueError('五邻居存在重复的物理轨迹')
        physical.add((ref_seq,track))
        if not math.isfinite(n['distance']) or n['distance']<last or n['distance']<0:
            raise ValueError('邻居排名或距离非法')
        last=n['distance']
    appearance=q['appearance']
    if appearance is not None:
        if len(physical)<3 or not math.isfinite(appearance['optical_depth_m']) or appearance['optical_depth_m']<=0:
            raise ValueError('缺少独立支持参考或正光学深度')
        _xy(appearance['xy_m'])
        _xy(appearance['center_uv'])
    return len(refs)


def _predictions(path, frames, anchors, source_path):
    if digest(source_path)!=SOURCE_SHA:raise ValueError('用于复核全部查询轨迹的原始冻结量测哈希不同')
    originals={}
    for pair in _rows(source_path):
        for side,targets in pair['observations'].items():
            key=f"spd_{side}_{pair['seq']}_{pair['frames'][side]}"
            originals[key]={t['track_id']:t for t in targets}
    predicted={}
    neighbours=Counter()
    for row in _rows(path):
        key=row['key']; f=frames[key]
        seq,side,site,group=(row[n] for n in ('seq','side','site','group'))
        if key in predicted or (seq,side,site,group)!=(f['sequence_id'],f['side'],f['site'],f['group']):
            raise ValueError('预测帧身份重复或分组不符')
        tracks={}
        for q in row['tracks']:
            local=q['track_id']
            if local in tracks:raise ValueError('重复预测轨迹')
            original=originals[key][local]
            for name in ('valid','category','score','xyxy','xy_m'):
                if q[name]!=original[name]:raise ValueError(f'查询的已冻结检测或基线发生改变：{key}/{name}')
            neighbours[group,_neighbor_check(q,site,side,seq,anchors)]+=1
            baseline=_xy(q['xy_m']) if q['valid'] else None
            if not q['valid'] and q['xy_m'] is not None:raise ValueError('无效基线带有坐标')
            candidate=_xy(q['appearance']['xy_m']) if q['appearance'] is not None else baseline
            tracks[local]=(baseline,candidate)
        if tracks.keys()!=originals[key].keys():raise ValueError('遗漏已冻结查询轨迹')
        predicted[key]=tracks
    if predicted.keys()!=frames.keys():raise ValueError('真实图像查询帧不完整')
    return predicted,neighbours


def _cell(values):
    old=sorted(x for x,y in values if x is not None)
    new=sorted(y for x,y in values if y is not None)
    common=[(x,y) for x,y in values if x is not None and y is not None]
    return dict(baseline_valid=len(old),appearance_valid=len(new),baseline_p50_m=_quantile(old,.5),
        appearance_p50_m=_quantile(new,.5),baseline_p95_m=_quantile(old,.95),appearance_p95_m=_quantile(new,.95),
        common_valid=len(common),common_baseline_p95_m=_quantile(sorted(x for x,_ in common),.95),
        common_appearance_p95_m=_quantile(sorted(y for _,y in common),.95),new_valid=len(new)-len(common),
        lost_valid=len(old)-len(common))


def _score(path,frames,references,predicted):
    cells=defaultdict(list); counts=defaultdict(Counter); seen=set()
    for row in _rows(path):
        key,kind=row['key'],row['reference_kind']
        frame=frames[key]; group=frame['group']
        if ((key,kind) in seen or kind not in KINDS or (row['seq'],row['side'],row['group'])!=
                (frame['sequence_id'],frame['side'],group)):raise ValueError('参考时刻、帧或分区不符')
        seen.add((key,kind))
        frozen=references[key]
        if {t['token'] for t in row['targets']}!=set(frozen) or len(row['targets'])!=len(frozen):
            raise ValueError('当前帧逐目标分母与既有冻结参考不同')
        for t in row['targets']:
            original=frozen[t['token']]; local=t['track_id']; band=t['band']
            if (band,local)!=(original['distance_band'],original['track_id']):raise ValueError('匹配身份或原距离层错误')
            ref=_xy(t['gt_xy_m'])
            if row['reference_available']!=(ref is not None):raise ValueError('参考可测状态与坐标不一致')
            if kind=='nominal':_same_xy(ref,original['ground_truth_xy_m'],atol=1e-6)
            estimates=(None,None) if local is None else predicted[key][local]
            errors=[]
            for arm,estimate in zip(('baseline','appearance'),estimates):
                _same_xy(t[arm+'_xy_m'],estimate)
                error=math.dist(ref,estimate) if ref is not None and estimate is not None else None
                _check(t[arm+'_error_m'],error,arm+' 逐目标地图误差')
                errors.append(error)
            groups=group,kind,band
            cells[groups].append(tuple(errors))
            counts[groups].update(references=1,measurable_reference=int(ref is not None),matched=int(local is not None))
    if len(seen)!=2*len(frames):raise ValueError('名义或快门评分缺少整帧')
    return {g:{k:{b:dict(references=counts[g,k,b]['references'],measurable_reference=counts[g,k,b]['measurable_reference'],
        matched=counts[g,k,b]['matched'],**_cell(cells[g,k,b])) for b in BANDS} for k in KINDS} for g in GROUPS}


def audit(run: Path, frozen_input: Path):
    run,frozen_input=Path(run),Path(frozen_input)
    frames,anchors,references=_inputs(frozen_input,frozen_input.parent/PREVIOUS)
    manifest=run/'外观检索产物清单.json'
    assets=_assets(run,manifest)
    raw=run/'逐目标外观检索原值.jsonl'; estimates=run/'逐帧外观检索预测冻结.jsonl'; table=run/'外观检索定位结果.json'
    if not {f.resolve() for f in (raw,estimates,table)}<=assets:raise ValueError('关键原值未封存')
    predicted,neighbors=_predictions(estimates,frames,anchors,
        frozen_input.parent/STEREO/'各源量测与双目对应冻结.jsonl')
    computed=_score(raw,frames,references,predicted)
    actual=json.loads(table.read_bytes())
    task=json.loads((run/'外观查询任务身份.json').read_bytes())
    freeze=json.loads((run/'查看相机标签前外观估计冻结.json').read_bytes())
    if actual['online_sha256']!=freeze['sha256'] or digest(estimates)!=freeze['sha256']:
        raise ValueError('离线评分结果与查看标签前封存的预测不符')
    features=Path(task['feature_dir'])
    feature_manifest=features/'外观特征产物清单.json'
    if (task['weight_sha256']!='1af377ba4af101f93c2c602c99b78763a4954af424e96ba9129e483419403f3f'
            or digest(feature_manifest)!=task['feature_manifest_sha256']):
        raise ValueError('冻结权重或特征清单不符')
    feature_files=_assets(features,feature_manifest)
    forward=json.loads((features/'实际前向与参数核验.json').read_bytes())
    if (forward['grad_steps']!=0 or forward['detector_head_calls']!=0 or forward['model_sha_unchanged'] is not True):
        raise ValueError('冻结特征前向预算或权重核验不符')
    for group in GROUPS:
        for kind in KINDS:
            for band in BANDS:
                for k,v in computed[group][kind][band].items():
                    _check(actual['folds'][group][kind][band][k],v,f'{group}/{kind}/{band}/{k}')
    figures,=run.rglob('图表来源与哈希.json')
    graph=json.loads(figures.read_bytes())
    for name,expected in graph['sources'].items():
        p=Path(name) if Path(name).is_absolute() else run/name
        if digest(p)!=expected:raise ValueError(f'绘图数值来源哈希不符：{name}')
    pairs=defaultdict(set)
    for desc in graph['outputs']:
        p=(figures.parent/desc['file']).resolve()
        if p not in assets or digest(p)!=desc['sha256']:raise ValueError(f'图形未封存或哈希不符：{p}')
        if p.suffix=='.png':
            with Image.open(p) as im:im.verify()
        elif p.suffix=='.svg':ET.parse(p)
        else:raise ValueError('图集有意外格式')
        pairs[p.stem].add(p.suffix)
    if not pairs or any(v!={'.png','.svg'} for v in pairs.values()):raise ValueError('缺少完整的 PNG/SVG 图对')
    primary=computed['heldout_fit']['shutter']
    gates={b:(primary[b]['appearance_p95_m'] is not None and primary[b]['appearance_p95_m']<=limit
        and primary[b]['appearance_valid']>=primary[b]['baseline_valid']) for b,limit in [('0_20',.5),('20_40',1.)]}
    if actual['recommend_formal_validation'] is not all(gates.values()):
        raise ValueError('正式验证推荐结论与独立快门留出门槛不符')
    return dict(audit_status='verified',heldout_shutter_gates=gates,heldout_shutter_gates_passed=all(gates.values()),
        frames=len(frames),selection_frame_count=304,heldout_frame_count=64,selection_sequences=19,heldout_sequences=4,
        source_anchors=len(anchors),independent_target_count=sum(map(len,references.values())),
        independent_query_tracks=sum(map(len,predicted.values())),folds=computed,
        neighbor_count_histogram={f'{g}/{n}':count for (g,n),count in neighbors.items()},
        verified_assets=len(assets),verified_feature_files=len(feature_files),crop_count=forward['crop_count'],
        figure_pairs=len(pairs),manifest_sha256=digest(manifest),source_sha256=digest(Path(__file__)))
