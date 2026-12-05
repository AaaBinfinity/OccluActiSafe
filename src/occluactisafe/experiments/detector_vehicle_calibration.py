"""N17 训练路口内的车辆操作点校准；每个模型仅从 512 张预登记图像得到一份预测。"""
import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import re
from time import perf_counter

from occluactisafe.evaluation.detection_metrics import _match
from occluactisafe.perception.adapters.ultralytics import UltralyticsDetector
from occluactisafe.perception.types import TrackNamespace
from .detector_evaluation import gt_from_row
from .detector_local import FAST_OPTIONS, local_options
from .detector_models import ASSETS, expanded_models
from .detector_portable import INDEX_SHA, bounded, row_paths
from .detector_research_evaluation import CONFIRMATION_SHA, PARTITION_SHA, SEEDS, STUDY, weight_identity
from .detector_server import execution_lock
from .resolution_trial import CLASSES, ForwardBudget, require
from .run_store import append_json, manifest, now, read_json, sha256, write_json
from .source_version import source_info
from .visual_fonts import configure_plot_fonts


PREFIX = 'OccluActiSafe/N17/vehicle-calibration/v1/'
SIDES = ('infrastructure-side', 'vehicle-side')
GRID = tuple(i/100 for i in range(15, 76, 5))
META = {key: re.compile(rb'"' + key.encode() + rb'"\s*:\s*"([A-Za-z0-9_:-]+)"')
        for key in ('key','role','domain','episode_id','camera_side')}
MODEL = next(m for m in expanded_models(['n']) if m['family'] == 'YOLO11n')


def select_keys(lines, split, held, count=256):
    """首遍只解析固定格式元数据字段，跳过所有 GT 字段。"""
    excluded = set(split['train_keys']) | set(split['dev_keys']) | set(held['confirm_keys'])
    fit = {episode for site, record in split['sites'].items() if site != split['confirmation_site']
           for episode in record['fit_episodes']}
    pools = {side: [] for side in SIDES}
    for line in lines:
        def field(name):
            match = META[name].search(line)
            if not match:
                raise ValueError('冻结索引缺少合法字段 '+name)
            return match.group(1).decode('ascii')
        if field('role') != 'train' or field('domain') != 'SPD':
            continue
        key = field('key')
        if key not in excluded and field('episode_id') in fit:
            pools[field('camera_side')].append(key)
    sequence = []
    for side, keys in pools.items():
        require(len(keys) >= count and len(set(keys)) == len(keys), '拟合片段中校准帧不足或重复 '+side)
        ranked = sorted(keys, key=lambda k:(hashlib.sha256((PREFIX+k).encode()).digest(),k))
        sequence.extend(ranked[:count])
    require(len(set(sequence)) == 2*count, '校准帧键交叉')
    return sequence


def read_inputs(package, study):
    parts = study/'partition'
    require(sha256(parts/'split.json') == PARTITION_SHA and sha256(parts/'confirmation.json') == CONFIRMATION_SHA,
            '专项划分或保留键文件 SHA 不符')
    index = package/'data/逐帧数据索引.jsonl'
    require(sha256(index) == INDEX_SHA, '原始训练索引 SHA 不符')
    with index.open('rb') as f:
        keys = select_keys(f, read_json(parts/'split.json'), read_json(parts/'confirmation.json'))
    wanted = {key.encode('ascii') for key in keys}
    selected = {}
    with index.open('rb') as f:
        for line in f:
            if META['key'].search(line).group(1) not in wanted:
                continue
            row = json.loads(line)
            rgb, _ = row_paths(row)
            row['image'] = str(bounded(package, rgb))
            require(row['domain']=='SPD' and row['role']=='train' and row['camera_side'] in SIDES,
                    '校准帧身份或角色不符')
            selected[row['key']] = row
    return [selected[k] for k in keys]


def totals_for_frame(grid, gt, predictions):
    vehicles = [g for g in gt if g.class_id == 'vehicle']
    result = {}
    for threshold in grid:
        detections = [d for d in predictions if d.class_id == 'vehicle' and d.score >= threshold]
        pairs, missed, false = _match(vehicles, detections, .5)
        result[threshold] = Counter(tp=len(pairs), fp=len(false), fn=len(missed))
    return result


def choose_threshold(totals):
    curves = []
    all_means = []
    for threshold in GRID:
        groups = []
        fractions = []
        for seed in SEEDS:
            for side in SIDES:
                c = totals[seed,side,threshold]
                tp, fp, fn = (c[k] for k in ('tp','fp','fn'))
                require(tp+fn>0, '六组均须包含真实车辆')
                f1 = Fraction(2*tp,2*tp+fp+fn)
                groups.append(dict(seed=seed, camera=side, tp=tp, fp=fp, fn=fn, f1=float(f1)))
                fractions.append(f1)
        mean = sum(fractions)/len(fractions)
        all_means.append(mean)
        curves.append(dict(threshold=threshold, groups=groups, mean_f1=float(mean)))
    return GRID[all_means.index(max(all_means))], curves


def predict_arm(seed, weights, expected, rows, directory, totals, backend):
    import torch
    from PIL import Image
    import numpy as np
    from ultralytics import YOLO, __version__
    from occluactisafe.perception.nms_backend import locked_nms_backend
    require(torch.cuda.is_available() and sha256(weights) == expected, 'CUDA 或冻结权重不可用')
    torch.cuda.set_device(0)
    model = YOLO(str(weights))
    detector = UltralyticsDetector(model=model, class_map=dict(enumerate(CLASSES)), device='0',
        confidence=.01, imgsz=1280, predict_kwargs={'quantize':32,'classes':list(range(len(CLASSES))),
        'iou':.7,'max_det':300,'nms':True})
    counter = ForwardBudget(1280, directory/f'seed_{seed}_前向计数.json', scored_frames=len(rows))
    log = directory/f'seed_{seed}_逐帧预测与计时.jsonl'
    def load(row):
        path = Path(row['image'])
        require(sha256(path)==row['image_sha256'], '校准 RGB 字节改变 '+row['key'])
        with Image.open(path) as im:
            require(im.size==(row['width'],row['height']), '校准 RGB 尺寸改变')
            return np.asarray(im.convert('RGB'))
    def detect(rgb,row,phase):
        counter.begin(phase)
        torch.cuda.synchronize()
        start = perf_counter()
        packet, predictions = detector.detect_for_scoring(rgb,frame_id=row['frame_id'],
            timestamp_s=row['timestamp_s'], namespace=TrackNamespace(**row['namespace']))
        torch.cuda.synchronize()
        duration = (perf_counter()-start)*1000
        require(packet.status in ('ok','empty'), '校准检测失败 '+str(packet.error_message))
        counter.finish()
        return predictions, duration
    try:
        with locked_nms_backend(backend) as nms:
            counter.attach(model, list(CLASSES), __version__)
            first = load(rows[0])
            for _ in range(20):
                detect(first, rows[0], 'warmup')
            counter.end_warmup()
            for row in rows:
                preds, ms = detect(load(row), row, 'model_val')
                append_json(log, dict(key=row['key'], camera=row['camera_side'], detector_ms=ms,
                                      image_sha256=row['image_sha256'], detections=[asdict(d) for d in preds]))
                for threshold, counts in totals_for_frame(GRID, gt_from_row(row), preds).items():
                    totals[seed,row['camera_side'],threshold].update(counts)
            counter.verify_complete()
            require(nms['postprocess_calls'] == 20 + len(rows) and nms['kernel_calls'] > 0,
                    '未逐帧观测到冻结后端执行 NMS')
    finally:
        counter.close()
    props = torch.cuda.get_device_properties(0)
    return dict(seed=seed, predictions_sha256=sha256(log), counter=counter.report(),
                gpu=props.name, gpu_uuid=str(props.uuid), torch=torch.__version__, cuda=torch.version.cuda,
                ultralytics=__version__, weights_sha256=expected, nms=nms)


def draw(directory, curves, threshold):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    configure_plot_fonts()
    fig, ax = plt.subplots(figsize=(10,5.5), layout='constrained')
    for i,group in enumerate(curves[0]['groups']):
        side = '路侧' if group['camera']==SIDES[0] else '车端'
        ax.plot(GRID,[r['groups'][i]['f1'] for r in curves],linewidth=1,alpha=.75,label=f"seed {group['seed']} {side}")
    ax.plot(GRID,[r['mean_f1'] for r in curves],color='black',marker='o',label='六组等权平均')
    ax.axvline(threshold,color='#614490',linestyle='--',label=f'选中 {threshold:.2f}')
    ax.set(xlabel='车辆原始置信度阈值',ylabel='F1',title='训练路口校准帧的车辆精确率与召回率调和均值')
    ax.legend(ncol=3)
    for fmt in ('png','svg'):
        fig.savefig(directory/f'车辆操作点校准曲线.{fmt}',dpi=300)
    plt.close(fig)


def read_backend_decision(path, backend):
    decision = read_json(path)
    require(backend in ('original','torchvision') and decision['selected_backend'] == backend,
            '请求的 NMS 后端和预登记性能对照决定不一致')
    return sha256(path)


def run(execute=False, backend='original'):
    opts=local_options(FAST_OPTIONS)
    node=opts['OUTPUT_ROOT']
    study=node/'02_运行产物'/STUDY
    output=study/'vehicle_calibration'
    rows=read_inputs(opts['INPUT_ROOT'],study)
    round_root=study/'round01_yolo11n'
    paths=[round_root/f'seed_{s}'/'YOLO11n'/f'seed_{s}'/'训练/weights/best.pt' for s in SEEDS]
    weights=weight_identity(round_root/'evaluation', MODEL, PARTITION_SHA, ASSETS[MODEL['weights']], paths, SEEDS)
    keys=[r['key'] for r in rows]
    order=hashlib.sha256(('\n'.join(keys)+'\n').encode()).hexdigest()
    plan=dict(schema='n17-vehicle-operating-v1',model='YOLO11n',weights=weights,split_sha256=PARTITION_SHA,
              source_index_sha256=INDEX_SHA,calibration_order_sha256=order,calibration_frames=len(rows),
              frames_per_camera=dict(Counter(r['camera_side'] for r in rows)),grid=list(GRID),
              confirmed_test_media_opened=0,carla_frames=0,confirmed_site_frames=0,
              nms_backend=backend, official_initial_weight_sha256=ASSETS[MODEL['weights']],
              warmup_per_weight=20, scored_per_weight=len(rows), retention_confidence=.01,
              rank='sha256(UTF8('+PREFIX+' + key))',scoring='class vehicle, IoU=0.50, six equal-weight F1; smallest maximizing threshold')
    decision = study/'vehicle_calibration_decision'/'NMS后端决定.json'
    if execute or decision.exists():
        plan['nms_decision_sha256'] = read_backend_decision(decision, backend)
    if not execute:
        return plan
    with execution_lock(node/'.gpu_0.lock'):
        if output.exists():
            listing=read_json(output/'产物清单.json')
            require(listing==manifest(output), '已封存校准目录的文件改变')
            record=read_json(output/'车辆操作点.json')
            require(all(record.get(k)==v for k,v in plan.items()) and record['status']=='completed' and
                    sha256(output/'车辆操作点.json')==(output/'车辆操作点.sha256').read_text('ascii').strip(),
                    '已封存校准结果不符')
            return record
        info=source_info()
        output.mkdir()
        state=output/'校准状态.json'
        write_json(state,dict(status='running',started_at=now(),plan=plan))
        try:
            os.environ.update(YOLO_OFFLINE='true',YOLO_AUTOINSTALL='false',
                              YOLO_CONFIG_DIR=str(node/'04_开发与复核/Ultralytics设置'))
            write_json(output/'校准帧与来源.json',[dict(key=r['key'],camera=r['camera_side'],image_sha256=r['image_sha256'],
                       episode=r['namespace']['episode_id'],image=r['image'],gt=r['gt']) for r in rows])
            totals=defaultdict(Counter)
            arms=[predict_arm(s,p,weights[f'seed_{s}'],rows,output,totals,backend) for s,p in zip(SEEDS,paths)]
            chosen,curves=choose_threshold(totals)
            write_json(output/'十三档六组原值.json',curves)
            draw(output,curves,chosen)
            record=dict(**plan,status='completed',vehicle_threshold=chosen,
                        thresholds={c:(chosen if c=='vehicle' else .15) for c in CLASSES},
                        source_commit=info['source_commit'],source_fingerprint_sha256=info['source_fingerprint_sha256'],
                        calibration_table_sha256=sha256(output/'十三档六组原值.json'),
                        plot_sha256={fmt:sha256(output/f'车辆操作点校准曲线.{fmt}') for fmt in ('png','svg')},
                        coverage_sha256=sha256(output/'校准帧与来源.json'), arms=arms)
            final=output/'车辆操作点.json'
            write_json(final,record)
            (output/'车辆操作点.sha256').write_text(sha256(final)+'\n',encoding='ascii')
            write_json(state,dict(status='completed',finished_at=now(),record_sha256=sha256(final)))
            write_json(output/'产物清单.json',manifest(output))
        except BaseException as exc:
            write_json(state,dict(status='failed',error=repr(exc),finished_at=now(),plan=plan))
            raise
    return record


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',action='store_true',help='显式执行已预登记的三权重 CUDA 校准')
    parser.add_argument('--nms-backend', choices=('original','torchvision'), default='original',
                        help='真实校准必须与 NMS 后端决定文件一致')
    args=parser.parse_args(argv)
    print(json.dumps(run(args.run, args.nms_backend),ensure_ascii=False,indent=2))
