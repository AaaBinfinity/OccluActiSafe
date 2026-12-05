"""N17以同一YOLO26x/17最佳权重对照960和1280。默认仅核验文件，--run执行一次。"""
import argparse
import csv
import hashlib
import json
from importlib.metadata import version
from collections import Counter, defaultdict
from pathlib import Path
import os
import sys

from occluactisafe.common.config import PROJECT_ROOT
from occluactisafe.evaluation.detection_metrics import _match
from occluactisafe.experiments.detector_data import DEFAULT_CONFIG, load_config
from occluactisafe.experiments.detector_evaluation import evaluate_one, gt_from_row
from occluactisafe.experiments.detector_server import execution_lock
from occluactisafe.experiments.run_store import manifest, now, read_json, sha256, write_json
from occluactisafe.experiments.visual_fonts import chinese_font
from occluactisafe.perception.types import Detection

RUN = 'n17_local_yolo26x_seed17_92d375486a7b463d90a5d8527d96ee33'
EXPERIMENT = 'n17_resolution_yolo26x_seed17_960_1280'
WEIGHT = 'f8b7a3bc595f856f6c30813a72f96c78641dd83d7e5d417b0b8be35c06b80590'
BASE = 'f8a74eea2957c4fe1a9d2dfad7e8fc6ae073dad4d3ec2fb0af3f906316d569b4'
MANIFEST = '0a2b7304976bc3f37abb24bb3dab0a2ad5d529adbaf8e736619638b6f1ce823a'
INDEX = 'f6d0207ead09d97d702a8e07258920829a05f934215cee97e9a5d482a85a8561'
SOURCE_INDEX = '83e9454340af6857bb7ccb5bf5b608560a764c9a8406a57cc123316b7f722870'
ORDERED = 'ab6c18e093e4814046960233551624af82723f35c6c89c22f955911f8eeba746'
ORDERED_KEYS = '85abdc149248a49f7157c3c03916ceeb4c76b536707c7362dd37e468b67e5503'
DOMAINS = {'SPD': 2885, 'CARLA': 300}
CLASSES = ('vehicle', 'pedestrian', 'cyclist', 'barrowlist', 'traffic_cone')
SIZES = (960, 1280)
SCORED = sum(DOMAINS.values())
WARM = 20


def require(condition, message):
    if not condition:
        raise ValueError(message)


def resolve(path):
    path = Path(path).expanduser()
    return (path if path.is_absolute() else PROJECT_ROOT / path).resolve()


def validation_rows(index):
    with index.open(encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            require(row['role'] in ('train', 'model_val'), '索引发现禁止角色')
            if row['role'] == 'model_val':
                yield row


def prepare(node, snapshot=None, weights=None, base=DEFAULT_CONFIG, font=None):
    node = resolve(node)
    job = node / '02_运行产物' / RUN
    weights = resolve(weights or job / 'YOLO26x/seed_17/训练/weights/best.pt')
    snapshot = resolve(snapshot or job / '冻结数据元信息')
    index = snapshot / '逐帧数据索引.jsonl'
    cfg = load_config(resolve(base))
    require(cfg['_config_sha256'] == BASE and sha256(weights) == WEIGHT, '冻结基础配方或最佳权重SHA不符')
    require(sha256(index) == INDEX and sha256(snapshot/'数据清单.json') == MANIFEST, '冻结数据SHA不符')
    info = read_json(snapshot/'数据清单.json')
    require(info['schema_version'] == 'n17-relocated-data-1' and info['status'] == 'completed'
            and info['source_config_sha256'] == BASE and info['source_index_sha256'] == SOURCE_INDEX
            and info['index_sha256'] == INDEX and tuple(info['classes']) == tuple(cfg['classes']) == CLASSES,
            '冻结来源、类别或数据状态不符')
    counts, keys = Counter(), set()
    ordered = hashlib.sha256()
    for row in validation_rows(index):
        require(row['key'] not in keys and Path(row['image']).is_file(), '重复模型验证帧或缺失冻结RGB')
        if not keys:
            require(sha256(row['image']) == row['image_sha256'], '预热首帧RGB SHA不符')
        keys.add(row['key'])
        counts[row['domain']] += 1
        ordered.update((row['key'] + '\t' + row['image_sha256'] + '\n').encode())
    require(counts == DOMAINS and ordered.hexdigest() == ORDERED, 'model_val实际域分母/帧序不符')
    require(version('ultralytics') == '8.4.197', '预热与计数路径仅核对过冻结的8.4.197')
    cfg.update(output_root=str(node), device=0, font_path=str(chinese_font(font)), dataset_snapshot={
        'root':str(snapshot), 'manifest_sha256':MANIFEST, 'index_sha256':INDEX, 'source_index_sha256':SOURCE_INDEX})
    plan = dict(model='YOLO26x', seed=17, stage='finetuned_best', weights=str(weights),
                weight_sha256=WEIGHT, base_config_sha256=BASE, snapshot=cfg['dataset_snapshot'],
                ordered_model_val_keys_and_rgb_sha256=ordered.hexdigest(), model_val_by_domain=dict(counts),
                evaluation=cfg['evaluation'], gates=cfg['gates'], sizes=list(SIZES), device=0,
                training_exposures=0, scoring_budget=2*SCORED, warmup_budget=2*WARM, forward_budget=2*(SCORED+WARM),
                test_media_opened=0, automatic_retry=False)
    return cfg, weights, index, plan


class ForwardBudget:
    """在实际预测后端计数，在模型执行前拒绝额外前向。持久回执在计时段外写。"""
    def __init__(self, size, state_path, *, scored_frames=None, official_coco=False):
        require(scored_frames is None or (type(scored_frames) is int and scored_frames > 0), '评分帧分母必须为正整数')
        self.size = size
        self._scored_frames = scored_frames
        self.official_coco = official_coco
        self.state_path = Path(state_path)
        self.counts = {'warmup':0, 'model_val':0}
        self.phase = None
        self.hook = None
        self.source_guard = None
        self.module = None
        self.started_call = False
        self.warmup_complete = False
        self.last_saved = 0

    @property
    def scored_frames(self):
        return SCORED if self._scored_frames is None else self._scored_frames

    def attach(self, model, classes, version):
        require(version == '8.4.197', '后端版本变化，须先复核隐式预热与hook路径')
        names = getattr(model.model, 'names', None)
        if self.official_coco:
            expected = {0:'person', 1:'bicycle', 2:'car', 3:'motorcycle', 5:'bus', 7:'truck'}
            require(isinstance(names, dict) and len(names) == 80 and
                    all(names.get(i) == name for i, name in expected.items()), '官方 COCO 类别映射不同')
        else:
            require(names == dict(enumerate(classes)), '微调类别名字与统一契约不同')
        # 此闭包随PyTorch模型deepcopy保持身份。在预测器setup、融合、算力分析中意外
        # 对源码模型或任何副本做前向时，尚无已绑定后端，必须在计算前拒绝。
        def guard_setup_forward(module, inputs):
            require(module is self.module and self.phase is not None, '预测器初始化或额外模型副本试图执行未授权前向')
        self.source_guard = model.model.register_forward_pre_hook(guard_setup_forward)
        model.add_callback('on_predict_start', self.on_predict_start)
        self.save()

    def on_predict_start(self, predictor):
        # 此事件先于本版stream_inference的AutoBackend.warmup(im)。
        require(predictor.model.format == 'pt' and not predictor.model.fp16 and not predictor.args.compile
                and not predictor.args.augment and not predictor.args.visualize and not predictor.args.embed,
                '对照要求未编译、无增广的原生PyTorch FP32')
        module = predictor.model.backend.model
        if self.hook is None:
            self.module = module
            self.hook = module.register_forward_pre_hook(self.before_forward)
        require(module is self.module, '预测器或模型实例被替换')
        predictor.done_warmup = True

    def begin(self, phase):
        require(phase in self.counts and self.phase is None, '推理调用重叠或阶段不明')
        require(self.warmup_complete == (phase == 'model_val'), '预热和评分顺序错误')
        limit = WARM if phase == 'warmup' else self.scored_frames
        require(self.counts[phase] < limit, '分配给当前阶段的前向预算已用完')
        self.phase, self.started_call = phase, False

    def before_forward(self, module, inputs):
        import torch
        require(module is self.module and self.phase is not None and not self.started_call, '出现未授权的额外网络前向')
        tensor = inputs[0]
        require(tensor.device.type == 'cuda' and tensor.device.index == 0 and tensor.dtype == torch.float32 and
                not torch.is_autocast_enabled() and tensor.ndim == 4 and tuple(tensor.shape[:2]) == (1,3)
                and max(tensor.shape[-2:]) == self.size, '真实前向设备/精度/分辨率/batch不符')
        self.started_call = True
        self.counts[self.phase] += 1

    def finish(self):
        require(self.started_call and self.phase is not None, '调用未观测到原生模型前向')
        self.phase, self.started_call = None, False
        if self.counts['model_val'] - self.last_saved >= 100:
            self.save()

    def end_warmup(self):
        require(self.counts == {'warmup':WARM, 'model_val':0} and self.phase is None, '预热前向分母不符')
        self.warmup_complete = True
        self.save()

    def verify_complete(self):
        require(self.phase is None and self.counts == {'warmup':WARM, 'model_val':self.scored_frames}, '实际评分前向分母不符')
        self.save()

    def report(self):
        return dict(imgsz=self.size, observed_forward_starts=self.counts.copy(), pending_phase=self.phase,
                    warmup_complete=self.warmup_complete,
                    batch=1, precision='FP32', gpu=0, maximum_forward_starts=WARM+self.scored_frames,
                    source='PyTorch实际后端顶层网络forward_pre_hook，含开始后失败的调用',
                    implicit_backend_warmup_disabled=True, flops_profile=False,
                    hard_kill_may_leave_unflushed_starts_maximum=100)

    def save(self):
        write_json(self.state_path, self.report())
        self.last_saved = self.counts['model_val']

    def close(self):
        if self.hook is not None:
            self.hook.remove()
        if self.source_guard is not None:
            self.source_guard.remove()
        self.save()


def strata_for_frame(gt, predictions):
    """先对全帧全部GT作一次工作点匹配，再按真实原图分层。"""
    det = [p for p in predictions if p.score >= .25]
    matched = {i for i, _ in _match(gt, det, .5)[0]}
    for i, g in enumerate(gt):
        if g.class_id == 'pedestrian':
            x1,y1,x2,y2 = g.xyxy
            edge = max(x2-x1, y2-y1)
            size = '≤32 px' if edge <= 32 else '32～96 px' if edge <= 96 else '>96 px'
            yield size, g.official_occlusion_state, int(i in matched)


def compare_domain_rows(size, result, classes):
    rows = []
    def add(domain, split, name, numerator, denominator, value, unit):
        rows.append(dict(分辨率=size, 域=domain, 分层=split, 指标=name, 分子=numerator, 分母=denominator, 数值=value, 单位=unit))
    for domain in DOMAINS:
        summary = result['domains'][domain]
        for cls in classes:
            stat = summary['by_class'].get(cls, {})
            hits, count = stat.get('tp',0), stat.get('gt',0)
            add(domain, cls, '分类召回', hits, count, hits/count if count else None, '比例')
        add(domain,'空帧','每空帧误报',summary['false_positives_in_negative_frames'],summary['negative_frames'],
            summary['false_positives_per_empty_frame'],'个/帧')
        for key,label in [('detector_ms','检测链p95'), ('detection_tracking_ms','检测至跟踪p95')]:
            v = summary['latency'][key]
            add(domain, '全部', label, None, v['count'], v['p95'], 'ms')
    add('双域','最慢域','准入检测链p95',None,SCORED,result['detector_p95_ms'],'ms')
    return rows


def pedestrian_rows(size, index, predictions):
    from itertools import zip_longest
    stats = defaultdict(lambda:[0,0])
    counts = Counter()
    with predictions.open(encoding='utf-8') as f:
        for row, text in zip_longest(validation_rows(index), f):
            require(row is not None and text is not None, '预测与冻结model_val帧数不同')
            pred = json.loads(text)
            require(pred['key'] == row['key'] and pred['domain'] == row['domain']
                    and pred['status'] in ('ok','empty'), '预测缺失/失败/顺序与冻结验证不同')
            counts[row['domain']] += 1
            if row['domain'] != 'SPD':
                continue
            gt = gt_from_row(row)
            det = [Detection(**d) for d in pred['detections']]
            for scale, occlusion, tp in strata_for_frame(gt, det):
                for group in (scale, scale+' / '+row['camera_side'], scale+' / 遮挡'+str(occlusion)):
                    stats[group][0] += tp
                    stats[group][1] += 1
    require(counts == DOMAINS and stats['≤32 px'][1] == 425, '双域帧数或SPD小行人分母改变')
    return [dict(分辨率=size,域='SPD',分层=k,指标='行人分层召回',分子=tp,分母=gt,数值=tp/gt,单位='比例')
            for k,(tp,gt) in sorted(stats.items())]


def save_comparison(root, rows, plan, sources):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from occluactisafe.experiments.visual_fonts import configure_plot_fonts
    configure_plot_fonts()
    csv_path = root/'分辨率双域指标对照.csv'
    with csv_path.open('w', encoding='utf-8-sig', newline='') as f:
        writer=csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    fig, axes = plt.subplots(2,2,figsize=(12,8),layout='constrained')
    for ax, (domain,metric,groups,title,unit) in zip(axes.flat, [
        ('SPD','分类召回',['vehicle','pedestrian','cyclist'],'SPD 各类召回','召回率'),
        ('SPD','行人分层召回',['≤32 px','32～96 px','>96 px'],'SPD 行人原图最长边','召回率'),
        ('CARLA','每空帧误报',['空帧'],'CARLA 空帧误报','误报数/帧'),
        (None,'检测链p95',['SPD','CARLA'],'原始逐帧延迟的第95百分位','毫秒')]):
        for i,size in enumerate(SIZES):
            values=[]
            for group in groups:
                val=next(r['数值'] for r in rows if r['分辨率']==size and r['指标']==metric
                         and (r['域']==domain and r['分层']==group if domain else r['域']==group))
                values.append(val)
            bars=ax.bar([j+.36*(i-.5) for j in range(len(groups))],values,.35,label=str(size))
            ax.bar_label(bars,fmt='%.3f',padding=2,fontsize=8)
        ax.set(title=title,ylabel=unit,xticks=range(len(groups)),xticklabels=groups)
        ax.legend()
        ax.margins(y=.2)
    images=[]
    for ext in ('png','svg'):
        file=root/f'双分辨率召回误报与延迟.{ext}'
        fig.savefig(file,dpi=160)
        images.append({'path':file.name,'sha256':sha256(file)})
    plt.close(fig)
    write_json(root/'图表来源与哈希.json',dict(inputs=plan,raw_sha256=sources,csv_sha256=sha256(csv_path),
               images=images,operating_confidence=.25,iou=.5,matching='全帧同类匈牙利一对一匹配后按GT分层',
               latency='同步GPU的原生detector_ms含RGB转BGR、预处理、推理、后处理及框转CPU，不含读图/跟踪；准入取两域p95较大值'))


def verify_saved_timings(raw, metrics):
    """从真实逐帧JSONL复验成对帧序、状态、分母和未平滑的两条p95。"""
    import numpy as np
    keys = hashlib.sha256()
    timings = defaultdict(list)
    with raw.open(encoding='utf-8') as lines:
        for line in lines:
            frame = json.loads(line)
            domain = frame['domain']
            require(domain in DOMAINS and frame['status'] in ('ok','empty') and not frame['error'],
                    '保存预测出现未知域或失败帧')
            keys.update((frame['key'] + '\t' + domain + '\n').encode())
            timings[domain].append((frame['detector_ms'], frame['detection_tracking_ms']))
    require(keys.hexdigest()==ORDERED_KEYS and {d:len(v) for d,v in timings.items()}==DOMAINS,
            '保存预测行数/域/帧序与冻结model_val不符')
    for domain, pairs in timings.items():
        values = np.asarray(pairs, dtype=float)
        require(np.isfinite(values).all() and (values>=0).all() and (values[:,1]>=values[:,0]).all(),
                '原始检测/跟踪延迟不合法')
        for i, name in enumerate(('detector_ms','detection_tracking_ms')):
            observed=metrics['domains'][domain]['latency'][name]
            require(observed['count']==len(pairs) and observed['unit']=='ms'
                    and float(np.percentile(values[:,i],95))==observed['p95'], '原始逐帧检测链p95复算不符')
    worst=max(d['latency']['detector_ms']['p95'] for d in metrics['domains'].values())
    require(worst==metrics['detector_p95_ms'], '双域准入p95聚合不符')



def verify_resolution(index_path, expected_sha256=None):
    """只读核对完整双分辨率收尾。成功返回JSON摘要，任一缺项抛出异常。"""
    index = Path(index_path).resolve()
    root = index.parent
    require(index.name == '产物清单.json' and root.name == EXPERIMENT, '双分辨率清单路径不符')
    digest = sha256(index)
    require(not expected_sha256 or digest == expected_sha256, '双分辨率总清单SHA不符')
    entries = read_json(index)
    recorded = {row['path']:row for row in entries}
    require(len(entries) == len(recorded), '产物清单路径重复')
    files = {p.relative_to(root).as_posix():p for p in root.rglob('*') if p.is_file() and p != index}
    require(recorded.keys() == files.keys(), '双分辨率产物集合与冻结清单不符')
    for key, file in files.items():
        require(file.resolve().is_relative_to(root) and file.stat().st_size == recorded[key]['bytes']
                and sha256(file) == recorded[key]['sha256'], f'产物SHA或长度错误：{key}')
    state = read_json(root/'对照状态.json')
    require(state['status']=='completed' and state['model']=='YOLO26x' and state['seed']==17
            and state['stage']=='finetuned_best' and state['weight_sha256']==WEIGHT
            and state['snapshot']['index_sha256']==INDEX and state['snapshot']['manifest_sha256']==MANIFEST
            and state['base_config_sha256']==BASE and state['model_val_by_domain']==DOMAINS
            and state['ordered_model_val_keys_and_rgb_sha256']==ORDERED
            and (state['actual_scored'],state['actual_warmup'],state['actual_training'])==(6370,40,0)
            and state['test_media_opened']==0 and set(state['arms'])=={'960','1280'},
            '双分辨率对照未按冻结预算和身份完成')
    for size in SIZES:
        record = state['arms'][str(size)]
        prefix = f'输入{size}/'
        metrics = read_json(root/prefix/'验证指标.json')
        budget = read_json(root/f'实际网络前向_{size}.json')
        require(record['status']=='completed' and record['actual_frames']==SCORED
                and record['forward_audit']==metrics['forward_budget']==budget
                and budget['observed_forward_starts']=={'warmup':20,'model_val':3185}
                and budget['batch']==1 and budget['precision']=='FP32' and budget['gpu']==0
                and budget['imgsz']==size and budget['warmup_complete'] and budget['pending_phase'] is None
                and metrics['status']=='completed' and not metrics['errors'] and metrics['actual_frames']==SCORED
                and metrics['split']=='model_val' and metrics['stage']=='finetuned_best'
                and metrics['weight_sha256']==WEIGHT and metrics['data_index_sha256']==INDEX
                and {d:m['frames'] for d,m in metrics['domains'].items()}==DOMAINS,
                f'{size}真实GPU指标或前向审计不符')
        verify_saved_timings(root/prefix/'逐帧预测跟踪与计时.jsonl', metrics)
        for entry in read_json(root/prefix/'产物清单.json'):
            require(recorded[prefix+entry['path']]['sha256']==entry['sha256'], '子清单SHA与总清单不符')
    charts = read_json(root/'图表来源与哈希.json')
    expected_sources = {f'冻结评测配置_{s}.yaml' for s in SIZES}
    expected_sources.update(f'输入{s}/{p}' for s in SIZES for p in ('验证指标.json','逐帧预测跟踪与计时.jsonl'))
    require(set(charts['raw_sha256'])==expected_sources,'两种分辨率的图表原始来源不全')
    for path, sha in charts['raw_sha256'].items():
        require(recorded[path]['sha256']==sha, '图表引用原值SHA不符')
    require(recorded['分辨率双域指标对照.csv']['sha256']==charts['csv_sha256']
            and {x['path'] for x in charts['images']}=={'双分辨率召回误报与延迟.png','双分辨率召回误报与延迟.svg'}
            and all(recorded[x['path']]['sha256']==x['sha256'] for x in charts['images']),
            '中文CSV/PNG/SVG或来源不符')
    return dict(status='verified',index=str(index),sha256=digest,files=len(entries),scored=6370,warmup=40,
                actual_training=0,scope='单权重、两种输入分辨率的model_val开发对照')



def run(cfg, weights, index, plan):
    import yaml
    node = Path(cfg['output_root'])
    root = node / '02_运行产物' / EXPERIMENT
    ticket_dir = node / '03_验收证据' / EXPERIMENT
    with execution_lock(node/'.gpu_0.lock'):
        require(not root.exists(), '此对照已有产物，禁止重新消耗曝光')
        ticket_dir.mkdir(parents=True, exist_ok=False)
        write_json(ticket_dir/'单次预算票据.json', dict(started_at=now(), result_root=str(root), **plan))
        root.mkdir(parents=True,exist_ok=False)
        receipt = dict(status='running',started_at=now(), arms={str(s):{'status':'not_started'} for s in SIZES},
                       implementation_sha256=sha256(__file__), evaluator_sha256=sha256(sys.modules[evaluate_one.__module__].__file__),
                       ticket_sha256=sha256(ticket_dir/'单次预算票据.json'), **plan)
        state = root/'对照状态.json'
        write_json(state, receipt)
        all_rows, sources = [], {}
        try:
            for size in SIZES:
                arm = root/f'输入{size}'
                record = receipt['arms'][str(size)]
                record.update(status='running')
                write_json(state,receipt)
                config = {k:v for k,v in cfg.items() if not k.startswith('_')}
                config['evaluation'] = dict(cfg['evaluation'],imgsz=size)
                frozen = root/f'冻结评测配置_{size}.yaml'
                frozen.write_text(yaml.safe_dump(config,allow_unicode=True,sort_keys=False),encoding='utf-8')
                audit = ForwardBudget(size,root/f'实际网络前向_{size}.json')
                try:
                    result = evaluate_one(load_config(frozen),{'family':'YOLO26x','end2end':True},weights,
                                          'finetuned_best',17,arm,forward_audit=audit)
                    require(result['status']=='completed' and not result['errors'] and result['actual_frames']==SCORED
                            and result['weight_sha256']==WEIGHT and result['data_index_sha256']==INDEX
                            and result['config_sha256']==sha256(frozen)
                            and {d:m['frames'] for d,m in result['domains'].items()}==DOMAINS, '实际冻结配置、数据或评分回执不完整')
                    audit.verify_complete()
                    raw = arm/'逐帧预测跟踪与计时.jsonl'
                    all_rows.extend(compare_domain_rows(size,result,cfg['classes']))
                    all_rows.extend(pedestrian_rows(size,index,raw))
                    for file in (raw,arm/'验证指标.json',frozen):
                        sources[file.relative_to(root).as_posix()]=sha256(file)
                    record.update(status='completed', actual_frames=result['actual_frames'])
                except BaseException as exc:
                    record.update(status='failed_or_interrupted',error=repr(exc))
                    raise
                finally:
                    record.update(forward_audit=audit.report())
                    write_json(state,receipt)
            save_comparison(root,all_rows,plan,sources)
            receipt.update(status='completed',actual_scored=2*SCORED,actual_warmup=2*WARM,actual_training=0)
        except BaseException as exc:
            receipt.update(status='failed_or_interrupted',error=repr(exc))
            raise
        finally:
            receipt['finished_at'] = now()
            write_json(state,receipt)
            entries = manifest(root)
            for subindex in sorted(root.glob('输入*/产物清单.json')):
                entries.append(dict(path=subindex.relative_to(root).as_posix(),bytes=subindex.stat().st_size,
                                    sha256=sha256(subindex)))
            write_json(root/'产物清单.json', entries)
    return root


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--node-root',default=os.environ.get('N17_OUTPUT_ROOT'))
    parser.add_argument('--snapshot')
    parser.add_argument('--weights')
    parser.add_argument('--base-config',default=DEFAULT_CONFIG)
    parser.add_argument('--font')
    parser.add_argument('--run',action='store_true')
    args=parser.parse_args(argv)
    node=args.node_root or load_config(resolve(args.base_config))['output_root']
    cfg, weight, index, plan = prepare(node,args.snapshot,args.weights,args.base_config,args.font)
    if args.run:
        print(run(cfg,weight,index,plan),flush=True)
    else:
        print(json.dumps({'status':'checked','GPU前向':0,'plan':plan},ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
