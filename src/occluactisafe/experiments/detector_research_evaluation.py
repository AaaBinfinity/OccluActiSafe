"""N17 路口留出研究评测。开发、一次性确认和原 N16 准入分别记账。"""
import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import runpy

from .detector_data import load_config
from .detector_evaluation import comparison_plots, evaluate_one
from .detector_models import ASSETS, expanded_models
from .detector_server import execution_lock
from .resolution_trial import BASE, CLASSES, ForwardBudget, INDEX, RUN, SOURCE_INDEX, require
from .run_store import read_json, sha256, write_json
from .selection import family_candidates, select_detector


SEEDS = (17, 29, 43)
PRIMARY = ('vehicle', 'pedestrian', 'cyclist')
STUDY = 'n17_research_20261205'
HOLDOUT = 'yizhuang10'
PARTITION_SHA = 'ce200181cb97ca1ee209580d3d3eaa67ed313b39a90edce8b58cb39c6dc77ed6'
CONFIRMATION_SHA = 'c1a3e254db06ae2f50f96ceb656dd84a6a8bd9feedd5d53f356cc66014c50837'
ROOT = Path(load_config()['output_root'])
CAMERA_COUNTS = {'SPD': 2885, 'CARLA': 300}


def ids(data, field):
    values = data[field]
    require(isinstance(values, list) and values and all(isinstance(v, str) and v for v in values)
            and len(values) == len(set(values)), f'{field} 含空值或重复帧')
    return set(values)


def evaluation_rows(index, split, confirmation, phase):
    train = ids(split, 'train_keys')
    dev = ids(split, 'dev_keys')
    held = ids(confirmation, 'confirm_keys')
    require(not (train & dev or train & held or dev & held), '训练、开发、确认帧交叉')
    found, actual_holdout, found_dev = set(), set(), set()
    episodes, dev_episodes, chosen = {}, set(), []
    with index.open(encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            key, role, domain = row['key'], row['role'], row['domain']
            require(role in ('train', 'model_val') and domain in ('SPD', 'CARLA') and key not in found,
                    '索引角色、域或帧键无效')
            found.add(key)
            is_aux = domain == 'CARLA' and role == 'model_val'
            if key in train:
                require(role == 'train', '验证帧混入训练集')
            if key in dev or key in held:
                require((domain == 'SPD' and role == 'train') or (key in dev and is_aux),
                        '开发或确认键来源不符')
            if domain == 'SPD' and role == 'train':
                episode = row['namespace']['episode_id']
                episodes.setdefault(episode, set()).add(key)
                if episode.partition('-')[0] == HOLDOUT:
                    actual_holdout.add(key)
                if key in dev:
                    dev_episodes.add(episode)
                    found_dev.add(key)
            if phase == 'v1':
                select = role == 'model_val'
            else:
                select = is_aux or key in (dev if phase == 'dev' else held)
            if select:
                chosen.append(dict(row, original_n15_role=role, role='model_val'))
    require(train | dev | held <= found, '分组含未知帧')
    require(actual_holdout == held and len(held) == 5462, '确认集须完整覆盖预注册的 yizhuang10')
    require(found_dev and found_dev == set.union(*(episodes[e] for e in dev_episodes)),
            '开发集须覆盖完整路口内片段')
    counts = Counter(row['domain'] for row in chosen)
    require(counts['CARLA'] == 300 and counts['SPD'] > 0, '评分域帧数不符')
    if phase == 'v1':
        require(counts == CAMERA_COUNTS, '原 N16 验证集分母不符')
    return chosen


def freeze(path, record):
    if path.exists():
        require(read_json(path) == record, f'评测冻结内容已改变 {path}')
    else:
        write_json(path, record)


def write_snapshot(folder, rows):
    folder.mkdir(exist_ok=True, parents=True)
    index = folder/'逐帧数据索引.jsonl'
    content = ''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in rows).encode()
    digest = hashlib.sha256(content).hexdigest()
    if index.exists():
        require(sha256(index) == digest, '评测快照帧序或来源有变')
    else:
        with index.open('xb') as stream:
            stream.write(content)
    path = folder/'数据清单.json'
    freeze(path, dict(schema_version='n17-relocated-data-1', status='completed', source_index_sha256=SOURCE_INDEX,
                      index_sha256=digest, classes=list(CLASSES), counts=dict(Counter(r['domain'] for r in rows))))
    return dict(root=str(folder), index_sha256=digest, source_index_sha256=SOURCE_INDEX, manifest_sha256=sha256(path))


def finite(value, lower, upper):
    require(isinstance(value, (float, int)) and math.isfinite(value) and lower <= value <= upper,
            '预注册指标缺失或超出数值范围')
    return value


def class_counts(domain, cls):
    # score_detections 对既无 GT 又无操作点预测的类省略整行。
    counts = domain['by_class'].get(cls, dict(gt=0, tp=0, fp=0, fn=0))
    gt, tp, fp, fn = (counts.get(key) for key in ('gt', 'tp', 'fp', 'fn'))
    require(all(type(v) is int and v >= 0 for v in (gt,tp,fp,fn)) and gt == tp+fn, '分类分母无效')
    return dict(gt=gt, tp=tp, fp=fp, fn=fn)


def class_ap(domain, cls):
    value = domain['ap50_by_class'].get(cls)
    if value is None or class_counts(domain, cls)['gt'] == 0:
        return None
    return finite(value, 0, 1)


def ap_values(domain):
    values = [class_ap(domain, cls) for cls in PRIMARY]
    macro = sum(values)/len(values) if None not in values else None
    return {'macro_ap50': macro, 'pedestrian_ap50': values[1]}


def research_gate(candidate, baseline):
    for r in (candidate, baseline):
        require(r['status'] == 'completed' and not r['errors'] and r['split'] == 'model_val',
                '评分未完整完成')
    require(candidate['data_index_sha256'] == baseline['data_index_sha256']
            and candidate['config_sha256'] == baseline['config_sha256'], '基线与候选验证条件不相同')
    reasons, by_class = [], {}
    domain = candidate['domains']['SPD']
    for cls in PRIMARY:
        counts = by_class[cls] = class_counts(domain, cls)
        gt, tp, fp, fn = (counts[k] for k in ('gt','tp','fp','fn'))
        if gt == 0 or tp < fn or tp < fp:
            reasons.append(cls + '的GT分母、召回或精确率未达标')
    effect = ap_values(domain)
    reference = ap_values(baseline['domains']['SPD'])
    if None in (effect['macro_ap50'], reference['macro_ap50']):
        reasons.append('三类宏平均AP50不可估计')
    elif effect['macro_ap50'] <= reference['macro_ap50']:
        reasons.append('三类宏平均AP50未高于官方基线')
    if None in (effect['pedestrian_ap50'], reference['pedestrian_ap50']):
        reasons.append('行人AP50不可估计')
    elif effect['pedestrian_ap50'] < reference['pedestrian_ap50']:
        reasons.append('行人AP50低于官方基线')
    carla = candidate['domains']['CARLA']
    require(carla['negative_frames'] == 60, 'CARLA空帧分母改变')
    fp = carla['false_positives_in_negative_frames']
    require(type(fp) is int and fp >= 0 and fp/60 == candidate['carla_empty_frame_fp'], '空帧误报统计不符')
    if fp > 6:
        reasons.append('CARLA空帧误报超过0.10个/帧')
    times = {d: finite(candidate['domains'][d]['latency']['detector_ms']['p95'], 0, math.inf)
             for d in ('SPD','CARLA')}
    if max(times.values()) > 100:
        reasons.append('检测链p95超过100毫秒')
    return dict(eligible=not reasons, reasons=reasons, spd_class_counts=by_class, spd=effect,
                spd_official=reference, carla_negative_fp=fp, negative_frames=60, detector_p95_ms=times)


def arm_directory(directory, name):
    ticket = directory/(name+'_零面积修复重评.json')
    if directory.name == 'dev' and name.startswith('seed_') and ticket.is_file():
        return directory/(name+'_零面积修复')
    return directory/name


def authorize_zero_area_retry(directory, name, weight_sha, cfg):
    """单独保存原失败证据指纹；新臂与原前向账均有独立路径。"""
    require(directory.name == 'dev' and name in {f'seed_{s}' for s in SEEDS}, '仅允许开发候选修复重评')
    first = directory/name
    state_path = first/'评测状态.json'
    first_counter = directory/(name+'_前向计数.json')
    state, counter = read_json(state_path), read_json(first_counter)
    require(state['status'] == 'failed' and state['error'] == "ValueError('检测框面积必须为正')"
            and state['seed'] == int(name.split('_')[1]) and state['weight_sha256'] == weight_sha
            and state['config_sha256'] == cfg['_config_sha256']
            and state['data_index_sha256'] == cfg['dataset_snapshot']['index_sha256']
            and state['forward_budget'] == counter and counter['pending_phase'] == 'model_val'
            and counter['observed_forward_starts']['model_val'] > 0, '原开发失败的原因、前向账或评分身份不符')
    ticket = directory/(name+'_零面积修复重评.json')
    require(ticket.exists() or not (directory/(name+'_封存.json')).exists(), '原臂已经封存')
    freeze(ticket, dict(reason='原解析器拒绝零面积框，使用相同权重和验证帧全量重评',
                        weight_sha256=weight_sha, config_sha256=cfg['_config_sha256'],
                        previous_observed_forward_starts=counter['observed_forward_starts'],
                        previous_state_sha256=sha256(state_path), previous_forward_sha256=sha256(first_counter),
                        previous_predictions_sha256=sha256(first/'逐帧预测跟踪与计时.jsonl')))


def evaluate_arm(directory, cfg, model, name, weight, digest, count, *, operating_policy=None):
    arm = arm_directory(directory, name)
    if arm != directory/name:
        authorize_zero_area_retry(directory, name, digest, cfg)
    receipt = directory/(name+'_封存.json')
    paths = (arm/'验证指标.json', arm/'逐帧预测跟踪与计时.jsonl', arm/'产物清单.json')
    require(sha256(weight) == digest, '待评权重哈希已改变')
    official = name == 'official'
    seed = None if official else int(name.split('_')[1])
    if receipt.exists():
        sealed = read_json(receipt)
        require(sealed['files'] == {p.name:sha256(p) for p in paths} and sealed['weight_sha256'] == digest,
                '已完成评测的证据改变')
    else:
        counter_path = directory/(arm.name+'_前向计数.json')
        require(not arm.exists() and not counter_path.exists(), f'已有未完成的评分尝试，不能自动重放 {arm}')
        counter = ForwardBudget(cfg['evaluation']['imgsz'], counter_path,
                                scored_frames=count, official_coco=official)
        options = {} if operating_policy is None else {'operating_policy': operating_policy}
        evaluate_one(cfg, model, weight, 'pretrained' if official else 'finetuned', seed, arm,
                     forward_audit=counter, retain_zero_area=True, **options)
        counter.verify_complete()
        freeze(receipt, dict(weight_sha256=digest, files={p.name:sha256(p) for p in paths}))
    record = read_json(paths[0])
    require(record['status'] == 'completed' and record['seed'] == seed and record['weight_sha256'] == digest
            and record['actual_frames'] == count and record['expected_frames'] == count and not record['errors']
            and record['data_index_sha256'] == cfg['dataset_snapshot']['index_sha256']
            and record['config_sha256'] == cfg['_config_sha256'] and record['family'] == model['family']
            and record['forward_budget']['observed_forward_starts'] == {'warmup':20, 'model_val':count},
            '既有评分身份、输出、前向计数或数据不符')
    if operating_policy is not None:
        point, protocol = record['operating_point'], cfg['operating_protocol']
        require(point['thresholds'] == operating_policy.thresholds == protocol['thresholds']
                and record['actual_nms']['backend'] == protocol['nms_backend']
                and record['actual_nms']['postprocess_calls'] == count + 20 and 0 < record['actual_nms']['kernel_calls'] <= count + 20
                and point['calibration_sha256'] == protocol['calibration_sha256']
                and point['algorithm_sha256'] == record['source_fingerprint_sha256'] == protocol['algorithm_sha256']
                and point['timed_in_detector'] is True and point['ranking'] == 'raw'
                and point['tracking'] == 'raw_positive_area', '实际推理与冻结校准算子不符')
    return record


def weight_identity(study, model, split_sha, official, paths, seeds):
    require(len(paths) == len(seeds), '权重份数与选定的 seed 数不一致')
    hashes, recipes = {}, set()
    for seed, path in zip(seeds, paths):
        directory = study.parent/f'seed_{seed}'
        training = directory/model['family']/f'seed_{seed}'/'训练'
        task = read_json(directory/'专项训练任务.json')
        state = read_json(training.parent/'训练状态.json')
        digest = sha256(path)
        require(path.resolve() == (training/'weights/best.pt').resolve() and task['status'] == 'completed'
                and task['seed'] == state['seed'] == seed and task['model'] == state['family'] == model['family']
                and task['weight_name'] == model['weights'] and state['initial_weight_sha256'] == official
                and task['split_sha256'] == split_sha and task['weights']['best_sha256'] == digest
                and state['status'] == 'completed', '权重路径、初始化、seed、开发划分或训练身份不符')
        recipes.add(task['recipe_sha256'])
        hashes[f'seed_{seed}'] = digest
    require(len(recipes) == 1 and len(set(hashes.values())) == len(seeds), '配方混合或权重重复')
    return hashes


def promote(dev, weights, split_sha, confirm_sha, official, model):
    require(set(weights) == {f'seed_{s}' for s in SEEDS} and dev['phase'] == 'dev' and dev['eligible'] is True
            and dev['weights'] == weights and dev['split_sha256'] == split_sha
            and dev['confirmation_sha256'] == confirm_sha and dev['official_sha256'] == official
            and dev['model'] == model and set(dev['decisions']) == set(weights)
            and all(r['eligible'] is True for r in dev['decisions'].values()),
            '一次性确认要求相同划分、官方基线及开发三 seed 各自达标的冻结权重')


def draw_research_scores(directory, results):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from .visual_fonts import configure_plot_fonts
    configure_plot_fonts()
    rows = []
    for name, result in results.items():
        domain = result['domains']['SPD']
        for cls in PRIMARY:
            counts = class_counts(domain, cls)
            hits, gt, predicted = counts['tp'], counts['gt'], counts['tp']+counts['fp']
            rows.append(dict(候选=name, 类别=cls, TP=counts['tp'], FP=counts['fp'], FN=counts['fn'], GT=counts['gt'],
                             召回率=hits/gt if gt else None, 精确率=hits/predicted if predicted else None,
                             AP50=class_ap(domain, cls),
                             宏平均AP50=ap_values(domain)['macro_ap50']))
    table = directory/'专项分类准入原值.csv'
    with table.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True, layout='constrained')
    for ax, cls, label in zip(axes, PRIMARY, ('车辆','行人','骑行者')):
        values = [r for r in rows if r['类别'] == cls]
        for offset, key in enumerate(('召回率','精确率','AP50')):
            ax.bar([i+(offset-1)*.24 for i in range(len(values))],
                   [r[key] if r[key] is not None else math.nan for r in values], width=.22, label=key)
            for i, row in enumerate(values):
                if row[key] is None:
                    ax.text(i+(offset-1)*.24, .02, 'NA', ha='center', fontsize=7)
        ax.set(title=f'{label}（GT {values[0]["GT"]}）', ylim=(0,1),
               xticks=range(len(values)), xticklabels=['官方' if r['候选']=='official' else r['候选'] for r in values])
    axes[0].set_ylabel('SPD 指标（0 至 1）')
    axes[-1].legend()
    fig.suptitle('路口开发验证' if directory.name == 'dev' else '预留路口确认')
    outputs = {}
    for ext in ('png','svg'):
        path = directory/('专项三类精度对照.'+ext)
        fig.savefig(path, dpi=220)
        outputs[path.name] = sha256(path)
    plt.close(fig)
    write_json(directory/'专项图表来源.json', dict(table=table.name, table_sha256=sha256(table),
                source_metrics={k:sha256(arm_directory(directory,k)/'验证指标.json') for k in results}, images=outputs))


def run(args, *, calibration=None):
    node = ROOT.absolute()
    study = args.study.absolute()
    require(study.is_relative_to(node/'02_运行产物'/STUDY) and study.name == ('evaluation_v21' if calibration else 'evaluation'),
            '研究评分须写入本次专项的独立轮次目录')
    model = next(m for m in expanded_models(['n','x']) if m['family'] == args.model)
    official = args.official or Path(runpy.run_path(str(Path(__file__).resolve().parents[3]/
        'configs/experiments/n17_local_fast.py'))['INPUT_ROOT'])/('weights' if args.model.endswith('n')
        else '扩展权重')/model['weights']
    official_sha = ASSETS[model['weights']]
    require(sha256(official) == official_sha, '官方配对基线与已冻结资产SHA不符')
    phase = args.phase
    baseline_only = args.baseline_only
    require(not baseline_only or phase == 'dev', '单独官方基线仅用于开发阶段')
    require(args.probe_seed is None or (phase == 'dev' and not baseline_only), '单 seed 诊断仅用于开发候选')
    retry = getattr(args, 'retry_zero_area', False)
    require(not retry or (phase == 'dev' and args.probe_seed in SEEDS and not baseline_only),
            '零面积修复重评必须显式指定开发诊断 seed')
    seeds = SEEDS if args.probe_seed is None else (args.probe_seed,)
    partition = node/'02_运行产物'/STUDY/'partition'
    split_file = args.split or partition/'split.json'
    confirm_file = args.confirmation or partition/'confirmation.json'
    index = node/'02_运行产物'/RUN/'冻结数据元信息/逐帧数据索引.jsonl'
    require(sha256(index) == INDEX, 'N17 原帧清单不符')
    split_sha, confirm_sha = sha256(split_file), sha256(confirm_file)
    require(split_sha == PARTITION_SHA and confirm_sha == CONFIRMATION_SHA,
            '训练/开发或确认划分与事前登记的 SHA-256 不符')
    keys = read_json(split_file)
    confirmation = read_json(confirm_file)
    require(split_sha == sha256(split_file) and confirm_sha == sha256(confirm_file), '读取划分时发生变化')
    paths = args.weights or [study.parent/f'seed_{s}'/args.model/f'seed_{s}/训练/weights/best.pt' for s in seeds]
    hashes = {} if baseline_only else weight_identity(study, model, split_sha, official_sha, paths, seeds)
    policy, protocol = None, None
    if calibration is not None:
        from .detector_calibrated_evaluation import ROUND, load_profile
        require(phase in ('dev','confirm') and args.model == 'YOLO11n' and not baseline_only and not retry
                and args.probe_seed is None and study == node/'02_运行产物'/STUDY/ROUND/'evaluation_v21',
                'V2.1 须使用固定目录、原三份权重及完整四臂开发或确认')
        policy, protocol = load_profile(*calibration, hashes)
    arm_options = {'operating_policy': policy} if policy is not None else {}
    device_lock = node/'.gpu_0.lock'
    directory = study/phase
    with execution_lock(device_lock):
        release = None
        if phase == 'confirm':
            dev_path = study/'dev/阶段结果.json'
            dev = read_json(dev_path)
            # 核对开发原始评分和判定，避免仅修改摘要触发确认。
            check_decisions(study/'dev', dev)
            promote(dev, hashes, split_sha, confirm_sha, official_sha, args.model)
            require(dev.get('operating_protocol') == protocol, '确认的校准谱或算子与开发版本不符')
            release = dict(model=args.model, weights=hashes, development_sha256=sha256(dev_path),
                           study=str(study), split_sha256=split_sha, confirmation_sha256=confirm_sha,
                           size=1280, confidence=.15, role='研究确认', holdout=HOLDOUT)
            if protocol is not None:
                release['operating_protocol'] = protocol
            ticket = node/'03_验收证据'/STUDY/'路口一次确认冻结.json'
            require(ticket.exists() or not directory.exists(), '已有确认目录缺少原始冻结票据')
            freeze(ticket, release)
        rows = evaluation_rows(index, keys, confirmation, phase)
        counts = dict(Counter(r['domain'] for r in rows))
        snapshot = write_snapshot(directory/'验证数据元信息', rows)
        cfg = load_config()
        require(cfg['_config_sha256'] == BASE, '原 V1 评测配置被修改')
        cfg['evaluation'].update(imgsz=960 if phase == 'v1' else 1280, confidence_operating=.25 if phase == 'v1' else .15)
        cfg.update(output_root=str(node), device=0, dataset_snapshot=snapshot)
        if protocol is not None:
            cfg['operating_protocol'] = protocol
        config_path = directory/'冻结评测配置.json'
        freeze(config_path, {k:v for k,v in cfg.items() if not k.startswith('_')})
        cfg['_config_sha256'] = sha256(config_path)
        contract = dict(phase=phase, model=args.model, split_sha256=split_sha, confirmation_sha256=confirm_sha,
                        official_sha256=official_sha, counts=counts, config_sha256=cfg['_config_sha256'],
                        frozen_confirmation=release)
        if protocol is not None:
            contract['operating_protocol'] = protocol
        freeze(directory/'评测条件.json', contract)
        result = {}
        if phase != 'v1':
            result['official'] = evaluate_arm(directory, cfg, model, 'official', official, official_sha, len(rows), **arm_options)
        if baseline_only:
            return directory/'official/验证指标.json'
        if args.probe_seed is None:
            freeze(directory/'待评权重.json', hashes)
        for name, path in zip(hashes, paths):
            if retry:
                authorize_zero_area_retry(directory, name, hashes[name], cfg)
            result[name] = evaluate_arm(directory, cfg, model, name, path, hashes[name], len(rows), **arm_options)
        if phase == 'v1':
            members = family_candidates(list(result.values()), SEEDS)
            decision = select_detector(members, cfg['gates'])
            eligible = decision['selected_candidate'] is not None
            decisions = decision
        else:
            decisions = {k: research_gate(result[k], result['official']) for k in hashes}
            eligible = all(v['eligible'] for v in decisions.values())
        if args.probe_seed is not None:
            path = directory/f'种子{args.probe_seed}开发诊断.json'
            freeze(path, dict(**contract, weights=hashes, decisions=decisions, confirmation_permitted=False))
            return path
        summary = dict(**contract, eligible=eligible, decisions=decisions, weights=hashes,
                       metrics_sha256={k:sha256(arm_directory(directory,k)/'验证指标.json') for k in result})
        if not (directory/'阶段结果.json').exists():
            comparison_plots(directory, list(result.values()))
            if phase != 'v1':
                draw_research_scores(directory, result)
        freeze(directory/'阶段结果.json', summary)
        return directory/'阶段结果.json'


def check_decisions(directory, summary):
    metrics = {}
    for name in ('official', *(f'seed_{s}' for s in SEEDS)):
        path = arm_directory(directory,name)/'验证指标.json'
        digest = sha256(path)
        require(summary['metrics_sha256'][name] == digest ==
                read_json(directory/(name+'_封存.json'))['files']['验证指标.json'], '开发评分SHA不符')
        record = read_json(path)
        expected = summary['official_sha256'] if name == 'official' else summary['weights'][name]
        require(record['weight_sha256'] == expected, '开发评分权重不符')
        if 'operating_protocol' in summary:
            protocol, point = summary['operating_protocol'], record['operating_point']
            require(record['config_sha256'] == summary['config_sha256'] and point['timed_in_detector'] is True
                    and record['actual_nms']['backend'] == protocol['nms_backend']
                    and point['thresholds'] == protocol['thresholds'] and point['calibration_sha256'] == protocol['calibration_sha256']
                    and point['algorithm_sha256'] == record['source_fingerprint_sha256'] == protocol['algorithm_sha256'],
                    '开发实际使用的车辆操作点与阶段结果不符')
        metrics[name] = record
    recomputed = {k:research_gate(metrics[k],metrics['official']) for k in metrics if k != 'official'}
    require(recomputed == summary['decisions'], '开发准入判定未能复算')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=('check','dev','confirm','v1'), default='check')
    parser.add_argument('--study', type=Path, default=ROOT/'02_运行产物'/STUDY/'round01_yolo11n/evaluation')
    parser.add_argument('--model', default='YOLO11n', choices=('YOLO11n','YOLO26x'))
    parser.add_argument('--split', type=Path)
    parser.add_argument('--confirmation', type=Path)
    parser.add_argument('--official', type=Path)
    parser.add_argument('--weights', type=Path, nargs='+', metavar='CHECKPOINT', help='按选定 seed 顺序，默认各自训练目录下的 best.pt')
    parser.add_argument('--baseline-only', action='store_true')
    parser.add_argument('--probe-seed', type=int, choices=SEEDS)
    parser.add_argument('--retry-zero-area', action='store_true', help='对同一开发权重另建臂重评零面积解析失败，保留原前向账')
    args = parser.parse_args(argv)
    if args.phase == 'check':
        print('N17 路口研究评测默认不启动 GPU。当前任务目录', args.study)
        return
    print(run(args), flush=True)
