"""读取 N17 已封存的十八项训练原生验证结果，保留每个图表数值的原件身份。"""
import hashlib
import json
import math
from pathlib import Path, PureWindowsPath
from statistics import mean


SUMMARY_SHA256 = 'd47fbee5f567e57bdc05d560d8927a0728cc19061f94e44e85e5aca7b16f3297'
MODELS = ('YOLO26n', 'YOLOv8n', 'YOLO11n', 'YOLO26x', 'YOLOv8x', 'YOLO11x')
SEEDS = (17, 29, 43)
IMAGE_COUNTS = {'SPD:train': 16703, 'CARLA:train': 300, 'SPD:model_val': 2885, 'CARLA:model_val': 300}
CLASS_NAMES = ('vehicle', 'pedestrian', 'cyclist', 'barrowlist', 'traffic_cone')
GT_COUNTS = (20079, 1427, 6091, 0, 0)
NATIVE_KEYS = {'precision': 'metrics/precision(B)', 'recall': 'metrics/recall(B)',
               'map50': 'metrics/mAP50(B)', 'map50_95': 'metrics/mAP50-95(B)'}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _contents(path, expected):
    # 校验和解析同一份字节，避免文件两次打开之间发生变化。
    data = path.read_bytes()
    _require(hashlib.sha256(data).hexdigest() == expected, f'SHA-256 不符，文件为 {path}')
    return data


def _native(path, expected_sha, phase, epoch):
    native = json.loads(_contents(path, expected_sha))
    _require(native['phase'] == phase and native['epoch'] == epoch, f'原生验证阶段或轮次不符 {path}')
    _require(native['class_ids_with_gt'] == [0, 1, 2], f'有真值类别集合不符 {path}')
    records = native['classes']
    _require(len(records) == len(CLASS_NAMES), f'类别记录不完整 {path}')
    by_class = []
    for i, record in enumerate(records):
        n = GT_COUNTS[i]
        _require(record['class_id'] == i and record['name'] == CLASS_NAMES[i] and record['gt'] == n
                 and record['valid'] is bool(n), f'类别身份、真值分母或有效性不符 {path}')
        values = {k: record[k] for k in ('precision', 'recall', 'f1', 'ap50', 'ap50_95')}
        if n:
            _require(all(isinstance(v, (int, float)) and not isinstance(v, bool) and 0 <= v <= 1
                         for v in values.values()), f'分类指标超出范围 {path}')
            by_class.append(dict(class_id=i, class_name=CLASS_NAMES[i], gt=n, **values))
        else:
            _require(all(v is None for v in values.values()), f'零真值类别带有数值指标 {path}')
    metrics = {k: native['native_metrics'][key] for k, key in NATIVE_KEYS.items()}
    for k, class_key in (('precision','precision'), ('recall','recall'), ('map50','ap50'), ('map50_95','ap50_95')):
        _require(math.isclose(metrics[k], mean(c[class_key] for c in by_class), abs_tol=1e-12, rel_tol=0),
                 f'总体 {k} 与有真值类别均值不符 {path}')
    return metrics, by_class


def _read_run(record, runs_root):
    model, seed, run_id = record['model'], record['seed'], record['run_id']
    suffix = (run_id, model, f'seed_{seed}', '训练')
    _require(PureWindowsPath(record['training']).parts[-4:] == suffix and Path(run_id).name == run_id,
             f'封存训练路径与模型身份不符 {run_id}')
    training = runs_root.joinpath(*suffix)
    epochs = record['epochs']
    selected = record['selected_epoch']
    fixed = model.endswith('x') and (model != 'YOLO26x' or seed == 43)
    group = '五轮固定预算' if fixed else '原长程配方'
    batch = 32 if model.endswith('n') else (1 if model == 'YOLO26x' else 4)
    budget = dict(maximum=5, minimum=5, patience=5) if fixed else dict(maximum=300, minimum=15, patience=10)
    _require(record['status'] == '已复核' and record['group'] == group and record['batch'] == batch
             and record['budget'] == budget and budget['minimum'] <= epochs <= budget['maximum']
             and record['stop'] == ('maximum_epochs' if fixed else 'early_stopping'), f'冻结预算或资源组不符 {run_id}')
    _require(1 <= selected <= epochs and len(record['epoch_raw_sha256']) == epochs
             and record['exposures'] == epochs * 17003, f'轮次或训练曝光分母不符 {run_id}')
    common = dict(model=model, seed=seed, run_id=run_id, group=group, batch=batch)
    time_path = training/'逐轮耗时.jsonl'
    time_sha = record['time_source_sha256']
    timing = [json.loads(line) for line in _contents(time_path, time_sha).splitlines()]
    _require(len(timing) == epochs and len(record['epoch_seconds']) == epochs, f'逐轮计时数量不符 {run_id}')
    epoch_rows = []
    raw_dir = training/'逐轮验证原值'
    for epoch, (timer, sha, sealed_seconds) in enumerate(zip(timing, record['epoch_raw_sha256'], record['epoch_seconds']), 1):
        path = raw_dir/f'第{epoch:04d}轮.json'
        values, _ = _native(path, sha, 'epoch', epoch)
        seconds = timer['seconds_including_validation_and_save']
        _require(timer['epoch'] == epoch and timer['source'] == 'native_epoch_wall_clock_including_validation_and_checkpoints'
                 and math.isfinite(seconds) and seconds == sealed_seconds and seconds > 0, f'逐轮计时不符 {run_id}/{epoch}')
        epoch_rows.append(dict(**common, epoch=epoch, seconds=seconds, **values, source=str(path), source_sha256=sha,
                               time_source=str(time_path), time_source_sha256=time_sha))
    total = sum(r['seconds'] for r in epoch_rows)
    _require(math.isclose(total, record['seconds_including_validation_and_save'], abs_tol=1e-8, rel_tol=0),
             f'逐轮用时与封存总计不同 {run_id}')
    best_path = raw_dir/'最佳权重验证.json'
    best_sha = record['final_best_validation_sha256']
    # 文件中的 epoch 是执行收尾验证时的最后一轮。权重所属轮次由独立的 selected_epoch 指定。
    best, categories = _native(best_path, best_sha, 'best_checkpoint', epochs)
    chosen = epoch_rows[selected - 1]
    last = epoch_rows[-1]
    for data, saved in ((best,'final_best_pt_validation'), (chosen,'selected_epoch_metrics'), (last,'last_epoch_metrics')):
        _require({'mAP50': data['map50'], 'mAP50_95': data['map50_95']} == record[saved],
                 f'{saved} 与封存汇总不同 {run_id}')
    run = dict(**common, epochs=epochs, selected_epoch=selected, max_epochs=budget['maximum'], min_epochs=budget['minimum'],
               patience=budget['patience'], stop=record['stop'], exposures=record['exposures'], updates=record['updates'],
               total_seconds=total, epoch_seconds_mean=total / epochs,
               best_precision=best['precision'], best_recall=best['recall'], best_map50=best['map50'], best_map50_95=best['map50_95'],
               selected_map50=chosen['map50'], selected_map50_95=chosen['map50_95'], last_map50=last['map50'], last_map50_95=last['map50_95'],
               source=str(best_path), source_sha256=best_sha, selected_source=chosen['source'], selected_source_sha256=chosen['source_sha256'],
               last_source=last['source'], last_source_sha256=last['source_sha256'], time_source=str(time_path), time_source_sha256=time_sha,
               recipe_sha256=record['recipe_sha256'], best_sha256=record['best_sha256'], last_sha256=record['last_sha256'])
    classes = [dict(**common, **r, selected_epoch=selected, source=str(best_path), source_sha256=best_sha) for r in categories]
    return run, epoch_rows, classes


def load_comparison(summary_path, runs_root=None):
    """返回 runs、epochs、classes 及指标来源。runs_root 可显式指向迁移后的 02_运行产物。"""
    summary_path = Path(summary_path).absolute()
    report = json.loads(_contents(summary_path, SUMMARY_SHA256))
    _require(report['reviewed'] == report['total'] == 18 and report['queue_status'] == 'completed'
             and not report['queue_error'], '十八项训练尚未全部签收')
    _require(report['denominators'] == IMAGE_COUNTS and report['ground_truth_by_class'] == {str(i): v for i, v in enumerate(GT_COUNTS)},
             '训练或验证集分母不符')
    expected = [(model, seed) for model in MODELS for seed in SEEDS]
    indexed = {(row['model'], row['seed']): row for row in report['runs']}
    _require(len(report['runs']) == len(indexed) == len(expected) and set(indexed) == set(expected),
             '模型与 seed 组合不全或重复')
    runs_root = Path(runs_root).absolute() if runs_root is not None else summary_path.parents[3]/'02_运行产物'
    runs, epochs, classes = [], [], []
    for key in expected:
        run, records, categories = _read_run(indexed[key], runs_root)
        run.update(summary_source=str(summary_path), summary_source_sha256=SUMMARY_SHA256)
        runs.append(run)
        epochs.extend(records)
        classes.extend(categories)
    _require(len(epochs) == 220 and len(classes) == 54 and sum(r['exposures'] for r in runs) == 3740660
             and sum(r['updates'] for r in runs) == 804702, '十八项累计轮数、曝光或实际更新分母不符')
    for group in report['groups']:
        rows = [r for r in runs if r['group'] == group['group'] and r['batch'] == group['batch'] and r['model'].endswith(group['scale'])]
        _require(len(rows) == group['reviewed'] == group['planned'] and len({r['recipe_sha256'] for r in rows}) == 1
                 and all(sum(r[k] for r in rows) == group[k] for k in ('epochs','exposures','updates'))
                 and math.isclose(sum(r['total_seconds'] for r in rows), group['epoch_seconds'], abs_tol=1e-7, rel_tol=0),
                 '按配方分组与封存分母不符')
    return dict(runs=runs, epochs=epochs, classes=classes, groups=report['groups'], denominators=dict(IMAGE_COUNTS),
                ground_truth_by_class=dict(zip(CLASS_NAMES, GT_COUNTS)), summary_source=str(summary_path), summary_sha256=SUMMARY_SHA256)
