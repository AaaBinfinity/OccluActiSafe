"""N17 专项三 seed 训练。仅用原 train 内预登记的拟合帧与开发帧。"""
import argparse
from collections import Counter
import gc
import hashlib
import json
from pathlib import Path

import yaml

from .detector_data import load_config
from .detector_local import (FAST_OPTIONS, audit_local_training, build_local_config, check_settings,
                             digest, isolated_preflight, local_options)
from .detector_models import ASSETS
from .detector_portable import INDEX_SHA, stage_snapshot
from .detector_server import execute_worker, execution_lock
from .run_store import now, read_json, sha256, write_json


SEEDS = (17, 29, 43)
BATCHES = {'YOLO11n': 16, 'YOLO26x': 1}
ROUND = 'n17_research_20261205/round01_yolo11n'
IMAGE_SIZE = 1280
SPLIT_SHA256 = 'ce200181cb97ca1ee209580d3d3eaa67ed313b39a90edce8b58cb39c6dc77ed6'


def choose_rows(split, rows):
    fit, dev = split['train_keys'], split['dev_keys']
    for group in (fit, dev):
        if not isinstance(group, list) or not group or not all(isinstance(k, str) for k in group):
            raise ValueError('专项训练/开发键须为非空字符串列表')
    ordered = fit + dev
    wanted = set(ordered)
    if len(wanted) != len(ordered):
        raise ValueError('专项训练与开发帧存在重复')
    indexed = {r['key']: r for r in rows if r['key'] in wanted and r['role'] == 'train'}
    if set(indexed) != wanted:
        raise ValueError('专项输入含原train以外或不存在的帧')
    train, val = ([indexed[k] for k in group] for group in (fit, dev))
    domains = Counter(r['domain'] for r in train)
    if set(domains) != {'SPD', 'CARLA'} or not 0 < domains['SPD'] <= 3072 or domains['CARLA'] != 300:
        raise ValueError('专项训练曝光上限为 3072 张 SPD 和 300 张 CARLA')
    if any(r['domain'] != 'SPD' for r in val):
        raise ValueError('开发验证只接受预登记的真实 SPD 帧')
    def episodes(group):
        return {(r['domain'], r['namespace']['episode_id']) for r in group}
    if episodes(train) & episodes(val) or {r['image_sha256'] for r in train} & {r['image_sha256'] for r in val}:
        raise ValueError('训练与开发存在 episode 或图像内容泄漏')
    return train + val, frozenset(dev)


def make_config(opts, env, snapshot, directory, split_sha):
    cfg = build_local_config(opts, env, snapshot, directory)
    cfg['training']['imgsz'] = IMAGE_SIZE
    cfg['evaluation']['imgsz'] = IMAGE_SIZE
    profile = cfg['local_profile']
    profile['verified_image_size'] = IMAGE_SIZE
    profile['research_split_sha256'] = split_sha
    profile['recipe_sha256'] = digest({'base': profile['recipe_sha256'], 'imgsz': IMAGE_SIZE,
                                      'model': opts['MODEL'], 'split_sha256': split_sha})
    cfg['_local_gpu_uuid'] = env['gpu']['uuid']
    return cfg


def audit_run(directory, split_sha, model, seed):
    record = read_json(directory/'专项训练任务.json')
    frozen = directory/'冻结配置.yaml'
    if (record['split_sha256'], record['model'], record['seed'], record['config_sha256']) != (
            split_sha, model, seed, sha256(frozen)):
        raise ValueError('任务身份与冻结配置不一致')
    cfg = load_config(frozen)
    parent = directory/model/f'seed_{seed}'
    training = parent/'训练'
    audit = audit_local_training(cfg, training)
    state = read_json(parent/'训练状态.json')
    args = yaml.safe_load((training/'运行选项.yaml').read_text(encoding='utf-8'))
    if (state['status'] != 'completed' or state['initial_weight_sha256'] != ASSETS[record['weight_name']]
            or state['seed'] != seed or state['family'] != model or args['imgsz'] != IMAGE_SIZE
            or state['class_transfer_check']['status'] != 'passed' or args['resume']
            or not state['amp_actual'] or audit['actual_epochs'] != 5
            or audit['train_frames_per_epoch'] != record['train_frames']):
        raise ValueError('专项训练实测轮数、官方初始化或实际训练配方错误')
    for name in ['最佳权重验证.json'] + [f'第{ep:04d}轮.json' for ep in range(1, 6)]:
        raw = read_json(training/'逐轮验证原值'/name)
        if raw['input_long_side'] != IMAGE_SIZE or sum(raw['padded_tensor_shapes'].values()) != record['dev_frames']:
            raise ValueError(f'原生开发验证输入与冻结尺寸或分母不符 {name}')
    if {f.name for f in (training/'weights').iterdir()} != {'last.pt', 'best.pt'}:
        raise ValueError('专项权重目录须只有 last.pt 和 best.pt')
    return audit


def settings(model, seed):
    return local_options(FAST_OPTIONS, {'MODEL': model, 'SEED': seed, 'ACTION': 'train',
        'MAX_EPOCHS': 5, 'MIN_EPOCHS': 5, 'PATIENCE': 5, 'BATCH': BATCHES[model], 'LR0': .001,
        'AMP': True, 'WORKERS': 2, 'PREFETCH_FACTOR': 1, 'VALIDATION_WORKERS': 0, 'VALIDATION_BATCH': 4,
        'CPU_THREADS': 4, 'DEVICE': 0, 'PAUSE_AFTER_EPOCH': None, 'RESUME_RUN': ''})


def run(action, model, seed, split_file, split_sha, run_root):
    opts = settings(model, seed)
    run_root = Path(run_root).resolve()
    if not run_root.is_relative_to((opts['OUTPUT_ROOT']/'02_运行产物').resolve()):
        raise ValueError('专项输出须位于本节点 02_运行产物')
    raw_split = Path(split_file).read_bytes()
    actual_sha = hashlib.sha256(raw_split).hexdigest()
    if actual_sha != split_sha:
        raise ValueError('外部冻结的划分 SHA-256 与实物不同')
    directory = run_root/f'seed_{seed}'
    with execution_lock(opts['OUTPUT_ROOT']/'.gpu_0.lock'):
        if action == 'audit' or directory.exists():
            if read_json(directory/'专项训练任务.json')['status'] != 'completed':
                raise ValueError(f'既有任务未完成，原件保留 {directory}')
            result = audit_run(directory, split_sha, model, seed)
            if result != read_json(directory/'专项训练审计.json'):
                raise ValueError('已完成训练的审计数据改变')
            return directory
        rows, env, precheck = isolated_preflight(check_settings(opts), models=[opts['model']])
        if env['input_verification']['source_index_sha256'] != INDEX_SHA:
            raise ValueError('原始逐帧索引校验失败')
        selected, dev = choose_rows(json.loads(raw_split), rows)
        del rows
        if action == 'check':
            print(f'已核验 {len(selected)-len(dev)} 张训练帧、{len(dev)} 张开发帧与本机 CUDA')
            return precheck
        run_root.mkdir(parents=True, exist_ok=True)
        identity = dict(model=model, batch=BATCHES[model], resolution=IMAGE_SIZE, split_sha256=split_sha,
                        source_fingerprint=env['source']['source_fingerprint_sha256'],
                        seeds=list(SEEDS), gpu_uuid=env['gpu']['uuid'])
        group_file = run_root/'专项配方身份.json'
        if group_file.exists():
            if read_json(group_file) != identity:
                raise ValueError('同一 round 不允许混用模型、GPU、源码或划分')
        else:
            write_json(group_file, identity)
        directory.mkdir(exist_ok=False)
        task_file = directory/'专项训练任务.json'
        task = dict(run_id=run_root.name, model=model, seed=seed, status='preparing', started_at=now(),
                    split_sha256=split_sha, input_index_sha256=INDEX_SHA, weight_name=opts['model']['weights'],
                    train_frames=len(selected)-len(dev), dev_frames=len(dev), environment_report=str(precheck/'服务器预检.json'))
        write_json(task_file, task)
        try:
            snapshot = stage_snapshot(opts['INPUT_ROOT'], selected, directory/'冻结数据元信息', train_dev_keys=dev)
            del selected
            gc.collect()
            cfg = make_config(opts, env, snapshot, directory, split_sha)
            config_file = directory/'冻结配置.yaml'
            config_file.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding='utf-8')
            task.update(status='training', config_sha256=sha256(config_file), recipe_sha256=cfg['local_profile']['recipe_sha256'])
            write_json(task_file, task)
            params = directory/'任务参数.json'
            write_json(params, dict(kind='train', family=model, seed=seed, config=str(config_file), attempt=str(directory),
                                    training_directory=str(directory/model/f'seed_{seed}'), expected_gpu_uuid=env['gpu']['uuid'],
                                    worker_cuda_visible_devices=env['worker_cuda_visible_devices']))
            task['worker_returncode'] = execute_worker(params, directory/'控制台.txt')
            if task['worker_returncode'] != 0:
                raise RuntimeError(f'专项训练失败，见 {directory}/控制台.txt')
            audit = audit_run(directory, split_sha, model, seed)
            write_json(directory/'专项训练审计.json', audit)
            task.update(status='completed', finished_at=now(), weights=audit['weights'])
        except BaseException as exc:
            task.update(status='failed', finished_at=now(), error=repr(exc))
            raise
        finally:
            write_json(task_file, task)
    return directory


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--action', choices=('check', 'train', 'audit'), default='check')
    parser.add_argument('--model', choices=BATCHES, default='YOLO11n')
    parser.add_argument('--seed', type=int, choices=SEEDS, default=17)
    parser.add_argument('--batch', type=int, help='可显式核对该型号冻结批量')
    parser.add_argument('--run-root', type=Path)
    parser.add_argument('--split', type=Path)
    parser.add_argument('--split-sha256', help='已登记的训练/开发划分 SHA-256')
    args = parser.parse_args(argv)
    if args.batch is not None and args.batch != BATCHES[args.model]:
        parser.error(f'{args.model} 冻结批量为 {BATCHES[args.model]}')
    node = settings(args.model, args.seed)['OUTPUT_ROOT']
    split = args.split or node/'02_运行产物/n17_research_20261205/partition/split.json'
    if args.model != 'YOLO11n' and not args.run_root:
        parser.error('换型号须指定独立 --run-root')
    sha = args.split_sha256 or SPLIT_SHA256
    print(run(args.action, args.model, args.seed, split, sha, args.run_root or node/'02_运行产物'/ROUND))
