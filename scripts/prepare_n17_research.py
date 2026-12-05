"""按原训练路口冻结 N17 专项划分。在 IDE 直接运行可预览，传 --apply 原子发布。"""
import argparse
from collections import Counter, defaultdict, deque
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys
import tempfile
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))
from occluactisafe.experiments.detector_portable import INDEX_SHA
from occluactisafe.experiments.run_store import now
from plot_n17_model_comparison import publish_directory

PREFIX = 'OccluActiSafe/N17/research-v2/'
SITES = ('yizhuang06', 'yizhuang09', 'yizhuang10', 'yizhuang13')
STRATA = ('small_pedestrian', 'other_pedestrian', 'no_pedestrian')
QUOTAS = (768, 768, 1536)
WORK = Path('02_运行产物/n17_research_20261205/partition')
SUBSET = 'N17-research-v2'


def rank(kind, key):
    return hashlib.sha256((PREFIX + kind + '/' + key).encode('utf-8')).hexdigest()


def encode(data):
    return (json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True) + '\n').encode('utf-8')


def round_robin(rows):
    """同层先按物理序列及相机分组，每轮每个未耗尽组各取一帧。"""
    groups = defaultdict(list)
    for r in rows:
        groups[(r['episode'], r['camera'])].append(r)
    queues = deque()
    for group in sorted(groups, key=lambda x: (rank('group', '/'.join(x)), x)):
        queues.append(deque(sorted(groups[group], key=lambda r: (rank('frame', r['key']), r['key']))))
    ordered = []
    while queues:
        queue = queues.popleft()
        ordered.append(queue.popleft())
        if queue:
            queues.append(queue)
    return ordered


def annotate(row, frame):
    labels = Counter()
    small = False
    for gt in row['gt']:
        name = gt['class_id']
        labels[name] += 1
        if name == 'pedestrian':
            x1, y1, x2, y2 = gt['xyxy']
            small |= max(x2 - x1, y2 - y1) <= 32
    frame['gt'] = labels
    frame['stratum'] = STRATA[0] if small else STRATA[1] if labels['pedestrian'] else STRATA[2]


def denominators(rows):
    result = {}
    for domain in sorted({r['domain'] for r in rows}):
        group = [r for r in rows if r['domain'] == domain]
        counts = Counter()
        for r in group:
            counts.update(r['gt'])
        result[domain] = dict(frames=len(group), empty=sum(not r['gt'] for r in group), gt=dict(counts))
    return result


def partition(rows, quotas=QUOTAS):
    if len(quotas) != len(STRATA) or any(type(n) is not int or n < 0 for n in quotas):
        raise ValueError('三类 SPD 帧的配额必须为非负整数')
    confirm_site = min(SITES, key=lambda site: rank('site', site))
    assert confirm_site == 'yizhuang10'
    spd = defaultdict(list)
    carla, confirm = [], []
    keys = set()
    original = Counter()
    excluded_hashes = set()
    for r in rows:
        role, domain, key = r['role'], r['domain'], r['key']
        if role not in ('train', 'model_val') or domain not in ('SPD', 'CARLA') or key in keys:
            raise ValueError('源索引存在非授权角色、未知域或重复帧键')
        keys.add(key)
        original[f'{domain}:{role}'] += 1
        if role == 'model_val':
            excluded_hashes.add(r['image_sha256'])
            continue
        episode = r['namespace']['episode_id']
        frame = dict(key=key, domain=domain, episode=episode, camera=r['camera_side'], sha=r['image_sha256'])
        site = episode.split('-', 1)[0]
        if domain == 'SPD' and site not in SITES:
            raise ValueError(f'原 SPD train 路口与冻结协议不同 {site}')
        if domain == 'SPD' and site == confirm_site:
            confirm.append(frame)
            continue  # 确认帧仅读身份，原索引中的 gt 不取值。
        annotate(r, frame)
        if domain == 'SPD':
            spd[site].append(frame)
        else:
            carla.append(frame)
    if set(spd) != set(SITES) - {confirm_site} or not carla or not confirm:
        raise ValueError('专项所需路口或 CARLA 训练帧为空')
    samples, dev, sites = [], [], {}
    for site, frames in sorted(spd.items()):
        episodes = sorted({r['episode'] for r in frames}, key=lambda e: (rank('dev', e), e))
        dev_episodes = set(episodes[:(len(episodes) + 4) // 5])
        fit_episodes = set(episodes) - dev_episodes
        if not fit_episodes:
            raise ValueError(f'{site} 缺少用于拟合的独立序列')
        sites[site] = dict(fit_episodes=sorted(fit_episodes), dev_episodes=sorted(dev_episodes))
        for r in frames:
            (dev if r['episode'] in dev_episodes else samples).append(r)
    buckets = [round_robin(r for r in samples if r['stratum'] == s) for s in STRATA]
    sizes = [min(q, len(b)) for q, b in zip(quotas, buckets)]
    missing = sum(quotas) - sum(sizes)
    for i, bucket in enumerate(buckets):
        extra = min(missing, len(bucket) - sizes[i])
        sizes[i] += extra
        missing -= extra
    fit = carla + [r for bucket, size in zip(buckets, sizes) for r in bucket[:size]]
    def ordered_keys(group):
        return sorted(r['key'] for r in group)
    # 将未选的拟合候选也纳入泄漏检查，以免抽样暂时隐藏路口或开发序列泄漏。
    sha_groups = [excluded_hashes] + [{r['sha'] for r in group} for group in (samples + carla, dev, confirm)]
    for i, hashes in enumerate(sha_groups):
        for other in sha_groups[i+1:]:
            if hashes & other:
                raise ValueError('原 model_val、拟合、开发、确认分区间有重复图像 SHA-256')
    common = dict(protocol=SUBSET, source_index_sha256=INDEX_SHA, confirmation_site=confirm_site)
    confirmation = dict(**common, confirm_keys=ordered_keys(confirm))
    strata = {s: dict(quota=q, available=len(b), selected=n, unselected=len(b)-n)
              for s, q, b, n in zip(STRATA, quotas, buckets, sizes)}
    split = dict(**common, confirmation_sha256=hashlib.sha256(encode(confirmation)).hexdigest(),
                 train_keys=ordered_keys(fit), dev_keys=ordered_keys(dev), source_counts=dict(original),
                 sites=sites, train_strata=strata, train_denominators=denominators(fit),
                 dev_denominators=denominators(dev), confirmation_frames=len(confirm),
                 confirmation_episodes=sorted({r['episode'] for r in confirm}),
                 spd_fit_unselected=len(samples) - sum(sizes), cross_partition_duplicate_sha256=0,
                 confirmation_gt_scored=False, source_media_opened=0)
    return {'split.json': encode(split), 'confirmation.json': encode(confirmation)}


def frozen_partition(index):
    # 顺序读取已封存的混合索引。二进制路径和哈希固定，不访问图片、标签文件或测试数据。
    digest = hashlib.sha256()
    with index.open('rb') as stream:
        def records():
            for line in stream:
                digest.update(line)
                yield json.loads(line)
        payloads = partition(records())
    if digest.hexdigest() != INDEX_SHA:
        raise ValueError(f'冻结源索引 SHA-256 不符 {digest.hexdigest()}')
    counts = json.loads(payloads['split.json'])['source_counts']
    if counts != {'SPD:train': 16703, 'SPD:model_val': 2885, 'CARLA:train': 300, 'CARLA:model_val': 300}:
        raise ValueError('冻结输入的域和角色分母不一致')
    return payloads


def verify_existing(output, payloads):
    if set(p.name for p in output.iterdir()) != set(payloads):
        raise ValueError(f'已有划分目录内容不符 {output}')
    for name, content in payloads.items():
        path = output / name
        if path.is_symlink() or not path.is_file() or path.read_bytes() != content:
            raise ValueError(f'已有划分文件与复算不符 {path}')


def prepare(index, output, apply=False):
    try:
        payloads = frozen_partition(index)
        if os.path.lexists(output):
            verify_existing(output, payloads)
        elif apply:
            output.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=output.parent, prefix='.partition-') as tmp:
                staging = Path(tmp) / '待发布'
                staging.mkdir()
                for name, content in payloads.items():
                    (staging / name).write_bytes(content)
                verify_existing(staging, payloads)
                try:
                    publish_directory(staging, output)
                except FileExistsError:
                    verify_existing(output, payloads)
        split = json.loads(payloads['split.json'])
        return dict(status='verified' if output.exists() else 'preview', output=str(output),
                    train=len(split['train_keys']), dev=len(split['dev_keys']), confirm=split['confirmation_frames'],
                    sha256={k: hashlib.sha256(v).hexdigest() for k, v in payloads.items()})
    except Exception as exc:
        if apply:
            output.parent.mkdir(parents=True, exist_ok=True)
            failure = output.parent / f'划分失败_{uuid4().hex}.json'
            with failure.open('xb') as f:
                f.write(encode(dict(time=now(), error=repr(exc), source=str(index), output=str(output))))
        raise


def main(argv=None):
    opts = runpy.run_path(str(ROOT / 'configs/experiments/n17_local_fast.py'))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--index', type=Path, default=Path(opts['INPUT_ROOT']) / 'data/逐帧数据索引.jsonl')
    parser.add_argument('--output', type=Path, default=Path(opts['OUTPUT_ROOT']) / WORK)
    parser.add_argument('--apply', action='store_true', help='发布预先核实的划分；已有结果只读复核')
    args = parser.parse_args(argv)
    result = prepare(ROOT / args.index, ROOT / args.output, args.apply)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
