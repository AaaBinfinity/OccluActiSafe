"""N17 V3 在原训练路口按整段录制划分，两视角共用同一角色。"""
from collections import Counter, defaultdict, deque
import hashlib
import json

from .detector_portable import INDEX_SHA


SALT = 'n17-v3-site-episode-v1'
SITES = ('yizhuang06', 'yizhuang09', 'yizhuang10', 'yizhuang13')
CAMERAS = {'SPD': {'vehicle-side', 'infrastructure-side'}, 'CARLA': {'vehicle', 'roadside'}}
LAYERS = ('small_pedestrian', 'other_pedestrian', 'no_pedestrian')
QUOTAS = (1280, 1280, 2560)
SOURCE_COUNTS = {'SPD:train': 16703, 'SPD:model_val': 2885, 'CARLA:train': 300, 'CARLA:model_val': 300}


def encode(value):
    return (json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + '\n').encode('utf-8')


def rank(key):
    return hashlib.sha256((SALT + '/' + key).encode('utf-8')).hexdigest(), key


def allocate_episodes(site_episodes):
    if set(site_episodes) != set(SITES):
        raise ValueError('原训练路口集合不符')
    sites = {}
    roles = {}
    for site in SITES:
        episodes = sorted(site_episodes[site], key=rank)
        n = (len(episodes) + 4) // 5
        if len(episodes) - 2 * n < 2:
            raise ValueError(f'路口 {site} 剩余拟合序列不足两组')
        sites[site] = dict(confirm_episodes=episodes[:n], dev_episodes=episodes[n:2*n], fit_episodes=episodes[2*n:])
        for role in ('confirm', 'dev', 'fit'):
            roles.update(dict.fromkeys(sites[site][role + '_episodes'], role))
    return sites, roles


def interleave(groups, kind):
    """按固定哈希排队，每轮从各非空组中取一张。"""
    queue = deque(iter(groups[k]) for k in sorted(groups, key=lambda k: rank(kind + '/' + k)))
    while queue:
        group = queue.popleft()
        frame = next(group, None)
        if frame is not None:
            yield frame
            queue.append(group)


def ordered_layer(keys, metadata):
    buckets = defaultdict(lambda: defaultdict(list))
    for key in keys:
        site, episode, camera = metadata[key]
        buckets[site + '/' + camera][episode].append(key)
    streams = {}
    for site_camera, groups in buckets.items():
        sorted_groups = {e: sorted(rows, key=lambda k: rank('frame/' + k)) for e, rows in groups.items()}
        streams[site_camera] = interleave(sorted_groups, 'episode/' + site_camera)
    return list(interleave(streams, 'site-camera'))


def stratum(annotations):
    pedestrian = False
    for gt in annotations:
        if gt['class_id'] == 'pedestrian':
            pedestrian = True
            x1, y1, x2, y2 = gt['xyxy']
            if max(x2 - x1, y2 - y1) <= 32:
                return LAYERS[0]
    return LAYERS[1] if pedestrian else LAYERS[2]


def partition(records, quotas=QUOTAS):
    """records() 可重复按行读取索引。确认、开发及原验证行仅访问身份字段。"""
    if len(quotas) != 3 or any(type(n) is not int or n < 0 for n in quotas):
        raise ValueError('各层配额必须为非负整数')
    counts = Counter()
    frames, shas = {}, {}
    excluded, carla = set(), set()
    site_episodes = defaultdict(set)
    cameras = defaultdict(set)
    excluded_episodes, train_episodes = set(), set()
    for r in records():
        role, domain, key = r['role'], r['domain'], r['key']
        if domain not in CAMERAS or role not in ('train', 'model_val') or key in shas:
            raise ValueError('遇到非授权角色、未知域或重复帧键')
        episode, camera = r['namespace']['episode_id'], r['camera_side']
        if not episode or camera not in CAMERAS[domain]:
            raise ValueError(f'无有效序列或视角 {key}')
        shas[key] = r['image_sha256']
        counts[f'{domain}:{role}'] += 1
        if role == 'model_val':
            excluded.add(key)
            excluded_episodes.add((domain, episode))
            continue
        train_episodes.add((domain, episode))
        if domain == 'CARLA':
            carla.add(key)
            continue
        site = episode.split('-', 1)[0]
        site_episodes[site].add(episode)
        cameras[episode].add(camera)
        frames[key] = site, episode, camera
    if excluded_episodes & train_episodes or not carla:
        raise ValueError('原 train/model_val 序列交叉或缺少 CARLA 训练帧')
    if any(sides != CAMERAS['SPD'] for sides in cameras.values()):
        raise ValueError('SPD 物理序列缺少车端或路侧视角')
    sites, episode_roles = allocate_episodes(site_episodes)
    grouped = {'dev': set(), 'confirm': set(), 'fit': set()}
    coverage = {site: defaultdict(Counter) for site in SITES}
    for key, (site, e, camera) in frames.items():
        role = episode_roles[e]
        grouped[role].add(key)
        coverage[site][role][camera] += 1
    seen = set()
    for keys in (grouped['fit'] | carla, grouped['dev'], grouped['confirm'], excluded):
        hashes = {shas[k] for k in keys}
        if seen & hashes:
            raise ValueError('原验证、拟合候选、开发、确认之间出现重复图像 SHA-256')
        seen.update(hashes)

    layers = {name: [] for name in LAYERS}
    fit_gt = {}
    for row in records():
        key = row['key']
        if key in grouped['fit'] or key in carla:
            gt = row['gt']
            fit_gt[key] = Counter(v['class_id'] for v in gt)
            if key in grouped['fit']:
                layers[stratum(gt)].append(key)
    if set(fit_gt) != grouped['fit'] | carla:
        raise ValueError('两次读取的拟合候选不一致')
    targets = [min(q, len(layers[k])) for k, q in zip(LAYERS, quotas)]
    missing = sum(quotas) - sum(targets)
    selected, strata = set(), {}
    for i, layer in enumerate(LAYERS):
        rows = ordered_layer(layers[layer], frames)
        n = targets[i] + min(missing, len(rows) - targets[i])
        missing -= n - targets[i]
        selected.update(rows[:n])
        strata[layer] = dict(quota=quotas[i], available=len(rows), selected=n, unselected=len(rows)-n)
    for key in selected:
        site, _, camera = frames[key]
        coverage[site]['selected'][camera] += 1
    denominators = {}
    for domain, keys in (('SPD', selected), ('CARLA', carla)):
        total = Counter()
        for k in keys:
            total.update(fit_gt[k])
        denominators[domain] = dict(frames=len(keys), empty=sum(not fit_gt[k] for k in keys), gt=dict(total))
    common = dict(protocol='N17-research-v3-site-episodes', salt=SALT, source_index_sha256=INDEX_SHA)
    confirmation = encode(dict(**common, confirm_keys=sorted(grouped['confirm'])))
    split = dict(**common, confirmation_sha256=hashlib.sha256(confirmation).hexdigest(), sites=sites,
                 train_keys=sorted(selected | carla), dev_keys=sorted(grouped['dev']),
                 fit_unselected_keys=sorted(grouped['fit'] - selected), source_counts=dict(counts),
                 train_denominators=denominators, train_strata=strata, site_camera_frame_counts=coverage,
                 confirmation_frames=len(grouped['confirm']), confirmation_gt_scored=False,
                 development_gt_read_during_partition=False, source_media_opened=0,
                 cross_partition_duplicate_sha256=0, cross_partition_episode_overlap=0,
                 interpretation='已知路口的冷启动跨序列复核；这些路口的部分历史评分已见。')
    return {'split.json': encode(split), 'confirmation.json': confirmation}


def frozen_partition(index):
    def records():
        digest = hashlib.sha256()
        with index.open('rb') as stream:
            for raw in stream:
                digest.update(raw)
                yield json.loads(raw)
        if digest.hexdigest() != INDEX_SHA:
            raise ValueError(f'原冻结索引 SHA-256 不一致 {digest.hexdigest()}')
    result = partition(records)
    if json.loads(result['split.json'])['source_counts'] != SOURCE_COUNTS:
        raise ValueError('原冻结索引域和角色分母不一致')
    return result
