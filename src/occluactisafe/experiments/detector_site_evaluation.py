"""N17 V3 已知路口新通行序列评测。默认只读，开发同一用途三 seed 均通过才释放确认。"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import runpy

from occluactisafe.common.config import PROJECT_ROOT
from occluactisafe.perception.nms_backend import locked_nms_backend
from . import detector_research_evaluation as ev
from .detector_site_scoring import SCOPES, score_arm, score_stage, score_study
from .run_store import read_json, sha256


STUDY = 'n17_site_20261205'
ROUND = 'round01_yolov8x'
MODEL = 'YOLOv8x'
SPLIT = 'c54497f364789bfa5140deb0ca404d54b316ac64e92f551a5c7239cb40fa9d03'
CONFIRMATION = 'e1fb2cab17be0d1f3b9abfc569844ea89b84502b3f87bcd4262583c254fb02b0'
COUNTS = {p: {'SPD': n, 'CARLA': 300} for p, n in (('dev',4275), ('confirm',4121), ('v1',2885))}
ARMS = tuple(f'seed_{s}' for s in ev.SEEDS)
SITES = {'yizhuang06', 'yizhuang09', 'yizhuang10', 'yizhuang13'}
require = ev.require


def protocol(phase):
    require(phase in COUNTS, '未知评分阶段')
    return dict(imgsz=960 if phase=='v1' else 1280, confidence_keep=.01, confidence_operating=.25,
                match_iou=.50, nms_iou=.70, max_det=300, batch=1, half=False, warmup_frames=20,
                nms_backend='original' if phase=='v1' else 'torchvision')


def algorithm_sha():
    """冻结影响输入、推理、匹配、评分和选择的本地代码，逐臂另存全仓被测指纹。"""
    root = Path(__file__).resolve().parents[1]
    files = list((root/'perception').rglob('*.py')) + list((root/'evaluation').rglob('*.py'))
    names = ('detector_site_evaluation', 'detector_site_scoring', 'detector_site_partition',
             'detector_evaluation', 'detector_research_evaluation', 'detector_data', 'detector_models',
             'resolution_trial', 'selection')
    files.extend(root/'experiments'/f'{name}.py' for name in names)
    identities = {p.relative_to(root).as_posix():sha256(p) for p in files}
    return hashlib.sha256(json.dumps(identities, sort_keys=True).encode()).hexdigest()


def select_rows(records, split, confirmation, phase):
    require(phase in COUNTS and set(split['sites']) == SITES, '阶段或路口集合无效')
    groups = {name:ev.ids(doc, field) for name,doc,field in (
        ('fit',split,'train_keys'), ('unused',split,'fit_unselected_keys'),
        ('dev',split,'dev_keys'), ('confirm',confirmation,'confirm_keys'))}
    episode_role = {}
    for site, sets in split['sites'].items():
        for role in ('fit','dev','confirm'):
            for episode in sets[role+'_episodes']:
                require(episode.startswith(site+'-') and episode not in episode_role, '物理序列的路口或角色冲突')
                episode_role[episode] = role
    assigned = {k: role for role, keys in groups.items() for k in keys}
    require(len(assigned) == sum(map(len, groups.values())), '角色间存在重复键')
    found, seen_episodes, hashes, chosen = set(), set(), {}, []
    for row in records:
        key, original, domain = row['key'], row['role'], row['domain']
        require(key not in found and original in ('train','model_val') and domain in ('SPD','CARLA'),
                '评测索引帧键重复、含项目测试角色或未知域')
        found.add(key)
        role = assigned.get(key)
        if original == 'model_val':
            require(role is None, '原验证帧不能混入专项划分')
            partition = 'old_validation'
        elif domain == 'CARLA':
            require(role == 'fit', '原 CARLA train 必须全量用于训练')
            partition = 'fit'
        else:
            episode = row['namespace']['episode_id']
            partition = 'fit' if role=='unused' else role
            require(partition is not None and episode_role.get(episode) == partition, 'SPD 帧与整序列角色不符')
            seen_episodes.add(episode)
        image_hash = row['image_sha256']
        require(hashes.setdefault(image_hash, partition) == partition, '不同分区有相同媒体 SHA')
        include = original=='model_val' if phase=='v1' else role==phase or (domain=='CARLA' and original=='model_val')
        if include:
            chosen.append(dict(row, original_n15_role=original, role='model_val'))
    require(set(assigned) <= found and set(episode_role)==seen_episodes, '冻结键或物理序列缺失')
    return chosen


def read_confirmed(path, expected):
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == expected, f'冻结身份不符 {path}')
    return json.loads(data)


def training_identity(round_directory, weights, official):
    group_path = round_directory/'专项配方身份.json'
    group = read_json(group_path)
    require(group['model']==MODEL and group['seeds']==list(ev.SEEDS) and group['split_sha256']==SPLIT
            and group['initial_weight_sha256']==official and group['batch']==group['nbs']==2
            and group['epochs']==5 and group['imgsz']==1280 and group['gpu_uuid'], '三 seed 的共同训练身份不符')
    files = {group_path.name:sha256(group_path)}
    for seed in ev.SEEDS:
        directory = round_directory/f'seed_{seed}'
        task = read_json(directory/'专项训练任务.json')
        audit = read_json(directory/'专项训练审计.json')
        state = read_json(directory/MODEL/f'seed_{seed}/训练状态.json')
        require(audit['status']=='passed' and task['weights']==audit['weights']
                and audit['weights']['best_sha256']==weights[f'seed_{seed}']
                and audit['actual_epochs']==5 and audit['image_exposures']==5*5420
                and state['gpu_uuid']==group['gpu_uuid'] and
                state['source_fingerprint_sha256']==task['source_fingerprint_sha256']==group['source_fingerprint'],
                f'seed {seed} 训练审计、硬件或源码身份不匹配')
        for name in ('专项训练任务.json','专项训练审计.json'):
            files[f'seed_{seed}/{name}'] = sha256(directory/name)
    return dict(gpu_uuid=group['gpu_uuid'],source_fingerprint=group['source_fingerprint'],files=files)


def verify_graph(directory, files):
    require(isinstance(files,dict) and files, '缺少证据文件')
    for relative, digest in files.items():
        target = (directory/relative).resolve()
        require(not Path(relative).is_absolute() and target.is_relative_to(directory.resolve())
                and target.is_file() and sha256(target)==digest,
                f'封存文件的路径或 SHA 不符 {relative}')


def check_nms(result, backend, count):
    require(result['backend']==backend and result['postprocess_calls']==count+20
            and type(result['kernel_calls']) is int and 0 < result['kernel_calls'] <= count+20,
            '实际 CUDA NMS 调用数或后端不符')


def run_arm(directory, cfg, model, name, path, digest, count, backend, permit=None):
    proof = directory/(name+'_实际NMS.json')
    native_receipt = directory/(name+'_封存.json')
    require(ev.arm_directory(directory,name)==directory/name, 'V3 禁止替换目录和自动重放')
    require(not (directory/(name+'_NMS中断.json')).exists(), '该臂有中断证据，不能重放')
    if permit is not None:
        ticket, identity = permit
        if ticket.exists():
            require(read_json(ticket)==identity and native_receipt.is_file() and proof.is_file(),
                    '已开启的确认臂证据不完整或身份变化，拒绝再次前向')
        else:
            require(not native_receipt.exists() and not proof.exists() and not (directory/name).exists(),
                    '无一次确认臂票据但已有结果')
            ev.freeze(ticket, identity)
    if native_receipt.exists() or proof.exists():
        require(native_receipt.is_file() and proof.is_file(), '原始评测与 NMS 账未同时封存，拒绝重复前向')
        metric = ev.evaluate_arm(directory,cfg,model,name,path,digest,count)
    else:
        calls = None
        try:
            with locked_nms_backend(backend) as calls:
                metric = ev.evaluate_arm(directory,cfg,model,name,path,digest,count)
            check_nms(calls, backend, count)
            ev.freeze(proof, dict(calls=calls, receipt_sha256=sha256(native_receipt)))
        except BaseException as exc:
            error = directory/(name+'_NMS中断.json')
            if not error.exists():
                ev.freeze(error, dict(error=repr(exc), observed=calls, weight_sha256=digest))
            raise
    measured = read_json(proof)
    check_nms(measured['calls'], backend, count)
    require(measured['receipt_sha256']==sha256(native_receipt) and metric['postprocessing']=='standard_nms'
            and 'operating_point' not in metric, '原始统一阈值或 NMS 证据不符')
    counter_path = directory/(name+'_前向计数.json')
    counter = read_json(counter_path)
    require(counter == metric['forward_budget'] and counter['pending_phase'] is None and
            counter['observed_forward_starts']==dict(warmup=20,model_val=count), '实测前向计数不符')
    inventory = read_json(directory/name/'产物清单.json')
    files = {r['path']:r['sha256'] for r in inventory}
    require(len(files)==len(inventory), '原始产物清单重复')
    verify_graph(directory/name, files)
    return metric


def assemble_stage(directory, phase, scores):
    decision = score_stage(phase, scores['official'], {s:scores[f'seed_{s}'] for s in ev.SEEDS})
    paths = [directory/(name+suffix) for name in scores for suffix in
             ('_实际NMS.json','_前向计数.json','_封存.json','_像素分层.json')]
    return decision, {p.name:sha256(p) for p in paths}


def check_development(directory, hashes, algorithm, official, training):
    summary = read_json(directory/'阶段结果.json')
    require(summary['phase']=='dev' and summary['model']==MODEL and summary['weights']==hashes
            and summary['algorithm_sha256']==algorithm and summary['official_sha256']==official
            and summary['split_sha256']==SPLIT and summary['confirmation_sha256']==CONFIRMATION
            and summary['counts']==COUNTS['dev'] and summary['protocol']==protocol('dev')
            and summary['training_identity']==training,
            '开发身份、算法或权重与确认不匹配')
    verify_graph(directory, summary['artifacts'])
    with (directory/'验证数据元信息/逐帧数据索引.jsonl').open(encoding='utf8') as stream:
        rows = [json.loads(line) for line in stream]
    scores = {}
    for name in ('official', *ARMS):
        receipt = read_json(directory/(name+'_封存.json'))
        verify_graph(directory/name, receipt['files'])
        value = read_json(directory/(name+'_像素分层.json'))
        expected = official if name=='official' else hashes[name]
        require(receipt['weight_sha256']==value['weight_sha256']==expected and
                receipt['files']['逐帧预测跟踪与计时.jsonl']==value['predictions_sha256'], '开发分层与原始预测身份不同')
        metric_path = directory/name/'验证指标.json'
        require(sha256(metric_path)==summary['metrics_sha256'][name] and
                score_arm(rows,directory/name/'逐帧预测跟踪与计时.jsonl',read_json(metric_path))==value,
                '无法从完整开发原值重现三种用途的分类计数')
        scores[name] = value
    decision,_ = assemble_stage(directory,'dev',scores)
    eligible = [s for s in SCOPES if decision['scopes'][s]['eligible']]
    require(summary['score_stage']==decision and summary['qualified_scopes']==eligible
            and summary['eligible'] is bool(eligible) and eligible, '开发同一用途三 seed 未达标或摘要复算不符')
    return summary


def configuration(node, directory, rows, phase):
    cfg = ev.load_config()
    require(cfg['_config_sha256']==ev.BASE, '原始评测配置 SHA 不符')
    p = protocol(phase)
    e = cfg['evaluation']
    e['imgsz'] = p['imgsz']
    require(all(e[k]==p[k] for k in ('imgsz','confidence_keep','confidence_operating','max_det','batch','half','warmup_frames'))
            and e['iou_nms']==p['nms_iou'] and 'operating_protocol' not in cfg, '评分操作点、精度或 NMS 配置不符')
    cfg.update(output_root=str(node),device=0,dataset_snapshot=ev.write_snapshot(directory/'验证数据元信息', rows))
    location = directory/'冻结评测配置.json'
    ev.freeze(location,{k:v for k,v in cfg.items() if not k.startswith('_')})
    cfg['_config_sha256'] = sha256(location)
    return cfg


def run(phase, node=None):
    require(phase in COUNTS, '未知阶段')
    node = (ev.ROOT if node is None else Path(node)).resolve()
    root = node/'02_运行产物'/STUDY
    study = root/ROUND/'evaluation'
    directory = study/phase
    evidence = node/'03_验收证据'/STUDY
    if phase=='confirm':
        require(not (evidence/'为质量优先暂停旧确认监管.json').exists(),
                '旧五轮确认已经暂停，须使用质量选组入口统一释放唯一确认')
    model = next(m for m in ev.expanded_models(['x']) if m['family']==MODEL)
    settings = runpy.run_path(str(PROJECT_ROOT/'configs/experiments/n17_local_fast.py'))
    official = Path(settings['INPUT_ROOT'])/'扩展权重'/model['weights']
    official_sha = ev.ASSETS[model['weights']]
    require(sha256(official)==official_sha, '官方配对权重 SHA 不符')
    split = read_confirmed(root/'partition/split.json', SPLIT)
    confirmation = read_confirmed(root/'partition/confirmation.json', CONFIRMATION)
    require(split['confirmation_sha256']==CONFIRMATION and
            split['source_index_sha256']==confirmation['source_index_sha256']==ev.SOURCE_INDEX,
            '跨序列划分与原输入身份不匹配')
    index = node/'02_运行产物'/ev.RUN/'冻结数据元信息/逐帧数据索引.jsonl'
    require(sha256(index)==ev.INDEX, 'N17 原始帧索引 SHA 不符')
    paths = [study.parent/f'seed_{s}'/MODEL/f'seed_{s}/训练/weights/best.pt' for s in ev.SEEDS]
    hashes = ev.weight_identity(study,model,SPLIT,official_sha,paths,ev.SEEDS)
    training = training_identity(study.parent,hashes,official_sha)
    algorithm = algorithm_sha()
    with ev.execution_lock(node/'.gpu_0.lock'):
        release = dev = None
        if phase=='confirm':
            dev = check_development(study/'dev',hashes,algorithm,official_sha,training)
            ticket = evidence/'跨序列一次确认冻结.json'
            require(ticket.exists() or not directory.exists(), '已有确认目录缺少原始授权票据')
            release = dict(model=MODEL,weights=hashes,official_sha256=official_sha,algorithm_sha256=algorithm,
                           study=str(study),split_sha256=SPLIT,confirmation_sha256=CONFIRMATION,
                           development_sha256=sha256(study/'dev/阶段结果.json'),scopes=dev['qualified_scopes'],
                           training_identity=training)
            ev.freeze(ticket, release)
        with index.open(encoding='utf8') as stream:
            rows = select_rows((json.loads(line) for line in stream),split,confirmation,phase)
        counts = dict(Counter(r['domain'] for r in rows))
        require(counts==COUNTS[phase], '实测评分帧数与冻结阶段不符')
        cfg = configuration(node,directory,rows,phase)
        contract = dict(phase=phase,model=MODEL,weights=hashes,official_sha256=official_sha,protocol=protocol(phase),
                        split_sha256=SPLIT,confirmation_sha256=CONFIRMATION,algorithm_sha256=algorithm,
                        config_sha256=cfg['_config_sha256'],counts=counts,frozen_confirmation=release,
                        training_identity=training)
        ev.freeze(directory/'评测条件.json',contract)
        members = list(zip(ARMS,paths,hashes.values()))
        if phase!='v1':
            members.insert(0, ('official', official, official_sha))
        results, scores = {}, {}
        for name,path,digest in members:
            permit = None
            if release is not None:
                permit = (evidence/'一次确认臂'/f'{name}.json',dict(release=release,arm=name,weight_sha256=digest))
            metric = run_arm(directory,cfg,model,name,path,digest,len(rows),contract['protocol']['nms_backend'],permit)
            require(metric['gpu_uuid']==training['gpu_uuid'], '该臂实测 GPU UUID 与三 seed 训练或开发不同')
            results[name] = metric
            if phase!='v1':
                raw = directory/name/'逐帧预测跟踪与计时.jsonl'
                scores[name] = score_arm(rows,raw,metric)
                ev.freeze(directory/(name+'_像素分层.json'),scores[name])
        common = (directory/'评测条件.json',directory/'冻结评测配置.json',
                  directory/'验证数据元信息/数据清单.json',directory/'验证数据元信息/逐帧数据索引.jsonl')
        artifacts = {p.relative_to(directory).as_posix():sha256(p) for p in common}
        if phase=='v1':
            decision = ev.select_detector(ev.family_candidates(list(results.values()),ev.SEEDS),cfg['gates'])
            summary = dict(**contract, eligible=decision['selected_candidate'] is not None, decisions=decision)
            artifacts.update({name+suffix:sha256(directory/(name+suffix)) for name in results
                              for suffix in ('_封存.json','_实际NMS.json','_前向计数.json')})
        else:
            from .detector_site_figures import write_figures
            stage, files = assemble_stage(directory,phase,scores)
            artifacts.update(files)
            artifacts.update(write_figures(directory,phase,scores))
            selected = [s for s in SCOPES if stage['scopes'][s]['eligible']]
            summary = dict(**contract, eligible=bool(selected), qualified_scopes=selected, score_stage=stage)
            if dev is not None:
                overall = score_study(dev['score_stage'],stage)
                summary.update(study_decision=overall,phase_qualified_scopes=selected,
                               qualified_scopes=[s for s in SCOPES if overall['scopes'][s]['eligible']],
                               eligible=overall['widest_qualified_scope'] is not None)
        summary['artifacts'] = artifacts
        summary['metrics_sha256'] = {name:sha256(directory/name/'验证指标.json') for name in results}
        result_path = directory/'阶段结果.json'
        ev.freeze(result_path,summary)
        return result_path


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase', choices=('check','dev','confirm','v1'), default='check')
    args = p.parse_args(argv)
    if args.phase=='check':
        print(json.dumps(dict(mode='仅显示冻结配置，未开始前向',model=MODEL,seeds=ev.SEEDS,counts=COUNTS,
                              split_sha256=SPLIT,confirmation_sha256=CONFIRMATION,protocol=protocol('dev'),
                              output=str(ev.ROOT/'02_运行产物'/STUDY/ROUND/'evaluation')),ensure_ascii=False,indent=2))
    else:
        print(run(args.phase),flush=True)
