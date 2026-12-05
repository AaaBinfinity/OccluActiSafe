"""N17 质量追加。两组共用开发官方预测，只释放一组权重的确认。"""
import argparse
from collections import Counter
from decimal import Decimal
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import runpy

from . import detector_site_evaluation as site
from .detector_site_figures import write_figures
from .detector_site_quality import audit_quality, quality_score
from .detector_site_scoring import PRIMARY, SCOPES, SEEDS, score_arm, score_stage, score_study
from .run_store import read_json, sha256

ev = site.ev
require = ev.require
WARM = 'quality_yolov8x'
QUALITY = 'quality_evaluation'
GATE = '开发种子17扩展决定.json'
SELECTION = '开发选组.json'
TRANSFER = '质量选组转交回执.json'
GLOBAL = '跨序列一次确认冻结.json'
RELEASE = '唯一确认冻结.json'
PAUSE = '为质量优先暂停旧确认监管.json'
FORMULA = '0.5 * pedestrian_AP50 + 0.5 * mean(vehicle,pedestrian,cyclist_AP50:95)'


def algorithm_sha():
    components = {'v3_evaluation':site.algorithm_sha(), 'quality_evaluation':sha256(__file__),
                  'quality_definition':sha256(Path(__file__).with_name('detector_site_quality.py'))}
    return hashlib.sha256(json.dumps(components,sort_keys=True).encode()).hexdigest()


def supersede(study, evidence, apply=False):
    """原版的不可变源码只认原票据结构。占用同一文件名使原版也无法打开确认。"""
    pause = read_json(evidence/PAUSE)
    require(pause['confirmation_opened'] is False and pause['active_gpu_training_interrupted'] is False,
            '缺少旧宿主在首次确认前已安全暂停的证据')
    marker = dict(schema='n17-quality-handoff-v1', status='旧确认入口已转交', confirmation_opened=False,
                  study=site.STUDY, split_sha256=site.SPLIT, confirmation_sha256=site.CONFIRMATION,
                  paused_host_receipt_sha256=sha256(evidence/PAUSE), replacement='质量选组/'+RELEASE)
    guard = evidence/GLOBAL
    ledger = evidence/'质量选组'
    receipt = ledger/TRANSFER
    require(not (study/site.ROUND/'evaluation/confirm').exists() and not (evidence/'一次确认臂').exists(),
            '原五轮确认已经开启，不能转交或另开')
    if guard.is_file():
        require(read_json(guard)==marker, '既有真实确认授权不可改写')
    else:
        require(apply and not receipt.exists() and not (study/QUALITY/'selected/confirm').exists()
                and not (ledger/RELEASE).exists() and not (ledger/'一次确认臂').exists(),
                '未转交或已经出现确认尝试，拒绝建立新授权')
        # 专用管理锁防止新入口并行，此处不覆盖或取代任何已存在的原版授权。
        with guard.open('x',encoding='utf8',newline='\n') as stream:
            json.dump(marker,stream,ensure_ascii=False,indent=2)
            stream.write('\n')
    record=dict(**marker, marker_sha256=sha256(guard))
    if apply:
        ev.freeze(receipt,record)
    else:
        require(read_json(receipt)==record,'转交回执与旧入口互锁不同')
    return receipt


def warm_audit(study, seed):
    name=f'seed_{seed}'
    base=study/site.ROUND/name
    warm=study/WARM/name
    subtree=Path(site.MODEL)/name/'训练'
    base_task=read_json(base/'专项训练任务.json')
    base_audit=read_json(base/'专项训练审计.json')
    task=read_json(warm/'专项训练任务.json')
    actual=read_json(warm/'专项训练审计.json')
    source_weight=base/subtree/'weights/best.pt'
    new_weight=warm/subtree/'weights/best.pt'
    base_sha=sha256(source_weight)
    new_sha=sha256(new_weight)
    require(base_task['status']==task['status']=='completed' and base_audit['status']==actual['status']=='passed'
            and base_task['seed']==task['seed']==seed and base_task['model']==task['model']==site.MODEL
            and base_task['split_sha256']==task['split_sha256']==site.SPLIT and
            base_task['input_index_sha256']==task['input_index_sha256']==ev.SOURCE_INDEX
            and base_task['dev_frames']==task['dev_frames']==4275 and base_task['train_frames']==task['train_frames']==5420
            and base_audit['weights']['best_sha256']==base_task['weights']['best_sha256']==base_sha
            and Path(task['initial_weight_path']).resolve()==source_weight.resolve() and task['initial_weight_sha256']==base_sha
            and actual['weights']['best_sha256']==task['weights']['best_sha256']==new_sha,
            f'{name} 追加训练与同 seed 五轮起点的来源、样本或权重 SHA 不符')
    base_native=base/subtree/'逐轮验证原值/最佳权重验证.json'
    cold=read_json(base_native)
    require(cold['phase']=='best_checkpoint' and cold['input_long_side']==1280
            and sum(cold['padded_tensor_shapes'].values())==4275,'基线 best 独立原生复验分母不同')
    replay=audit_quality(warm/subtree,cold['classes'],max_epochs=25,expected_seed=seed)
    require(replay['baseline_q']==quality_score(cold['classes'])==actual['baseline_q'] and
            replay['trained_best_q']==actual['best_epoch_q'] and replay['best_recheck_q']==actual['best_revalidation_q']
            and replay['trained_best_epoch']==actual['best_epoch'] and replay['actual_epochs']==actual['actual_epochs']
            and actual['weights']['best_sha256']==replay['weights']['best_sha256'],
            f'{name} 逐轮 Q、重验、选权或早停未能从真实数据重现')
    return dict(seed=seed,baseline_q=replay['baseline_q'],best_epoch_q=replay['trained_best_q'],
                best_revalidation_q=replay['best_recheck_q'],best_epoch=replay['trained_best_epoch'],
                actual_epochs=replay['actual_epochs'],baseline_best_sha256=base_sha,warm_best_sha256=new_sha,
                baseline_audit_sha256=sha256(base/'专项训练审计.json'),warm_audit_sha256=sha256(warm/'专项训练审计.json'),
                baseline_native_best_sha256=sha256(base_native),warm_source_sha256=replay['source_sha256'])


def pilot_decision(study):
    values=warm_audit(study,17)
    delta=Decimal(str(values['best_epoch_q']))-Decimal(str(values['baseline_q']))
    extend=delta>=Decimal('0.005')
    receipt=dict(status='completed',allowed=extend,extend_29_43=extend,seed=17,formula=FORMULA,
                 development_frames=4275,delta=float(delta),delta_decimal=str(delta),required_delta='0.005',
                 basis='新增最佳逐轮 Q 减去同 seed 基线 best 的独立复验 Q，原生 best 重验另报')
    receipt.update(values)
    path=study/QUALITY/GATE
    ev.freeze(path,receipt)
    return receipt


def official_asset():
    opts=runpy.run_path(str(site.PROJECT_ROOT/'configs/experiments/n17_local_fast.py'))
    model=next(m for m in ev.expanded_models(['x']) if m['family']==site.MODEL)
    path=Path(opts['INPUT_ROOT'])/'扩展权重'/model['weights']
    digest=ev.ASSETS[model['weights']]
    require(sha256(path)==digest, '官方权重 SHA 不符')
    return model,path,digest


def group_identity(study, group, model, official):
    require(group in ('baseline','warm'), '未知比较组')
    round_dir=study/(site.ROUND if group=='baseline' else WARM)
    paths={f'seed_{s}':round_dir/f'seed_{s}'/site.MODEL/f'seed_{s}/训练/weights/best.pt' for s in SEEDS}
    if group=='baseline':
        weights=ev.weight_identity(round_dir/'evaluation',model,site.SPLIT,official,list(paths.values()),SEEDS)
        return paths,weights,site.training_identity(round_dir,weights,official)
    common=read_json(round_dir/'专项配方身份.json')
    identities={}
    weights={}
    sources=set()
    gpus=set()
    for s in SEEDS:
        name=f'seed_{s}'
        item=warm_audit(study,s)
        task=read_json(round_dir/name/'专项训练任务.json')
        state=read_json(paths[name].parents[2]/'训练状态.json')
        require(state['status']=='completed' and state['seed']==s and task['config_sha256']==sha256(round_dir/name/'冻结配置.yaml')
                and state['gpu_uuid']==task['gpu_uuid'] and state['source_fingerprint_sha256']==task['source_fingerprint_sha256'],
                '质量组的实际配置、训练 GPU 或源码身份不一致')
        identities[name]=item
        weights[name]=item['warm_best_sha256']
        sources.add(task['source_fingerprint_sha256'])
        gpus.add(task['gpu_uuid'])
    require(gpus=={common['gpu_uuid']} and sources=={common['source_fingerprint']} and
            len(set(weights.values())|{official})==len(SEEDS)+1 and common['seeds']==list(SEEDS) and
            common['model']==site.MODEL and common['parent_round']==site.ROUND and common['split_sha256']==site.SPLIT and
            common['initialization']=='audited_same_seed_five_epoch_best' and common['batch']==common['nbs']==2 and
            common['imgsz']==1280 and common['gpu_uuid'] and common['source_fingerprint'],
            '质量组三 seed 的 GPU、源码、模型权重或共同配方身份不符')
    return paths,weights,dict(group='warm',gpu_uuid=gpus.pop(),source_fingerprint=sources.pop(),
                              group_config_sha256=sha256(round_dir/'专项配方身份.json'),seeds=identities)


def member_roots(quality, phase, group):
    if phase=='dev':
        common=quality/'development'
        folder=common/group
    else:
        folder=common=quality/'selected'/phase
    dirs={name:folder for name in site.ARMS}
    if phase!='v1':
        dirs['official']=common
    return common,folder,dirs


def input_rows(node,study,phase):
    split=site.read_confirmed(study/'partition/split.json',site.SPLIT)
    held=site.read_confirmed(study/'partition/confirmation.json',site.CONFIRMATION)
    require(split['confirmation_sha256']==site.CONFIRMATION and
            split['source_index_sha256']==held['source_index_sha256']==ev.SOURCE_INDEX,'数据划分来源不符')
    raw=node/'02_运行产物'/ev.RUN/'冻结数据元信息/逐帧数据索引.jsonl'
    require(sha256(raw)==ev.INDEX,'原数据索引 SHA 不符')
    with raw.open(encoding='utf8') as stream:
        rows=site.select_rows((json.loads(line) for line in stream),split,held,phase)
    require(dict(Counter(r['domain'] for r in rows))==site.COUNTS[phase],'评测帧分母不符')
    return rows


def signed_artifacts(quality, folder, common, dirs, phase, figures):
    paths=[common/'冻结评测配置.json', common/'验证数据元信息/逐帧数据索引.jsonl', common/'验证数据元信息/数据清单.json',
           folder/'评测条件.json']
    for name,origin in dirs.items():
        paths.extend(origin/(name+suffix) for suffix in ('_实际NMS.json','_前向计数.json','_封存.json'))
        if phase!='v1':
            paths.append(origin/(name+'_像素分层.json'))
    files={p.relative_to(quality).as_posix():sha256(p) for p in paths}
    files.update({(folder/rel).relative_to(quality).as_posix():h for rel,h in figures.items()})
    return files


def measure(node,study,group,phase,model,official_path,official,release=None,development=None,selection_sha=None):
    quality=study/QUALITY
    common,folder,dirs=member_roots(quality,phase,group)
    paths,hashes,training=group_identity(study,group,model,official)
    if release is not None:
        require(release['weights']==hashes and release['training_identity']==training,'已锁定的确认权重或训练来源改变')
    rows=input_rows(node,study,phase)
    cfg=site.configuration(node,common,rows,phase)
    required=site.protocol(phase)
    contract=dict(phase=phase,selected_group=group,model=site.MODEL,weights=hashes,official_sha256=official,
                  algorithm_sha256=algorithm_sha(),training_identity=training,split_sha256=site.SPLIT,
                  confirmation_sha256=site.CONFIRMATION,protocol=required,counts=site.COUNTS[phase],
                  config_sha256=cfg['_config_sha256'],frozen_confirmation=release,selection_sha256=selection_sha,
                  arm_directories={name:(origin/name).relative_to(quality).as_posix() for name,origin in dirs.items()})
    ev.freeze(folder/'评测条件.json',contract)
    members=[(name,paths[name],hashes[name]) for name in site.ARMS]
    if phase!='v1':
        members.insert(0,('official',official_path,official))
    scores,metrics={},{}
    for name,path,digest in members:
        origin=dirs[name]
        permit=None
        if release is not None:
            ticket=node/'03_验收证据'/site.STUDY/'质量选组/一次确认臂'/f'{name}.json'
            permit=(ticket,dict(release=release,arm=name,weight_sha256=digest))
        if phase=='dev' and group=='warm' and name=='official':
            native=read_measured(origin,name,digest,cfg['_config_sha256'],len(rows),required['nms_backend'])
        else:
            native=site.run_arm(origin,cfg,model,name,path,digest,len(rows),required['nms_backend'],permit)
        metrics[name]=native
        require(native['gpu_uuid']==training['gpu_uuid'],'候选、官方与训练 GPU 身份不一致')
        if phase!='v1':
            scores[name]=score_arm(rows,origin/name/'逐帧预测跟踪与计时.jsonl',native)
            ev.freeze(origin/(name+'_像素分层.json'),scores[name])
    figures={}
    if phase=='v1':
        original=ev.select_detector(ev.family_candidates(list(metrics.values()),SEEDS),cfg['gates'])
        fields=dict(decisions=original,eligible=original['selected_candidate'] is not None)
    else:
        decision=score_stage(phase,scores['official'],{s:scores[f'seed_{s}'] for s in SEEDS})
        scopes=[k for k in SCOPES if decision['scopes'][k]['eligible']]
        fields=dict(score_stage=decision,qualified_scopes=scopes,eligible=bool(scopes),
                    measured_p95_ms={name:r['detector_p95_ms'] for name,r in scores.items()})
        if phase=='confirm':
            final=score_study(development['score_stage'],decision)
            fields.update(study_decision=final,phase_qualified_scopes=scopes,
                          qualified_scopes=[s for s in SCOPES if final['scopes'][s]['eligible']],
                          eligible=final['widest_qualified_scope'] is not None)
        figures=write_figures(folder,phase,scores,metric_directories={name:origin/name for name,origin in dirs.items()})
    summary=dict(**contract,**fields,artifacts_base=QUALITY,artifacts=signed_artifacts(quality,folder,common,dirs,phase,figures),
                 metrics_sha256={name:sha256(dirs[name]/name/'验证指标.json') for name in metrics})
    ev.freeze(folder/'阶段结果.json',summary)
    return summary


def read_measured(origin, name, weight_hash, config_hash, count, backend):
    """只打开已封存臂；缺件时抛错，本函数不具备模型推理路径。"""
    receipt=origin/(name+'_封存.json')
    raw=origin/name
    seal=read_json(receipt)
    require(seal['weight_sha256']==weight_hash and
            set(seal['files'])=={'逐帧预测跟踪与计时.jsonl','产物清单.json','验证指标.json'},'原始评分封存身份不符')
    site.verify_graph(raw,seal['files'])
    inventory=read_json(raw/'产物清单.json')
    files={r['path']:r['sha256'] for r in inventory}
    require(len(files)==len(inventory),'原始产物清单重复')
    site.verify_graph(raw,files)
    m=read_json(raw/'验证指标.json')
    nms=read_json(origin/(name+'_实际NMS.json'))
    counter=read_json(origin/(name+'_前向计数.json'))
    site.check_nms(nms['calls'],backend,count)
    require(m['status']=='completed' and not m['errors'] and m['weight_sha256']==weight_hash and
            m['family']==site.MODEL and m['seed']==(None if name=='official' else int(name[5:]))
            and m['actual_frames']==m['expected_frames']==count and m['config_sha256']==config_hash and
            'operating_point' not in m and m['postprocessing']=='standard_nms' and
            nms['receipt_sha256']==sha256(receipt) and counter==m['forward_budget'] and counter['pending_phase'] is None
            and counter['observed_forward_starts']==dict(model_val=count,warmup=20),'真实推理、计时或统一操作点身份不符')
    return m


def review_development(study,group,model,official,*,frozen_algorithm=None):
    quality=study/QUALITY
    common,folder,dirs=member_roots(quality,'dev',group)
    summary=read_json(folder/'阶段结果.json')
    _,weights,training=group_identity(study,group,model,official)
    require(summary['phase']=='dev' and summary['selected_group']==group and summary['weights']==weights
            and summary['training_identity']==training and summary['official_sha256']==official and
            summary['split_sha256']==site.SPLIT and summary['confirmation_sha256']==site.CONFIRMATION and
            summary['algorithm_sha256']==(frozen_algorithm or algorithm_sha()) and summary['protocol']==site.protocol('dev')
            and summary['counts']==site.COUNTS['dev'] and summary['frozen_confirmation'] is None and
            summary['arm_directories']=={k:(v/k).relative_to(quality).as_posix() for k,v in dirs.items()},
            '已封存开发组与当前冻结条件或来源不同')
    site.verify_graph(quality,summary['artifacts'])
    cfg=site.read_confirmed(common/'冻结评测配置.json',summary['config_sha256'])
    index=common/'验证数据元信息/逐帧数据索引.jsonl'
    require(sha256(index)==cfg['dataset_snapshot']['index_sha256'],'开发逐帧快照变更')
    with index.open(encoding='utf8') as stream:
        rows=[json.loads(line) for line in stream]
    require(dict(Counter(row['domain'] for row in rows))==site.COUNTS['dev'],'开发数据域分母改变')
    scores={}
    for name,origin in dirs.items():
        expected=official if name=='official' else weights[name]
        native=read_measured(origin,name,expected,summary['config_sha256'],len(rows),'torchvision')
        require(native['gpu_uuid']==training['gpu_uuid'] and native['data_index_sha256']==cfg['dataset_snapshot']['index_sha256']
                and sha256(origin/name/'验证指标.json')==summary['metrics_sha256'][name],'计时硬件、帧序或原分数有变化')
        scored=score_arm(rows,origin/name/'逐帧预测跟踪与计时.jsonl',native)
        require(scored==read_json(origin/(name+'_像素分层.json')),'各尺度/路口/视角不能从开发原值复现')
        scores[name]=scored
    result=score_stage('dev',scores['official'],{s:scores[f'seed_{s}'] for s in SEEDS})
    scopes=[s for s in SCOPES if result['scopes'][s]['eligible']]
    require(summary['score_stage']==result and summary['qualified_scopes']==scopes and summary['eligible'] is bool(scopes)
            and summary['measured_p95_ms']=={name:r['detector_p95_ms'] for name,r in scores.items()},'开发资格或排序依据无法复算')
    return summary


def exact_f1(row):
    denom=2*row['tp']+row['fp']+row['fn']
    return Fraction(2*row['tp'],denom) if denom else Fraction(-1)


def compare_development(groups):
    require(set(groups) in ({'baseline'},{'baseline','warm'}), '比较必须有基线且至多有追加组')
    reference=groups['baseline']
    ranking,records={},{}
    for name,summary in groups.items():
        stage=summary['score_stage']
        require(stage['phase']=='dev' and summary['selected_group']==name and stage['weights']==summary['weights']
                and all(summary[k]==reference[k] for k in ('counts','config_sha256','algorithm_sha256','official_sha256','protocol'))
                and stage['data_index_sha256']==reference['score_stage']['data_index_sha256']
                and summary['training_identity']['gpu_uuid']==reference['training_identity']['gpu_uuid']
                and summary['metrics_sha256']['official']==reference['metrics_sha256']['official'],
                '各组开发帧、统一工作点、GPU 或官方基线不同')
        qualified=[s for s in SCOPES if stage['scopes'][s]['eligible']]
        require(summary['qualified_scopes']==qualified and bool(qualified)==summary['eligible'],'开发尺度身份不符')
        worst_ped,worst_macro=[],[]
        for arm in site.ARMS:
            classes=stage['scopes']['ALL']['decisions'][arm]['classes']
            values=[exact_f1(classes[k]) for k in PRIMARY]
            worst_ped.append(values[PRIMARY.index('pedestrian')])
            worst_macro.append(sum(values)/len(values) if min(values)>=0 else Fraction(-1))
        ped,macro=min(worst_ped),min(worst_macro)
        latency=max(max(summary['measured_p95_ms'][a].values()) for a in site.ARMS)
        scope=qualified[0] if qualified else None
        ranking[name]=(len(SCOPES)-SCOPES.index(scope) if scope else 0, ped,macro,-latency,name=='baseline')
        records[name]=dict(widest_scope=scope,qualified_scopes=qualified,worst_all_pedestrian_f1=float(ped) if ped>=0 else None,
                           worst_all_macro_f1=float(macro) if macro>=0 else None,maximum_candidate_p95_ms=latency,
                           f1_exact={'pedestrian':str(ped),'macro':str(macro)},weights=summary['weights'])
    order=sorted(ranking,key=ranking.get,reverse=True)
    first=order[0]
    return dict(ranking=order,groups=records,selected_group=first if records[first]['widest_scope'] is not None else None,
                v1_group=first,policy='事前三尺度排序，其次最差seed全尺度行人F1、宏F1、最大全域p95；同分五轮基线优先')


def selection(study,pilot,groups):
    quality=study/QUALITY
    required={'baseline','warm'} if pilot['extend_29_43'] else {'baseline'}
    require(set(groups)==required,'扩展门槛、比较组数不一致')
    decision=compare_development(groups)
    return dict(**decision, schema='n17-quality-development-selection-v1', model=site.MODEL,
                algorithm_sha256=algorithm_sha(),split_sha256=site.SPLIT,confirmation_sha256=site.CONFIRMATION,
                pilot_gate_sha256=sha256(quality/GATE),pilot_extended=pilot['extend_29_43'],
                group_stages_sha256={g:sha256(quality/'development'/g/'阶段结果.json') for g in groups},
                confirmation_frames_used_to_select=0)


def run(phase,node=None):
    node=(ev.ROOT if node is None else Path(node)).resolve()
    study=node/'02_运行产物'/site.STUDY
    quality=study/QUALITY
    evidence=node/'03_验收证据'/site.STUDY
    ledger=evidence/'质量选组'
    require(phase in ('supersede','pilot-gate','baseline-dev','dev','confirm','v1'),'未知质量评测阶段')
    # 管理票据允许在另一训练任务持有 GPU 锁时先安全登记。
    with ev.execution_lock(ledger/'.登记.lock'):
        result=supersede(study,evidence,apply=phase=='supersede')
        if phase=='supersede':
            return result
        if phase=='pilot-gate':
            pilot_decision(study)
            return quality/GATE
    model,official_path,official=official_asset()
    with ev.execution_lock(node/'.gpu_0.lock'):
        if phase=='baseline-dev':
            path=quality/'development/baseline/阶段结果.json'
            if path.is_file():
                review_development(study,'baseline',model,official)
            else:
                measure(node,study,'baseline','dev',model,official_path,official)
            return path
        pilot=pilot_decision(study)
        group_names=('baseline','warm') if pilot['extend_29_43'] else ('baseline',)
        groups={}
        for name in group_names:
            path=quality/'development'/name/'阶段结果.json'
            if phase=='dev' and not path.exists():
                groups[name]=measure(node,study,name,'dev',model,official_path,official)
            else:
                groups[name]=review_development(study,name,model,official)
        decision=selection(study,pilot,groups)
        selection_path=quality/SELECTION
        if phase=='dev':
            ev.freeze(selection_path,decision)
            return selection_path
        require(read_json(selection_path)==decision, '开发选组缺失或与独立复算不符')
        selected=decision['selected_group'] if phase=='confirm' else decision['v1_group']
        require(selected in groups,'没有经过开发准入的训练组，拒绝接触确认')
        development=groups[selected]
        where=quality/'selected'/phase
        release=None
        if phase=='confirm':
            ticket=ledger/RELEASE
            require(ticket.exists() or (not where.exists() and not (ledger/'一次确认臂').exists()),
                    '确认已有原值或臂票据但缺少唯一释放票据')
            release=dict(schema='n17-quality-once-v1',study=str(quality),model=site.MODEL,selected_group=selected,
                         weights=development['weights'],official_sha256=official,protocol=site.protocol('confirm'),
                         scopes=development['qualified_scopes'],algorithm_sha256=algorithm_sha(),split_sha256=site.SPLIT,
                         confirmation_sha256=site.CONFIRMATION,training_identity=development['training_identity'],
                         development_sha256=decision['group_stages_sha256'][selected],selection_sha256=sha256(selection_path),
                         transfer_sha256=sha256(ledger/TRANSFER))
            ev.freeze(ticket,release)
        elif decision['selected_group'] is not None:
            confirmed=read_json(quality/'selected/confirm/阶段结果.json')
            require(confirmed['selected_group']==selected and confirmed['selection_sha256']==sha256(selection_path)
                    and confirmed['frozen_confirmation']==read_json(ledger/RELEASE),'须先完整封存已入围组的一次确认')
        measure(node,study,selected,phase,model,official_path,official,release,development,sha256(selection_path))
        return where/'阶段结果.json'


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase',choices=('check','supersede','pilot-gate','baseline-dev','dev','confirm','v1'),default='check')
    args=parser.parse_args(argv)
    if args.phase=='check':
        print('N17 质量评测仅显示计划。先转交旧入口，再依据开发门控和固定排名释放一组确认。')
    else:
        print(run(args.phase),flush=True)
