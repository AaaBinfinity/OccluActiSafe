"""N17 在同一次检测中独立核验细类和全尺度 VRU，最多释放一组三种子确认。"""
import argparse
from contextlib import nullcontext
from copy import deepcopy
from fractions import Fraction
import hashlib
import json
from pathlib import Path

from . import detector_quality_evaluation as quality
from . import detector_site_evaluation as site
from .detector_site_figures import write_figures
from .detector_site_scoring import SCOPES, SEEDS, score_arm, score_stage, score_study
from .run_store import read_json, sha256

ev = site.ev
require = ev.require
JOINT = 'joint_vru_evaluation'
LEDGER = '质量联合评测'
TRANSFER = '联合评测转交回执.json'
RELEASE = '唯一确认冻结.json'
SELECTION = '开发选组.json'
MODE = 'same-frame-v1'
PREVIOUS_ALGORITHM = '829b818fd1b0d232bac2c4b56cef046a4124c74dbe8f64e2307873074c5ab204'


def algorithm_sha():
    from . import detector_vru
    parts = [quality.algorithm_sha(), sha256(__file__), sha256(detector_vru.__file__)]
    return hashlib.sha256(json.dumps(parts).encode()).hexdigest()


def paths(node):
    node = (ev.ROOT if node is None else Path(node)).resolve()
    return node, node/'02_运行产物'/site.STUDY, node/'03_验收证据'/site.STUDY


def transfer(study, evidence, *, apply=False):
    """占用旧质量入口的真实全局票据名，冻结副本也必须在接触确认前拒绝继续。"""
    parent = quality.supersede(study, evidence)
    old = evidence/'质量选组'
    ledger = evidence/LEDGER
    guard = old/quality.RELEASE
    receipt = ledger/TRANSFER
    expected = dict(schema='n17-fine-vru-transfer-v1', confirmation_opened=False,
                    previous_transfer_sha256=sha256(parent), model=site.MODEL,
                    split_sha256=site.SPLIT, confirmation_sha256=site.CONFIRMATION,
                    replacement=LEDGER+'/'+RELEASE)
    require(not (old/'一次确认臂').exists() and not (study/quality.QUALITY/'selected/confirm').exists(),
            '旧质量确认已经开启，禁止建立第二套确认')
    if guard.exists():
        require(read_json(guard)==expected,'旧质量真实确认授权已存在，不能转交或覆盖')
    else:
        require(apply and not receipt.exists() and not (ledger/RELEASE).exists()
                and not (ledger/'一次确认臂').exists() and not (study/JOINT/'selected/confirm').exists(),
                '旧入口尚未转交或已有无票据确认尝试')
        with guard.open('x',encoding='utf8',newline='\n') as stream:
            json.dump(expected,stream,ensure_ascii=False,indent=2)
            stream.write('\n')
    value = dict(**expected, old_quality_marker_sha256=sha256(guard))
    if apply:
        ev.freeze(receipt,value)
    else:
        require(read_json(receipt)==value,'联合转交回执和旧入口哨兵不符')
    return receipt


def joint_config(node, common, rows, phase, *, create):
    snapshot = common/'验证数据元信息'
    cfg = ev.load_config()
    source = cfg['_config_sha256']
    protocol = site.protocol(phase)
    require(source==ev.BASE and phase in ('dev','confirm'),'只允许在注册的开发与确认配置启用联合输出')
    cfg['evaluation'].update(imgsz=protocol['imgsz'],vru_observation=MODE)
    require(all(cfg['evaluation'][k]==protocol[k] for k in ('batch','half','max_det','confidence_keep',
                'confidence_operating','warmup_frames')) and cfg['evaluation']['iou_nms']==protocol['nms_iou']
            and 'operating_protocol' not in cfg,'正式细分类工作点或检测器配置已改变')
    if create:
        data = ev.write_snapshot(snapshot,rows)
    else:
        index = snapshot/'逐帧数据索引.jsonl'
        manifest = snapshot/'数据清单.json'
        digest = hashlib.sha256()
        for r in rows:
            digest.update((json.dumps(r,ensure_ascii=False)+'\n').encode())
        require(digest.hexdigest()==sha256(index)==read_json(manifest)['index_sha256'],'评测帧序或数据源改变')
        data = dict(root=str(snapshot),index_sha256=digest.hexdigest(),source_index_sha256=ev.SOURCE_INDEX,
                    manifest_sha256=sha256(manifest))
    cfg.update(output_root=str(node),device=0,dataset_snapshot=data)
    frozen = common/'冻结评测配置.json'
    payload = {k:v for k,v in cfg.items() if not k.startswith('_')}
    if create:
        ev.freeze(frozen,payload)
    else:
        require(read_json(frozen)==payload,'注册的 GPU/预处理/时延与冻结配置不同')
    cfg['_config_sha256'] = sha256(frozen)
    return cfg


def freeze_or_check(path, value, create):
    if create:
        ev.freeze(path,value)
    else:
        require(read_json(path)==value,f'原值重算与封存不符 {path}')


def stage(node,study,evidence,group,phase,model,official_path,official,*,create=False,
          release=None,development=None,selection_sha=None):
    from . import detector_vru,detector_vru_figures
    bundle = study/JOINT
    common,folder,origins = quality.member_roots(bundle,phase,group)
    summary = folder/'阶段结果.json'
    if not create:
        require(summary.is_file(),'联合阶段没有完整封存')
    weights,hashes,training = quality.group_identity(study,group,model,official)
    if phase=='confirm':
        require(release is not None and release['selected_group']==group and release['weights']==hashes
                and release['training_identity']==training,'确认组或权重与一次授权不符')
    rows = quality.input_rows(node,study,phase)
    cfg = joint_config(node,common,rows,phase,create=create)
    protocol = dict(site.protocol(phase),vru_observation=MODE)
    contract = dict(phase=phase,selected_group=group,model=site.MODEL,weights=hashes,official_sha256=official,
                    protocol=protocol,algorithm_sha256=algorithm_sha(),vru_algorithm_sha256=sha256(detector_vru.__file__),
                    training_identity=training,split_sha256=site.SPLIT,confirmation_sha256=site.CONFIRMATION,
                    counts=site.COUNTS[phase],config_sha256=cfg['_config_sha256'],selection_sha256=selection_sha,
                    frozen_confirmation=release,arm_directories={a:(o/a).relative_to(bundle).as_posix() for a,o in origins.items()})
    freeze_or_check(folder/'评测条件.json',contract,create)
    fine,vru,metrics,native_sha = {},{},{},{}
    for arm in ('official',*site.ARMS):
        origin = origins[arm]
        path,digest = (official_path,official) if arm=='official' else (weights[arm],hashes[arm])
        permit = None
        if phase=='confirm':
            ticket = evidence/LEDGER/'一次确认臂'/(arm+'.json')
            identity = dict(release=release,arm=arm,weight_sha256=digest)
            if not create:
                require(read_json(ticket)==identity,'已封存确认臂与原票据不同')
            permit = ticket,identity
        if create and not (phase=='dev' and group=='warm' and arm=='official'):
            native = site.run_arm(origin,cfg,model,arm,path,digest,len(rows),'torchvision',permit)
        else:
            native = quality.read_measured(origin,arm,digest,cfg['_config_sha256'],len(rows),'torchvision')
        require(native['gpu_uuid']==training['gpu_uuid'] and native['data_index_sha256']==cfg['dataset_snapshot']['index_sha256'],
                '联合评测的 GPU 或原始帧批次身份不符')
        raw = origin/arm/'逐帧预测跟踪与计时.jsonl'
        fine[arm] = score_arm(rows,raw,native)
        vru[arm] = detector_vru.score_sealed_vru(rows,raw,native)
        require(vru[arm]['algorithm_sha256']==contract['vru_algorithm_sha256'] and vru[arm]['protocol']==MODE and
                vru[arm]['weight_sha256']==digest and vru[arm]['frames']==site.COUNTS[phase] and
                vru[arm]['predictions_sha256']==fine[arm]['predictions_sha256'],'细类与大类未使用同一次权重和原始帧')
        freeze_or_check(origin/(arm+'_像素分层.json'),fine[arm],create)
        freeze_or_check(origin/(arm+'_大类实测.json'),vru[arm],create)
        metrics[arm]=native
        native_sha[arm]=sha256(origin/arm/'验证指标.json')
    fine_stage = score_stage(phase,fine['official'],{s:fine[f'seed_{s}'] for s in SEEDS})
    scopes = [s for s in SCOPES if fine_stage['scopes'][s]['eligible']]
    coarse = {a:detector_vru.gates(vru[a],vru['official']) for a in site.ARMS}
    coarse_stage = dict(decisions=coarse,qualified=all(x['qualified'] for x in coarse.values()),
                        summaries={a:dict(pedestrian_recall=v['scores']['SPD']['by_gt_fine']['pedestrian']['detected_as_broad_recall'],
                                          pedestrian_tp=v['scores']['SPD']['by_gt_fine']['pedestrian']['broad_tp'],
                                          pedestrian_gt=v['scores']['SPD']['by_gt_fine']['pedestrian']['source_gt'],
                                          broad_counts={k:{i:r[i] for i in ('tp','fp','fn')} for k,r in v['scores']['SPD']['broad'].items()},
                                          macro_f1=v['scores']['SPD']['macro_f1'],
                                          e2e_p95_ms={d:r['same_run_e2e_p95_ms'] for d,r in v['timing'].items()})
                                   for a,v in vru.items()})
    qualification = None
    final_fine = None
    if phase=='confirm':
        final_fine = score_study(development['score_stage'],fine_stage)
        # 可声明的细类范围还须由该组已冻结开发选组结果支持。
        eligible = [s for s in release['fine_scopes'] if final_fine['scopes'][s]['eligible']]
        qualification = dict(fine_widest_scope=next(iter(eligible),None),
                             vru_all_scales=release['vru_development_qualified'] and coarse_stage['qualified'])
    if not create:
        require(all((folder/d).is_dir() for d in ('分尺度比较图表','交通参与者大类实测图表')),'已封存阶段缺少图表')
    figures = write_figures(folder,phase,fine,metric_directories={a:o/a for a,o in origins.items()})
    figures.update(detector_vru_figures.write_figures(folder,phase,vru))
    artifacts=quality.signed_artifacts(bundle,folder,common,origins,phase,figures)
    for name,origin in origins.items():
        path=origin/(name+'_大类实测.json')
        artifacts[path.relative_to(bundle).as_posix()]=sha256(path)
    out=dict(**contract,score_stage=fine_stage,qualified_scopes=scopes,eligible=bool(scopes),
             measured_p95_ms={a:v['detector_p95_ms'] for a,v in fine.items()},
             vru_stage=coarse_stage,qualification=qualification,fine_study_decision=final_fine,
             metrics_sha256=native_sha,artifacts=artifacts,artifacts_base=JOINT,
             measured_source_commits={a:m['source_commit'] for a,m in metrics.items()})
    freeze_or_check(summary,out,create)
    return out


def choose(groups, earlier):
    """细类有共同范围时优先原细类排序；无共同范围时才使用两大类的排序。"""
    require(set(earlier)<=set(groups),'旧细类来源与当前开发组不符')
    fine_inputs={}
    for g,s in groups.items():
        prior=earlier.get(g)
        if prior:
            require(s['weights']==prior['weights'] and s['counts']==prior['counts'] and
                    s['score_stage']['data_index_sha256']==prior['score_stage']['data_index_sha256'] and
                    s['official_sha256']==prior['official_sha256'],'历史细类开发与联合开发帧或权重不同')
        item=deepcopy(s)
        # 有完整原比较时保留原排序使用的数值；实际联合测量也须合格。
        if len(earlier)==len(groups):
            item['score_stage']=deepcopy(prior['score_stage'])
            item['measured_p95_ms']=prior['measured_p95_ms']
        available=[scope for scope in s['qualified_scopes'] if not prior or scope in prior['qualified_scopes']]
        for scope in SCOPES:
            item['score_stage']['scopes'][scope]['eligible']=scope in available
        item.update(qualified_scopes=available,eligible=bool(available))
        fine_inputs[g]=item
    fine=quality.compare_development(fine_inputs)
    broad_ranking={}
    broad_stats={}
    for group,s in groups.items():
        vals=s['vru_stage']['summaries']
        qualified=s['vru_stage']['qualified']
        ped=min(Fraction(vals[a]['pedestrian_tp'],vals[a]['pedestrian_gt']) if vals[a]['pedestrian_gt'] else Fraction(-1)
                for a in site.ARMS)
        seed_macro=[]
        for a in site.ARMS:
            fs=[quality.exact_f1(r) for r in vals[a]['broad_counts'].values()]
            require(len(fs)==2,'大类资料必须包含两类')
            seed_macro.append(sum(fs)/2 if min(fs)>=0 else Fraction(-1))
        macro=min(seed_macro)
        p95=max(max(vals[a]['e2e_p95_ms'].values()) for a in site.ARMS)
        broad_ranking[group]=(qualified,ped,macro,-p95,group=='baseline')
        broad_stats[group]=dict(qualified=qualified,worst_pedestrian_vru_recall=float(ped) if ped>=0 else None,
                                worst_macro_f1=float(macro) if macro>=0 else None,exact={'pedestrian_recall':str(ped),'macro_f1':str(macro)},
                                maximum_candidate_e2e_p95_ms=p95)
    order=sorted(broad_ranking,key=broad_ranking.get,reverse=True)
    winner=fine['selected_group']
    route='fine' if winner else None
    if winner is None and broad_stats[order[0]]['qualified']:
        winner,route=order[0],'vru'
    return dict(selected_group=winner,v1_group=winner or fine['v1_group'],qualification_route=route,
                weights=groups[winner]['weights'] if winner else {},fine_ranking=fine,
                fine_scopes={g:s['qualified_scopes'] for g,s in fine_inputs.items()},vru_ranking=order,
                vru_groups=broad_stats,confirmation_frames_used_to_select=0)


def development(study,node,evidence,model,official_path,official,*,create):
    root=study/JOINT
    gate=study/quality.QUALITY/quality.GATE
    require(gate.is_file(),'追加训练门控尚未由训练审计封存')
    original=study/quality.QUALITY/quality.SELECTION
    require(original.is_file(),'须先封存旧质量三seed细类开发决定，再执行联合比较和唯一确认')
    pilot=quality.pilot_decision(study)
    names=('baseline','warm') if pilot['extend_29_43'] else ('baseline',)
    stages={}
    earlier={}
    prior_sha={}
    for group in names:
        signed=root/'development'/group/'阶段结果.json'
        stages[group]=stage(node,study,evidence,group,'dev',model,official_path,official,create=create and not signed.is_file())
        previous=study/quality.QUALITY/'development'/group/'阶段结果.json'
        if previous.is_file():
            earlier[group]=quality.review_development(study,group,model,official,frozen_algorithm=PREVIOUS_ALGORITHM)
            prior_sha[group]=sha256(previous)
    prior=read_json(original)
    require(set(earlier)==set(names),'旧细类开发证据与门控要求的候选组不符')
    expected=quality.compare_development(earlier)
    require(prior['algorithm_sha256']==PREVIOUS_ALGORITHM and
            prior['group_stages_sha256']==prior_sha and prior['pilot_gate_sha256']==sha256(gate)
            and all(prior[k]==v for k,v in expected.items()),'旧质量选组未能从三seed原始成绩复算')
    original_sha=sha256(original)
    choice=choose(stages,earlier)
    digests={g:sha256(root/'development'/g/'阶段结果.json') for g in names}
    selected=choice['selected_group']
    decision=dict(**choice,schema='n17-joint-development-v1',model=site.MODEL,algorithm_sha256=algorithm_sha(),
                  vru_algorithm_sha256=stages['baseline']['vru_algorithm_sha256'],pilot_gate_sha256=sha256(gate),
                  split_sha256=site.SPLIT,confirmation_sha256=site.CONFIRMATION,official_sha256=official,
                  dev_stages_sha256=digests,selected_dev_sha256=digests[selected] if selected else None,
                  previous_fine_stages_sha256=prior_sha,previous_selection_sha256=original_sha)
    freeze_or_check(root/SELECTION,decision,create)
    return stages,decision


def v1_stage(node,study,group,model,official,selection,*,create):
    """同组三份原 V1 已评分时逐文件复核，只有缺少这个权重组合才申请新前向。"""
    root=study/JOINT
    output=root/'selected/v1'
    manifest=output/'阶段结果.json'
    legacy=study/quality.QUALITY/'selected/v1'
    weights,hashes,identity=quality.group_identity(study,group,model,official)
    if not create:
        require(manifest.is_file(),'原始 V1 对照尚未封存')
    prior=read_json(legacy/'阶段结果.json') if (legacy/'阶段结果.json').is_file() else None
    reused=bool(prior and prior['selected_group']==group and prior['weights']==hashes)
    if manifest.is_file():
        frozen=read_json(manifest)
        reused=frozen['reused_previous_evaluation']
    where=legacy if reused else output/'原生三臂'
    if reused:
        require(prior and prior['phase']=='v1' and prior['model']==site.MODEL and prior['protocol']==site.protocol('v1')
                and prior['weights']==hashes and prior['training_identity']==identity and prior['official_sha256']==official
                and prior['counts']==site.COUNTS['v1'] and prior['algorithm_sha256']==PREVIOUS_ALGORITHM
                and prior['split_sha256']==site.SPLIT and prior['confirmation_sha256']==site.CONFIRMATION,
                '旧 V1 评分与要评测的权重/规则不符')
        site.verify_graph(study/quality.QUALITY,prior['artifacts'])
    if create and not reused and not manifest.is_file():
        rows=quality.input_rows(node,study,'v1')
        cfg=site.configuration(node,where,rows,'v1')
        for arm,path in weights.items():
            site.run_arm(where,cfg,model,arm,path,hashes[arm],len(rows),'original')
    config=where/'冻结评测配置.json'
    cfg=read_json(config)
    p=site.protocol('v1')
    native=cfg['evaluation']
    expected_index=hashlib.sha256()
    for r in quality.input_rows(node,study,'v1'):
        expected_index.update((json.dumps(r,ensure_ascii=False)+'\n').encode())
    require(all(native[k]==p[k] for k in ('batch','half','imgsz','confidence_keep','confidence_operating','warmup_frames','max_det'))
            and native['iou_nms']==p['nms_iou'] and 'vru_observation' not in native and 'operating_protocol' not in cfg
            and cfg['dataset_snapshot']['index_sha256']==expected_index.hexdigest()==sha256(where/'验证数据元信息/逐帧数据索引.jsonl')
            and cfg['gates']==ev.load_config()['gates'],'原 V1 数据、配置或门槛不符')
    cfg_hash=sha256(config)
    measured={}
    source=[]
    for arm,digest in hashes.items():
        m=quality.read_measured(where,arm,digest,cfg_hash,3185,'original')
        require(m['data_index_sha256']==expected_index.hexdigest() and m['gpu_uuid']==identity['gpu_uuid'],
                'V1 GPU或数据串线')
        source+= [where/(arm+s) for s in ('_封存.json','_实际NMS.json','_前向计数.json')]
        source.append(where/arm/'验证指标.json')
        measured[arm]=m
    result=ev.select_detector(ev.family_candidates(list(measured.values()),SEEDS),cfg['gates'])
    if reused:
        require(prior['decisions']==result and prior['eligible'] is (result['selected_candidate'] is not None)
                and prior['config_sha256']==cfg_hash,'旧 V1 入围或配置 SHA 不符')
        source.append(legacy/'阶段结果.json')
    source+=[config,where/'验证数据元信息/逐帧数据索引.jsonl',where/'验证数据元信息/数据清单.json']
    out=dict(phase='v1',model=site.MODEL,selected_group=group,weights=hashes,training_identity=identity,
             official_sha256=official,protocol=p,selection_sha256=sha256(root/SELECTION),counts=site.COUNTS['v1'],
             reused_previous_evaluation=reused,native_directory=where.relative_to(study).as_posix(),
             eligible=result['selected_candidate'] is not None,decisions=result,original_forward_count=3*(3185+20),
             additional_forwards_for_joint=0 if reused else 3*(3185+20),config_sha256=cfg_hash,
             artifacts={f.relative_to(study).as_posix():sha256(f) for f in source})
    freeze_or_check(manifest,out,create)
    return out


def release_identity(study,evidence,decision,stages):
    group=decision['selected_group']
    require(group in stages,'没有通过开发准入的三seed组，确认保持关闭')
    dev=stages[group]
    scopes=decision['fine_scopes'][group]
    broad=dev['vru_stage']['qualified']
    require((bool(scopes) or broad) and decision['weights']==dev['weights'] and
            decision['selected_dev_sha256']==sha256(study/JOINT/'development'/group/'阶段结果.json'),
            '开发准入、权重或开发阶段封存不符')
    return dict(schema='n17-joint-once-v1',model=site.MODEL,selected_group=group,weights=dev['weights'],
                official_sha256=dev['official_sha256'],protocol=dict(site.protocol('confirm'),vru_observation=MODE),
                fine_scopes=scopes,vru_development_qualified=broad,qualification_route=decision['qualification_route'],
                algorithm_sha256=algorithm_sha(),vru_algorithm_sha256=dev['vru_algorithm_sha256'],
                training_identity=dev['training_identity'],split_sha256=site.SPLIT,confirmation_sha256=site.CONFIRMATION,
                development_sha256=decision['selected_dev_sha256'],selection_sha256=sha256(study/JOINT/SELECTION),
                transfer_sha256=sha256(evidence/LEDGER/TRANSFER))


def confirmed_stage(node,study,evidence,decision,stages,asset,*,create):
    root=study/JOINT/'selected/confirm'
    manifest=root/'阶段结果.json'
    receipt=evidence/LEDGER/RELEASE
    release=release_identity(study,evidence,decision,stages)
    if create:
        require(receipt.is_file() or (not root.exists() and not (evidence/LEDGER/'一次确认臂').exists()),
                '已有确认输出或臂票据但全局票据丢失，禁止第二次开启')
        ev.freeze(receipt,release)
    else:
        require(manifest.is_file() and receipt.is_file() and read_json(receipt)==release,
                '一次确认未完整封存或真实授权与开发不符')
    group=decision['selected_group']
    return stage(node,study,evidence,group,'confirm',*asset,create=create and not manifest.is_file(),
                 release=release,development=stages[group],selection_sha=release['selection_sha256'])


def run(phase,node=None):
    require(phase in ('supersede','baseline-dev','dev','confirm','v1'),'未知联合评测阶段')
    node,study,evidence=paths(node)
    legacy=study/quality.QUALITY
    root=study/JOINT
    ledger=evidence/'质量选组'
    with ev.execution_lock(ledger/'.登记.lock'):
        # 若旧选组已发布，冻结的旧进程可能正申请确认；先获得同一把 GPU 锁。
        guard_gpu=(phase=='supersede' and (legacy/quality.SELECTION).exists() and not (ledger/quality.RELEASE).exists())
        with ev.execution_lock(node/'.gpu_0.lock') if guard_gpu else nullcontext():
            marker=transfer(study,evidence,apply=phase=='supersede')
        if phase=='supersede':
            return marker
    asset=quality.official_asset()
    with ev.execution_lock(node/'.gpu_0.lock'):
        if phase=='baseline-dev':
            report=root/'development/baseline/阶段结果.json'
            stage(node,study,evidence,'baseline','dev',*asset,create=not report.is_file())
            return report
        stages,decision=development(study,node,evidence,*asset,create=phase=='dev')
        if phase=='dev':
            return root/SELECTION
        if phase=='confirm':
            confirmed_stage(node,study,evidence,decision,stages,asset,create=True)
        else:
            if decision['selected_group'] is not None:
                confirmed_stage(node,study,evidence,decision,stages,asset,create=False)
            old=read_json(legacy/quality.SELECTION)
            group=decision['v1_group']
            if old['selected_group'] is None and old['v1_group']==group:
                require((legacy/'selected/v1/阶段结果.json').is_file(),'旧宿主负责这一组的 V1，须待其封存复核，禁止重复前向')
            report=root/'selected/v1/阶段结果.json'
            v1_stage(node,study,group,asset[0],asset[2],decision,create=not report.is_file())
        return root/'selected'/phase/'阶段结果.json'


def verify_admission(node=None):
    """从原始封存重建全部资格。未完整封存时不开确认分数或图像。"""
    node,study,evidence=paths(node)
    root=study/JOINT
    confirm_path=root/'selected/confirm/阶段结果.json'
    v1_path=root/'selected/v1/阶段结果.json'
    require(confirm_path.is_file() and v1_path.is_file(),'联合一次确认及旧 V1 对照必须首先完整封存')
    transfer(study,evidence)
    asset=quality.official_asset()
    stages,decision=development(study,node,evidence,*asset,create=False)
    confirmed=confirmed_stage(node,study,evidence,decision,stages,asset,create=False)
    group=decision['selected_group']
    v1=v1_stage(node,study,group,asset[0],asset[2],decision,create=False)
    result=confirmed['qualification']
    require(result['fine_widest_scope'] or result['vru_all_scales'],'同一组三seed未通过任何完整的开发和确认准入')
    commits=set(confirmed['measured_source_commits'].values())
    require(len(commits)==1 and len(next(iter(commits)))==40,'四臂实测源码身份不一致或缺失')
    dev_index=root/'development/验证数据元信息/逐帧数据索引.jsonl'
    weights,hashes,identity=quality.group_identity(study,group,asset[0],asset[2])
    require(hashes==confirmed['weights']==v1['weights'] and identity==confirmed['training_identity'] and
            sha256(dev_index)==stages[group]['score_stage']['data_index_sha256'],'推理证据未绑定同训练或开发索引')
    return dict(selected_group=group,weights=hashes,weight_paths={a:str(p.resolve()) for a,p in weights.items()},
                qualification=result,gpu_uuid=identity['gpu_uuid'],confirmed_eval_commit=commits.pop(),
                algorithm_sha256=confirmed['algorithm_sha256'],vru_algorithm_sha256=confirmed['vru_algorithm_sha256'],
                selection_sha256=sha256(root/SELECTION),dev_index_path=str(dev_index.resolve()),dev_index_sha256=sha256(dev_index),
                confirmation_sha256=sha256(confirm_path),v1_sha256=sha256(v1_path),original_v1_eligible=v1['eligible'])


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase',choices=('check','supersede','baseline-dev','dev','confirm','v1'),default='check')
    args=parser.parse_args(argv)
    if args.phase=='check':
        print('N17 同帧细类和大类评测。转交旧授权、开发选组后，只允许一组三份权重进入一次确认。')
    else:
        print(run(args.phase),flush=True)
