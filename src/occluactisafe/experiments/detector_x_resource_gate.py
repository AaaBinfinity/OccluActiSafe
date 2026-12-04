"""N17 已完成资源对照的只读复核，使用已知 SHA-256 的选择回执。"""
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import statistics

from . import detector_x_resource_trials as study

from occluactisafe.experiments.detector_data import load_config
from occluactisafe.experiments.detector_local import audit_local_training
from occluactisafe.experiments.detector_models import ASSETS
from occluactisafe.experiments.run_store import sha256, read_json

NODE = Path('H:/OccluActiSafeDataset/artifacts/节点资料/N17_检测器比较')
need = study.need


def physical(path, root):
    p, base=Path(path),Path(root)
    need(p.is_absolute() and p.is_relative_to(base) and p.exists() and p.resolve()==p
         and base.resolve()==base,'文件缺失、非本次物理目录或经链接跳转')
    return p


def anchored(path, expected, root):
    p=physical(path,root)
    need(isinstance(expected,str) and re.fullmatch('[0-9a-fA-F]{64}',expected) and
         sha256(p)==expected.lower(),f'证据SHA不符：{p.name}')
    return p


def match(value, measured):
    need(isinstance(value,(float,int)) and math.isfinite(value) and
         math.isclose(value,measured,abs_tol=1e-9,rel_tol=1e-10),'资源回执与原始数值不同')


def csv_rows(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def count_exposures(path, expected, batch, success):
    seen={phase:set() for phase in expected}
    if path.is_file():
        lines=path.read_bytes().splitlines(keepends=True)
        for i,line in enumerate(lines):
            try:
                row=json.loads(line)
            except (ValueError, UnicodeDecodeError):
                # 强制退出时只承认已落盘的完整记录。
                if success or i!=len(lines)-1 or line.endswith(b'\n'):raise
                break
            phase=row['phase']
            files=[Path(name) for name in row['images']]
            need(phase in expected and row['count']==len(files) and
                 len(files)==len(set(files)) and 0<len(files)<=(batch if phase=='train' else 4) and
                 set(files)<=expected[phase] and seen[phase].isdisjoint(files),'曝光重复、跨划分或越限')
            seen[phase].update(files)
    if success:
        need(seen==expected,'通过工况的训练/两次验证清单未完整覆盖')
    return {k:len(v) for k,v in seen.items()}


def measure(case, train, batch):
    timing=[json.loads(line) for line in (case/'逐批同步结束时间.jsonl').read_text('utf-8').splitlines()]
    need(len(timing)==512//batch and all((r['batch'],r['images_seen'])==(i,i*batch) and
         math.isfinite(r['monotonic_s']) and (i==1 or r['monotonic_s']>timing[i-2]['monotonic_s'])
         for i,r in enumerate(timing,1)),'逐批计时分母或顺序错误')
    start, end=timing[8//batch-1]['monotonic_s'],timing[-1]['monotonic_s']
    data=csv_rows(case/'逐200毫秒显卡与系统内存.csv')
    values=[tuple(float(r[k]) for k in ('monotonic_s','gpu_percent','driver_mib','available_ram_mib')) for r in data]
    need(values and all(all(math.isfinite(v) for v in obs) and 0<=obs[1]<=100 and obs[2]>0
             and obs[3]>0 and (i==0 or values[i-1][0]<obs[0]) for i,obs in enumerate(values)), '资源采样非法')
    stable=[v for v in values if start+1<=v[0]<=end]
    need(len(stable)>=20 and values[0][0]<=start and values[-1][0]>=end,'采样覆盖不足')
    duration=[json.loads(r) for r in (train/'逐轮耗时.jsonl').read_text('utf-8').splitlines()]
    need(len(duration)==1 and duration[0]['epoch']==1 and duration[0]['seconds_including_validation_and_save']>0,
         '逐轮训练耗时缺失')
    return dict(steady_images=504, steady_seconds=end-start,steady_images_per_second=504/(end-start),
                gpu_samples=len(stable),mean_gpu_utilization=statistics.mean(v[1] for v in stable),
                minimum_ram_mib=min(v[3] for v in values),peak_driver_mib=max(v[2] for v in values),
                epoch_seconds=duration[0]['seconds_including_validation_and_save'])


def verify_cases(root, frozen, result, figure, expected):
    need(len(result['cases'])==6 and [(r['model'],r['batch']) for r in result['cases']]==study.CASES,
         '缺少工况、工况重复或顺序不同')
    index={row['case']:row['sha256'] for row in figure['records']}
    need(len(index)==len(figure['records'])==6,'工况来源索引不完整')
    summary=[]
    raw_rows=[]
    for rec in result['cases']:
        model,batch=rec['model'],rec['batch']
        case=physical(root/f'{model}_种子17_批量{batch}',root)
        need(Path(rec['directory'])==case and rec['status'] in ('passed','failed'),'工况目录或状态不同')
        ok=rec['status']=='passed'
        record=anchored(case/('真实工况结果.json' if ok else '真实工况失败.json'),index[str(case)],root)
        original=read_json(record)
        need(all(rec.get(k)==v for k,v in original.items()),'选择索引更改了原工况回执')
        ticket=read_json(physical(case/'工况预算票据.json',root))
        cfg_file=anchored(case/'冻结工况配置.yaml',ticket['config_sha256'],root)
        cfg=load_config(cfg_file)
        rules=cfg['training']
        profile=cfg['local_profile']
        wt_name=next(m['weights'] for m in cfg['models'] if m['family']==model)
        weights=Path(cfg['weights_root'])
        need(sha256(weights/wt_name)==ASSETS[wt_name]==ticket['weight_sha256'],'官方x权重不匹配')
        need(ticket['script_sha256']==frozen['script_sha256'] and ticket['limit']==512 and
             ticket['epoch_validation']==ticket['best_validation']==96 and
             (ticket['model'],ticket['batch'],ticket['seed'])==(model,batch,17)
             and ticket['source_fingerprint_sha256']==frozen['source']['source_fingerprint_sha256'] and
             cfg['dataset_snapshot']==frozen['actual_snapshot'] and Path(cfg['output_root'])==case and
             profile['seed']==17 and profile['model_id']==model and profile['development_only']
             and [profile[k] for k in ('cpu_threads','prefetch_factor','validation_workers','validation_batch')]==[4,1,0,4]
             and [rules[k] for k in ('batch','nbs','workers','lr0','imgsz','optimizer','amp','epochs')]
                  ==[batch,batch,2,.001,960,'SGD',True,1], '工况执行票据或配方不符')
        ledger=case/'逐批训练验证曝光.jsonl'
        if ledger.exists():physical(ledger,root)
        observed=count_exposures(ledger,expected,batch,ok)
        if ok:
            train=physical(case/model/'seed_17/训练',root)
            evidence=rec['raw_sha256']
            required=[cfg_file,case/'工况预算票据.json',case/'逐批同步结束时间.jsonl',ledger,
                case/'逐200毫秒显卡与系统内存.csv',train/'逐轮耗时.jsonl',train/'逐步优化指标.csv',
                train/'逐批次优化尝试.csv',train/'训练资源配置.json',train/'训练图表来源_完整分项.json',train/'原生图片中文名称与哈希.json']
            for path in required:anchored(path,evidence[path.name],root)
            audit_file=anchored(case/'单轮训练独立审计.json',rec['audit_sha256'],root)
            audit=read_json(audit_file)
            need(audit_local_training(cfg,train)==audit and audit['status']=='passed' and
                 audit['weights']==rec['weights'] and audit['image_exposures']==512 and audit['actual_epochs']==1,
                 '独立训练/图集/双权重复核失败')
            for w in ('last','best'):anchored(train/'weights'/(w+'.pt'),audit['weights'][w+'_sha256'],root)
            state=read_json(physical(train.parent/'训练状态.json',root))
            need(state['status']=='completed' and state['config_sha256']==ticket['config_sha256']
                 and state['initial_weight_sha256']==ticket['weight_sha256'] and state['gpu_uuid']==ticket['gpu_uuid']
                 and state['data_index_sha256']==cfg['dataset_snapshot']['index_sha256']
                 and state['source_fingerprint_sha256']==frozen['source']['source_fingerprint_sha256']
                 and rec['source_commit']==state['source_commit'], '实际执行设备、权重或源码身份不符')
            measured=measure(case,train,batch)
            for k,v in measured.items():match(rec[k],v)
            need(rec['image_exposures']==observed['train'] and rec['epoch_validation_images']==observed['epoch']
                 and rec['best_validation_images']==observed['best_checkpoint'] and
                 rec['epoch_validation_loader_batch']==min(2*batch,4),'验证分母/批量不符')
            actual=read_json(train/'训练资源配置.json')
            need(actual['train_loader']['batch_size']==batch and actual['train_loader']['workers']==2 and
                 actual['train_loader']['prefetch_factor']==1 and actual['validation_loader']['workers']==0 and
                 actual['validation_loader']['batch_size']==min(2*batch,4) and actual['cpu_threads_actual']==4,
                 '实际加载配置不一致')
            raw_rows.append(dict(model=model,batch=batch,status='passed',**measured))
        else:
            need(rec.get('error') and rec.get('automatic_retry') is False,'失败工况缺少身份/错误证据')
            if 'observed_inputs' in original:need(original['observed_inputs']==observed,'失败工况曝光不一致')
            if 'durable_train_exposures_lower_bound' in original:
                need(original['durable_train_exposures_lower_bound']==observed['train'],'中断曝光下界不一致')
            raw_rows.append(dict(model=model,batch=batch,status='failed'))
        summary.append(dict(model=model,batch=batch,status=rec['status'],exposures=observed,
                            record_sha256=index[str(case)],directory=str(case)))
    return raw_rows,summary


def verify_resource(index_path, expected_sha256):
    """校验本次真实资源工况并重算选择。两个基线任一个不可核实时抛出异常。"""
    root=Path(index_path).parent
    need(root.parent.is_relative_to(NODE/'04_开发与复核') and Path(index_path).name=='共同batch选择.json',
         '只接受H盘N17本次实际开发工况的共同batch选择.json')
    file=anchored(index_path,expected_sha256,NODE)
    guard=read_json(physical(NODE/'03_验收证据/n17_x_batch_budget_20261204.json',NODE))
    need(Path(guard['output_root'])==root,'物理目录与本轮惟一预算票据不符')
    result=read_json(file)
    original_protocol=json.loads(json.dumps(study.PROTOCOL))
    need(result['protocol']==guard['protocol']==original_protocol and
         result['script_sha256']==guard['script_sha256'],'冻结预算或入口SHA不同')
    anchored(root/'已冻结资源短测.py',result['script_sha256'],root)
    frozen=read_json(physical(root/'冻结资源工况与环境.json',root))
    need(frozen['script_sha256']==result['script_sha256'] and frozen['protocol']==original_protocol,'环境协议不同')
    info=frozen['environment']['source']
    fingerprint=hashlib.sha256(json.dumps(info['protected_files'],sort_keys=True,separators=(',',':')).encode()).hexdigest()
    need(fingerprint==info['source_fingerprint_sha256']==frozen['source']['source_fingerprint_sha256'] and
         info['source_commit']==frozen['source']['source_commit'],'受保护源码清单身份不同')
    source_rows=study.frozen_rows(frozen['snapshot'])
    rebound=study.frozen_rows(frozen['actual_snapshot'])
    need(frozen['snapshot']['index_sha256']==study.SNAP['index_sha256'] and
         [r['key'] for r in source_rows]==[r['key'] for r in rebound] and
         Path(frozen['actual_snapshot']['root'])==root/'冻结真实输入','原始快照与本轮快照身份不符')
    fig_file=anchored(root/'资源图表来源.json',result['figure_source_sha256'],root)
    figures=read_json(fig_file)
    need(figures['script_sha256']==guard['script_sha256'],'资源图生成来源不符')
    for name in ('双型号三批量资源对照.png','双型号三批量资源对照.svg'):
        anchored(root/name,figures['figures'][name],root)
    raw,summary=verify_cases(root,frozen,result,figures,study.Budget(rebound).expected)
    chosen=study.selection(raw)
    need(chosen['status'] in ('selected','baseline_retained') and all(result[k]==v for k,v in chosen.items()),
         '缺合格基线或共同选择复算不一致')
    return dict(batch=chosen['selected_batch'],selected=chosen['selected_batch'], status=chosen['status'],
                source_commit=info['source_commit'],source_fingerprint_sha256=fingerprint,trials=summary,
                index_path=str(file),index_sha256=expected_sha256.lower(),comparisons=chosen['comparisons'])
