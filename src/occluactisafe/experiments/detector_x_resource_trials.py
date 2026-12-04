"""N17 本机 x 档六项资源短测。默认只读检查，显式 --run 才执行冻结预算。"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import ctypes
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import threading
import time

import yaml

from occluactisafe.common.config import PROJECT_ROOT as REPO
from occluactisafe.experiments.run_store import append_json, now, read_json, sha256, write_json
from occluactisafe.experiments.detector_local import FAST_OPTIONS, local_options

# 只有 CLI 在 main 内绑定当前机器的路径。导入模块用于只读复核时不会执行本地选项文件。
NODE = INPUT = AREA = ROOT = SNAP_DIR = BASELINE = None
SNAP = dict(manifest_sha256='92f663b7551e61b160552858e019cca5bfd842a4a20fe908d0018c095a0f4dfc',
    index_sha256='a7e928d3b5c0a80795c19afc9d0f5ed69231a4f8151cb6fc183da54f7c482ddb',
    source_index_sha256='83e9454340af6857bb7ccb5bf5b608560a764c9a8406a57cc123316b7f722870')
SOURCE = 'c786a17d8ebc092cbf18d8955a89c2fb515ea29528ba55a5e578cea466cefa5a'
BASELINE_PLAN_SHA = 'a4dc663c50f210e46e06c5e12e379ad2f8eb8a0ed5b51b26a17a40a9b8d2954f'
EXPECTED = None
MODELS = ('YOLOv8x','YOLO11x')
BATCHES = (1,2,4)
CASES = [(m,b) for m in MODELS for b in BATCHES]
SEED = 17
PROTOCOL = dict(models=MODELS, batches=BATCHES, seed=SEED, epochs=1, train_per_case=512,
    epoch_val_per_case=96, best_val_per_case=96, max_train_exposures=3072,
    nbs='equals training batch', validation_batch_cap=4, actual_epoch_val_batch=[2,4,4],
    lr0=.001, optimizer='SGD', imgsz=960, amp=True, cpu_threads=4, workers=2,
    prefetch_per_worker=1, validation_workers=0, warmup_exposures_excluded=8,
    gpu_sample_interval_s=.2, gpu_window_guard_s=1, minimum_gpu_samples=20,
    minimum_ram_mib=1536, maximum_driver_mib=14336, retries=0,
    scoring='两型号均须稳态张/秒严格增加且含验证保存单轮耗时严格缩短，取两家族中较小吞吐增幅最大的共同batch，持平取较小batch；基线无效阻断。GPU均值仅报告。')


def need(value, message):
    if not value:
        raise ValueError(message)


def issue(path, data):
    with path.open('x', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, allow_nan=False, indent=2)
        f.flush()
        os.fsync(f.fileno())


def folder(model, batch):
    need((model,batch) in CASES, '未知工况')
    return ROOT / f'{model}_种子17_批量{batch}'


def check_source():
    from occluactisafe.experiments.source_version import source_info
    need(sha256(BASELINE)==BASELINE_PLAN_SHA,'历史冻结基线计划SHA不同')
    plan=read_json(BASELINE)
    need(plan['model']=='YOLOv8n' and plan['seeds']==[17] and plan['action']=='train'
         and plan['source']['source_fingerprint_sha256']==SOURCE,'历史基线身份不同')
    info = source_info()
    if EXPECTED:
        need(info['source_fingerprint_sha256']==EXPECTED, '与显式批准的被测源码精确指纹不同')
    return {k:v for k,v in info.items() if k != 'protected_files'}


def frozen_rows(snapshot=None):
    from occluactisafe.experiments.detector_data import load_config, load_index
    cfg = load_config()
    snap=snapshot or SNAP
    directory=Path(snap['root'])
    cfg['dataset_snapshot'] = snap
    rows, _ = load_index(cfg)
    need(Counter((r['domain'],r['role']) for r in rows) == {
        ('SPD','train'):503, ('CARLA','train'):9, ('SPD','model_val'):87, ('CARLA','model_val'):9},
        '角色/域分母不同')
    desc = yaml.safe_load((directory / 'dataset.yaml').read_text(encoding='utf-8'))
    need(set(desc) == {'path','train','val','names'} and desc['names'] == dict(enumerate(cfg['classes'])),
         '训练数据说明含其他划分或类别不同')
    for role, key in [('train','train'),('model_val','val')]:
        file = directory / (role+'.txt')
        expected = [Path(r['image']) for r in rows if r['role']==role]
        need((Path(desc[key])==file if snapshot else Path(desc[key]).name==file.name)
             and [Path(p) for p in file.read_text('utf-8').splitlines()]==expected
             and len(set(expected))==len(expected), '实际加载清单与冻结索引不符')
    return rows


class Budget:
    """每次送入模型以前逐批验证图像身份并记账，重复输入或越限立即失败。"""
    def __init__(self, rows):
        self.expected = {phase:{Path(r['image']) for r in rows if r['role']==role}
                         for phase,role in [('train','train'),('epoch','model_val'),('best_checkpoint','model_val')]}
        self.seen = {p:set() for p in self.expected}

    def consume(self, phase, files, log):
        need(phase in self.seen, '未知训练或验证阶段')
        paths = [Path(p) for p in files]
        batch = set(paths)
        need(len(paths)>0 and len(paths)==len(batch) and batch<=self.expected[phase]
             and self.seen[phase].isdisjoint(batch), '输入越界、重复或超出授权分母')
        append_json(log, dict(phase=phase, images=[str(p) for p in paths], count=len(paths)))
        self.seen[phase].update(batch)


def selection(records):
    """仅用资源、速度和有效性字段选择；零样本、准确率、模型名次不参与。"""
    actual = {(r['model'],r['batch']):r for r in records}
    need(len(records)==len(actual)==6 and set(actual)==set(CASES), '需各工况的唯一回执')
    def valid(r):
        numeric = ('steady_images_per_second','epoch_seconds','minimum_ram_mib',
                   'peak_driver_mib','gpu_samples','mean_gpu_utilization')
        return (r['status']=='passed' and all(isinstance(r.get(k),(int,float)) and math.isfinite(r[k]) for k in numeric)
                and r['steady_images_per_second']>0 and r['epoch_seconds']>0 and r['gpu_samples']>=20
                and 0<=r['mean_gpu_utilization']<=100 and r['minimum_ram_mib']>=1536 and 0<r['peak_driver_mib']<=14336)
    if any(not valid(actual[m,1]) for m in MODELS):
        return dict(status='blocked', selected_batch=None, reason='至少一个型号缺少通过资源与训练核验的基线')
    eligible = []
    comparisons = []
    for b in (2,4):
        gains = []
        for m in MODELS:
            baseline, trial = actual[m,1], actual[m,b]
            ok = valid(trial)
            gain = trial['steady_images_per_second']/baseline['steady_images_per_second']-1 if ok else None
            faster = ok and gain>0 and trial['epoch_seconds'] < baseline['epoch_seconds']
            if faster:
                gains.append(gain)
            comparisons.append(dict(model=m, batch=b, meets_criteria=faster, throughput_gain_fraction=gain,
                epoch_time_change_s=trial['epoch_seconds']-baseline['epoch_seconds'] if ok else None,
                gpu_change_percentage_points=trial['mean_gpu_utilization']-baseline['mean_gpu_utilization'] if ok else None))
        if len(gains)==len(MODELS):
            eligible.append((min(gains),b))
    chosen = max(eligible,key=lambda item:(item[0],-item[1]))[1] if eligible else 1
    return dict(status='selected' if eligible else 'baseline_retained', selected_batch=chosen, comparisons=comparisons)


class NvMem(ctypes.Structure):
    _fields_ = [('total',ctypes.c_ulonglong),('free',ctypes.c_ulonglong),('used',ctypes.c_ulonglong)]


class NvUtil(ctypes.Structure):
    _fields_ = [('gpu',ctypes.c_uint),('memory',ctypes.c_uint)]


class Sampler:
    def __init__(self, case, uuid):
        self.case = case
        self.uuid = uuid
        self.stop_event = threading.Event()
        self.ready = threading.Event()
        self.error = None
        self.samples = []
        self.thread = threading.Thread(target=self.run, name='N17-NVML-sampling')

    def run(self):
        import psutil
        dll = None
        initialized = False
        try:
            dll = ctypes.WinDLL(str(Path(os.environ['WINDIR'])/'System32'/'nvml.dll'))
            def call(name,*args):
                rc = getattr(dll,name)(*args)
                if rc:
                    raise RuntimeError(f'NVML {name} returncode={rc}')
            call('nvmlInit_v2')
            initialized = True
            handle = ctypes.c_void_p()
            call('nvmlDeviceGetHandleByUUID',ctypes.c_char_p(('GPU-'+self.uuid.removeprefix('GPU-')).encode()),ctypes.byref(handle))
            with (self.case/'逐200毫秒显卡与系统内存.csv').open('x',encoding='utf-8',newline='') as f:
                wr = csv.writer(f)
                wr.writerow(['monotonic_s','unix_s','gpu_percent','driver_mib','available_ram_mib'])
                while not self.stop_event.is_set():
                    stamp=time.perf_counter()
                    mem,util=NvMem(),NvUtil()
                    call('nvmlDeviceGetUtilizationRates',handle,ctypes.byref(util))
                    call('nvmlDeviceGetMemoryInfo',handle,ctypes.byref(mem))
                    row=(stamp,time.time(),util.gpu,mem.used/2**20,psutil.virtual_memory().available/2**20)
                    need(row[2]<=100 and row[3]>0, '无效整卡采样')
                    wr.writerow(row)
                    f.flush()
                    self.samples.append(row)
                    need(row[3]<=14336 and row[4]>=1536, '本次短测资源边界已触发')
                    self.ready.set()
                    self.stop_event.wait(max(0,.2-(time.perf_counter()-stamp)))
        except BaseException as exc:
            self.error=repr(exc)
        finally:
            if initialized:
                dll.nvmlShutdown()
            self.ready.set()

    def check(self):
        need(self.error is None, f'资源采样失败：{self.error}')

    def __enter__(self):
        self.thread.start()
        if not self.ready.wait(10) or self.error is not None:
            self.__exit__(None,None,None)
            raise RuntimeError(f'资源采样未启动：{self.error}')
        return self

    def __exit__(self, *_):
        self.stop_event.set()
        self.thread.join()


def measured_trainer(base_factory, case, budget, sampler, timings):
    import torch
    def factory(batch, policy, options):
        class Measured(base_factory(batch,policy,options)):
            def __init__(self,*args,**kwargs):
                super().__init__(*args,**kwargs)
                self.add_callback('on_train_epoch_start',self.begin)
                self.add_callback('on_train_batch_end',self.record_timing)

            def begin(self,trainer):
                need(self.epoch==0 and not budget.seen['train'],'禁止重试或重放首轮')
                need(hasattr(self,'_oom_retries'),'当前训练器未识别的OOM策略')
                self._oom_retries=3  # 8.4.197单卡原生重试上限，首次OOM即显式失败

            def preprocess_batch(self,data):
                sampler.check()
                need(len(data['im_file'])==batch,'训练批量改变')
                budget.consume('train',data['im_file'],case/'逐批训练验证曝光.jsonl')
                return super().preprocess_batch(data)

            def record_timing(self,trainer):
                torch.cuda.synchronize()
                event = dict(batch=len(timings)+1,images_seen=len(budget.seen['train']),monotonic_s=time.perf_counter())
                timings.append(event)
                append_json(case/'逐批同步结束时间.jsonl',event)
                sampler.check()

            def get_validator(self):
                validator = super().get_validator()
                class Counted(type(validator)):
                    def preprocess(self,data):
                        sampler.check()
                        budget.consume(self._n17_phase,data['im_file'],case/'逐批训练验证曝光.jsonl')
                        return super().preprocess(data)
                validator.__class__=Counted
                return validator
        return Measured
    return factory


def run_worker(model,batch):
    from occluactisafe.experiments import detector_local_training as rich
    from occluactisafe.experiments.detector_data import load_config
    from occluactisafe.experiments.detector_local import audit_local_training
    from occluactisafe.experiments.detector_matrix import train_one
    from occluactisafe.experiments.detector_models import ASSETS
    from occluactisafe.experiments.detector_server import execution_lock
    import psutil

    case=folder(model,batch)
    cfgfile=case/'冻结工况配置.yaml'
    task=read_json(case/'工况预算票据.json')
    need(task['script_sha256']==sha256(__file__) and task['config_sha256']==sha256(cfgfile)
         and task['model']==model and task['batch']==batch and task['seed']==SEED and task['limit']==512,
         '工况票据或配方身份不同')
    issue(case/'工况执行身份.json',dict(pid=os.getpid(), started_at=now(), automatic_retry=False))
    cfg=load_config(cfgfile)
    train,profile=cfg['training'],cfg['local_profile']
    identity=check_source()
    need(identity['source_fingerprint_sha256']==task['source_fingerprint_sha256'],'训练源码在预算冻结后有修改')
    frozen=read_json(ROOT/'冻结资源工况与环境.json')
    need([train[k] for k in ('batch','nbs','lr0','amp','optimizer','imgsz','workers','epochs')]
         ==[batch,batch,.001,True,'SGD',960,2,1] and cfg['dataset_snapshot']==frozen['actual_snapshot'] and cfg['device']==0
         and profile['seed']==SEED and profile['model_id']==model and profile['development_only'] and
         [profile[k] for k in ('validation_workers','validation_batch','cpu_threads','prefetch_factor')]==[0,4,4,1]
         and Path(cfg['output_root'])==case, '资源配置漂移')
    weight_name=local_options(FAST_OPTIONS,{'MODEL':model})['model']['weights']
    need(sha256(Path(cfg['weights_root'])/weight_name)==ASSETS[weight_name]==task['weight_sha256'],'官方权重身份不符')
    budget=Budget(frozen_rows(cfg['dataset_snapshot']))
    sampler=Sampler(case,task['gpu_uuid'])
    timings=[]
    base=rich.rich_trainer_class
    output=case/model/'seed_17'
    start=time.perf_counter()
    try:
        with execution_lock(NODE/'.gpu_0.lock'):
            need(psutil.disk_usage(str(case)).free>=30*2**30,'可用硬盘空间低于30 GiB')
            with sampler:
                rich.rich_trainer_class=measured_trainer(base,case,budget,sampler,timings)
                try:
                    train_one(cfg,model,SEED,output)
                finally:
                    rich.rich_trainer_class=base
            sampler.check()
        training=output/'训练'
        audit=audit_local_training(cfg,training)
        write_json(case/'单轮训练独立审计.json',audit)
        need(audit['status']=='passed' and budget.seen==budget.expected
             and audit['actual_epochs']==1 and audit['image_exposures']==512
             and audit['batch_attempts']==len(timings)==512//batch
             and audit['batch_attempts']==audit['applied_updates']+audit['amp_skips'], '曝光/优化步或训练审计异常')
        for w in ('last','best'):
            need(sha256(training/'weights'/(w+'.pt'))==audit['weights'][w+'_sha256'], '双权重哈希不符')
        graph=read_json(training/'训练图表来源_完整分项.json')
        need(graph['all_step_values_plotted'] and not graph['smoothing']
             and graph['step_csv_sha256']==sha256(training/'逐步优化指标.csv')
             and graph['epoch_jsonl_sha256']==sha256(training/'逐轮验证指标.jsonl'),'图集原值来源不一致')
        for fig in graph['figures']:
            file=(training/fig['file']).resolve()
            need(file.is_relative_to(training.resolve()) and sha256(file)==fig['sha256'],'图表SHA不符')
        actual=read_json(training/'训练资源配置.json')
        need(actual['cpu_threads_actual']==4 and actual['train_loader']['batch_size']==batch and
             actual['train_loader']['workers']==2 and actual['train_loader']['prefetch_factor']==1
             and actual['validation_loader']['workers']==0 and
             actual['validation_loader']['batch_size']==min(2*batch,4),'实际加载资源不同')
        state=read_json(output/'训练状态.json')
        need(state['gpu_uuid']==task['gpu_uuid'] and state['initial_weight_sha256']==task['weight_sha256']
             and state['config_sha256']==task['config_sha256'] and state['data_index_sha256']==cfg['dataset_snapshot']['index_sha256'],
             '工况实际数据/权重/显卡/配方与票据不同')
        start_steady=next(t['monotonic_s'] for t in timings if t['images_seen']==8)
        end=timings[-1]['monotonic_s']
        stable=[row for row in sampler.samples if start_steady+1<=row[0]<=end]
        need(timings[-1]['images_seen']==512 and end>start_steady and len(stable)>=20,'稳态GPU样本不足')
        epochlog=(training/'逐轮耗时.jsonl').read_text('utf-8').splitlines()
        need(len(epochlog)==1, '应恰有一轮训练与验证保存时间')
        epoch_seconds=float(json.loads(epochlog[0])['seconds_including_validation_and_save'])
        need(math.isfinite(epoch_seconds) and epoch_seconds>0,'无效epoch耗时')
        data=dict(status='passed',model=model,batch=batch,seed=SEED,started_at=state['started_at'],finished_at=now(),
            actual_epochs=1,image_exposures=512,epoch_validation_images=96,best_validation_images=96,
            epoch_validation_loader_batch=actual['validation_loader']['batch_size'],
            epoch_seconds=epoch_seconds,wall_seconds_including_gallery_and_audit=time.perf_counter()-start,
            steady_images=504,steady_seconds=end-start_steady,steady_images_per_second=504/(end-start_steady),
            gpu_samples=len(stable),mean_gpu_utilization=statistics.mean(s[2] for s in stable),
            minimum_ram_mib=min(s[4] for s in sampler.samples),peak_driver_mib=max(s[3] for s in sampler.samples),
            audit_sha256=sha256(case/'单轮训练独立审计.json'),source_commit=state['source_commit'],weights=audit['weights'],
            directory=str(case),raw_sha256={p.name:sha256(p) for p in (
            cfgfile,case/'工况预算票据.json',case/'逐批同步结束时间.jsonl',case/'逐批训练验证曝光.jsonl',
            case/'逐200毫秒显卡与系统内存.csv',training/'逐轮耗时.jsonl',training/'逐步优化指标.csv',
            training/'逐批次优化尝试.csv',training/'训练资源配置.json',training/'训练图表来源_完整分项.json',
            training/'原生图片中文名称与哈希.json')})
        write_json(case/'真实工况结果.json',data)
    except BaseException as exc:
        write_json(case/'真实工况失败.json',dict(model=model,batch=batch,status='failed',error=repr(exc),
            observed_inputs={k:len(v) for k,v in budget.seen.items()},automatic_retry=False,finished_at=now()))
        raise


def options_for(model,batch):
    return local_options(FAST_OPTIONS,{'MODEL':model,'SEED':SEED,'ACTION':'probe','BATCH':batch,
        'LR0':.001,'AMP':True,'WORKERS':2,'CPU_THREADS':4,'VALIDATION_BATCH':4,'VALIDATION_WORKERS':0,
        'PREFETCH_FACTOR':1, 'PAUSE_AFTER_EPOCH':None, 'RESUME_RUN':'','INPUT_ROOT':INPUT,'OUTPUT_ROOT':NODE})


def freeze():
    from occluactisafe.experiments.detector_local import check_settings, isolated_preflight
    from occluactisafe.experiments.detector_models import verify_weights
    from occluactisafe.experiments.detector_server import execution_lock
    from occluactisafe.experiments.detector_portable import stage_snapshot
    source=check_source()
    rows=frozen_rows()
    models=[options_for(m,1)['model'] for m in MODELS]
    settings=check_settings(options_for(MODELS[0],1))
    weights=verify_weights(settings['weights_root'],models)
    with execution_lock(NODE/'.gpu_0.lock'):
        full, env, preflight=isolated_preflight(settings,models)
    need(env['source']['source_fingerprint_sha256']==source['source_fingerprint_sha256'],
         '预检设备进程和控制器的训练源码指纹不同')
    by_key={r['key']:r for r in full}
    need(all(by_key[r['key']]['role']==r['role'] and by_key[r['key']]['domain']==r['domain'] for r in rows),
         '冻结资源快照与当前已验输入的划分不同')
    snap=stage_snapshot(INPUT,[by_key[r['key']] for r in rows],ROOT/'冻结真实输入')
    rebound=frozen_rows(snap)
    need([r['key'] for r in rebound]==[r['key'] for r in rows] and snap['source_index_sha256']==SNAP['source_index_sha256']
         and all(Path(r['image']).is_relative_to(INPUT) for r in rebound),'绑定本次输入后样本身份不同')
    need(env['gpu']['uuid'].removeprefix('GPU-').lower()=='14807fa4-a5f9-91f0-cb96-367fda0b9dab',
         '显卡身份不同')
    data=dict(started_at=now(),protocol=PROTOCOL,snapshot=SNAP,actual_snapshot=snap,
              source=source,baseline_plan=str(BASELINE),baseline_plan_sha256=sha256(BASELINE),preflight=str(preflight),
              script_sha256=sha256(__file__),weights=weights,environment=env)
    write_json(ROOT/'冻结资源工况与环境.json',data)
    return data


def draw_comparison(records):
    from occluactisafe.experiments.visual_fonts import chinese_font
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    font=FontProperties(fname=str(chinese_font(None)))
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    try:
        for ax,metric,label in zip(axes,['steady_images_per_second','epoch_seconds'],['稳态训练吞吐（张/秒）','单轮含验证与保存（秒）']):
            for model in MODELS:
                data=[r for r in records if r['model']==model and r['status']=='passed']
                if data:
                    ax.plot([r['batch'] for r in data],[r[metric] for r in data],marker='o',label=model)
            ax.set_xticks(BATCHES)
            ax.set_xlabel('训练批量',fontproperties=font)
            ax.set_ylabel(label,fontproperties=font)
            if ax.lines:ax.legend()
            ax.grid(alpha=.2)
        for ext in ('png','svg'):
            fig.savefig(ROOT/f'双型号三批量资源对照.{ext}',dpi=150)
    finally:
        plt.close(fig)


def run():
    from occluactisafe.experiments.detector_local import build_local_config
    from occluactisafe.experiments.detector_server import execution_lock
    from occluactisafe.experiments.detector_models import ASSETS
    need(AREA.is_dir(), '缺少本机资源短测输出目录')
    need(os.name=='nt','本轮真实GPU资源协议需要本机Windows环境')
    check_source()
    frozen_rows()
    with execution_lock(NODE/'.n17_x_batch_20261204.lock'):
        need(not ROOT.exists(),'目标短测目录已存在，拒绝重跑')
        guard=NODE/'03_验收证据/n17_x_batch_budget_20261204.json'
        issue(guard,dict(output_root=str(ROOT),script_sha256=sha256(__file__),protocol=PROTOCOL,time=now()))
        ROOT.mkdir(exist_ok=False)
        own=sha256(__file__)
        issue(ROOT/'本次资源预算票据.json',dict(started_at=now(),script_sha256=own,protocol=PROTOCOL))
        shutil.copyfile(__file__,ROOT/'已冻结资源短测.py')
        records=[]
        try:
            frozen=freeze()
            for model,batch in CASES:
                case=folder(model,batch)
                case.mkdir(exist_ok=False)
                opts=options_for(model,batch)
                cfg=build_local_config(opts,frozen['environment'],frozen['actual_snapshot'],case,development=True)
                path=case/'冻结工况配置.yaml'
                path.write_text(yaml.safe_dump(cfg,allow_unicode=True,sort_keys=False),encoding='utf-8')
                ticket=dict(model=model,batch=batch,seed=SEED,limit=512,epoch_validation=96,best_validation=96,
                            config_sha256=sha256(path),script_sha256=own,issued_at=now(),
                            gpu_uuid=frozen['environment']['gpu']['uuid'],weight_sha256=ASSETS[opts['model']['weights']],
                            source_fingerprint_sha256=frozen['source']['source_fingerprint_sha256'])
                issue(case/'工况预算票据.json',ticket)
                write_json(ROOT/'资源任务状态.json',dict(status='running',active_case=case.name,completed_cases=records,time=now()))
                try:
                    with (case/'原生训练与图集日志.txt').open('xb') as log:
                        result=subprocess.run([sys.executable,'-X','utf8','-B','-u',str(ROOT/'已冻结资源短测.py'),
                            '--repo',str(REPO),'--node-root',str(NODE),'--input-root',str(INPUT),'--output-root',str(ROOT),
                            '--snapshot-root',str(SNAP_DIR),'--baseline-plan',str(BASELINE),
                            '--expected-source-sha256',frozen['source']['source_fingerprint_sha256'],
                            '--worker',model,str(batch)],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                            cwd=REPO,creationflags=subprocess.CREATE_NO_WINDOW,
                            env={**os.environ,'PYTHONUTF8':'1','PYTHONPATH':str(REPO/'src'),'YOLO_OFFLINE':'true',
                                 'YOLO_AUTOINSTALL':'false','MPLBACKEND':'Agg'})
                    need(result.returncode==0, f'工况退出码 {result.returncode}')
                    row=read_json(case/'真实工况结果.json')
                    need(row['status']=='passed' and (row['model'],row['batch'])==(model,batch),'工况回执身份错误')
                except Exception as exc:
                    failed=case/'真实工况失败.json'
                    row=read_json(failed) if failed.is_file() else dict(status='failed',model=model,batch=batch,error=repr(exc))
                    row.update(directory=str(case),automatic_retry=False)
                    if not failed.exists():
                        ledger=case/'逐批训练验证曝光.jsonl'
                        # 进程异常退出时保存已落盘的下界，不假定它是准确分母。
                        row['durable_train_exposures_lower_bound']=0
                        if ledger.is_file():
                            for line in ledger.read_text('utf-8').splitlines():
                                try: event=json.loads(line)
                                except json.JSONDecodeError:break
                                if event['phase']=='train':
                                    row['durable_train_exposures_lower_bound']+=event['count']
                        write_json(failed,row)
                records.append(row)
                write_json(ROOT/'资源任务状态.json',dict(status='running',completed_cases=records,time=now()))
            outcome=selection(records)
            draw_comparison(records)
            plots={p.name:sha256(p) for p in ROOT.glob('双型号三批量资源对照.*')}
            write_json(ROOT/'资源图表来源.json',dict(script_sha256=own,figures=plots,
                records=[dict(case=r['directory'],sha256=sha256(Path(r['directory'])/('真实工况结果.json' if r['status']=='passed' else '真实工况失败.json'))) for r in records]))
            outcome.update(finished_at=now(),cases=records,script_sha256=own,protocol=PROTOCOL,figure_source_sha256=sha256(ROOT/'资源图表来源.json'))
            write_json(ROOT/'共同batch选择.json',outcome)
            write_json(ROOT/'资源任务状态.json',dict(status='finished',selection=outcome['status'],
                selected_batch=outcome['selected_batch'],cases_processed=len(records),time=now()))
            return outcome
        except BaseException as exc:
            write_json(ROOT/'资源任务状态.json',dict(status='failed_or_interrupted',error=repr(exc),
                completed_cases=records,automatic_retry=False,time=now()))
            raise


def bind_paths(args):
    global NODE,AREA,ROOT,INPUT,SNAP_DIR,SNAP,BASELINE,EXPECTED
    def path(value):
        return (value if value.is_absolute() else REPO/value).resolve()
    if args.repo is not None:
        need(path(args.repo)==REPO.resolve(),'--repo 必须与当前导入的项目源码根一致')
    base_options=local_options(FAST_OPTIONS)
    NODE=path(args.node_root or base_options['OUTPUT_ROOT'])
    AREA=NODE/'04_开发与复核/吞吐优化'
    ROOT=path(args.output_root or AREA/'n17_x_batch_20261204')
    need(ROOT.parent.is_relative_to(NODE/'04_开发与复核'),'输出必须是当前N17开发与复核目录下的新工况')
    INPUT=path(args.input_root or base_options['INPUT_ROOT'])
    BASELINE=path(args.baseline_plan or NODE/'02_运行产物/n17_seed_queue_f999900785bb4a09ab785487b0292ae7/队列计划.json')
    SNAP_DIR=path(args.snapshot_root or AREA/'n17_prefetch_a34f36b938524b3382cd8a393c873eb8/冻结真实输入')
    SNAP={**SNAP,'root':str(SNAP_DIR)}
    EXPECTED=args.expected_source_sha256


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo',type=Path,help='项目根目录，默认从入口或项目虚拟环境推导')
    parser.add_argument('--input-root',type=Path,help='经完整验证的N17便携输入包')
    parser.add_argument('--node-root',type=Path,help='本机正式与开发任务共用的N17节点根')
    parser.add_argument('--output-root',type=Path,help='本批唯一的开发工况输出目录')
    parser.add_argument('--snapshot-root',type=Path,help='既有冻结512训练/96验证元信息位置')
    parser.add_argument('--baseline-plan',type=Path,help='既有冻结正式训练队列计划')
    parser.add_argument('--expected-source-sha256',help='批准新源码时可显式锁定新的受保护代码指纹')
    actions=parser.add_mutually_exclusive_group()
    actions.add_argument('--run',action='store_true')
    actions.add_argument('--check',action='store_true',help='仅校验本机静态来源、冻结输入与权重，无训练/显卡操作')
    actions.add_argument('--worker',nargs=2,metavar=('MODEL','BATCH'),help=argparse.SUPPRESS)
    args=parser.parse_args(argv)
    bind_paths(args)
    if args.worker:
        need(Path(__file__).resolve()==ROOT/'已冻结资源短测.py','只允许本次冻结工况worker')
        run_worker(args.worker[0],int(args.worker[1]))
    elif args.run:
        decision=run()
        print(json.dumps({k:decision[k] for k in ('status','selected_batch')},ensure_ascii=False),flush=True)
    else:
        from occluactisafe.experiments.detector_models import verify_weights
        check_source()
        frozen_rows()
        verify_weights(INPUT/'扩展权重',[options_for(m,1)['model'] for m in MODELS])
        print(json.dumps(dict(action='check',output=str(ROOT),protocol=PROTOCOL),
                         ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
