"""N17 V3 既有路口新片段。YOLOv8x 仅从已登记官方权重独立训练。"""
import argparse
from collections import Counter
from contextlib import contextmanager
import csv
import gc
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

import yaml

from occluactisafe.common.config import PROJECT_ROOT
from .detector_local import FAST_OPTIONS, check_settings, local_options
from .detector_models import ASSETS
from .detector_portable import INDEX_SHA, bounded, row_paths, stage_snapshot
from .detector_research_training import SEEDS, audit_run as audit_research_run, make_config
from .detector_server import execution_lock, worker, worker_cuda_selector
from .detector_x_resource_trials import Sampler
from .run_store import now, read_json, sha256, write_json
from .source_version import source_info
from .visual_fonts import chinese_font, prepare_font_cache


MODEL = 'YOLOv8x'
STUDY = 'n17_site_20261205'
ROUND = 'round01_yolov8x'
SPLIT_SHA = 'c54497f364789bfa5140deb0ca404d54b316ac64e92f551a5c7239cb40fa9d03'
FIT_SPD, FIT_CARLA, DEVELOPMENT = 5120, 300, 4275
NATIVE = dict(batch=2, nbs=2, epochs=5, patience=5, imgsz=1280, lr0=.001, optimizer='SGD',
              amp=True, resume=False, save_period=-1, workers=2)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def settings(seed):
    require(seed in SEEDS, 'seed 须为 17、29 或 43')
    return local_options(FAST_OPTIONS,dict(MODEL=MODEL,SEED=seed,ACTION='train',MAX_EPOCHS=5,MIN_EPOCHS=5,
        PATIENCE=5,BATCH=2,LR0=.001,AMP=True,WORKERS=2,PREFETCH_FACTOR=1,VALIDATION_WORKERS=0,VALIDATION_BATCH=4,
        CPU_THREADS=4,DEVICE=0,PAUSE_AFTER_EPOCH=None,RESUME_RUN=''))


def choose_rows(split, rows):
    fit, dev = split['train_keys'], split['dev_keys']
    require(split['source_index_sha256'] == INDEX_SHA, '划分原始输入 SHA 不符')
    require(isinstance(fit,list) and isinstance(dev,list) and len(fit)==FIT_SPD+FIT_CARLA and len(dev)==DEVELOPMENT,
            '训练或开发分母不同')
    ordered = fit+dev
    wanted = set(ordered)
    require(len(wanted)==len(ordered), '训练与开发含重复帧')
    selected = {}
    for r in rows:
        if r['key'] in wanted:
            require(r['role']=='train' and r['key'] not in selected, '选中帧不是原 train 或索引重复')
            selected[r['key']]=r
    require(set(selected)==wanted, '冻结帧不在原始索引')
    fit_rows,dev_rows=([selected[k] for k in keys] for keys in (fit,dev))
    require(Counter(r['domain'] for r in fit_rows)=={'SPD':FIT_SPD,'CARLA':FIT_CARLA} and
            all(r['domain']=='SPD' for r in dev_rows), '训练与开发域分母不符')
    def episodes(group):
        return {(r['domain'],r['namespace']['episode_id']) for r in group}
    require(not (episodes(fit_rows)&episodes(dev_rows)) and
            not ({r['image_sha256'] for r in fit_rows}&{r['image_sha256'] for r in dev_rows}),
            '训练与开发存在片段或图像内容泄漏')
    return fit_rows+dev_rows, frozenset(dev)


def verify_inputs(opts, split):
    root = opts['INPUT_ROOT']
    index = root/'data/逐帧数据索引.jsonl'
    require(sha256(index)==INDEX_SHA, '便携包原始索引 SHA 不符')
    with index.open(encoding='utf8') as stream:
        chosen,dev=choose_rows(split,(json.loads(line) for line in stream))
    for row in chosen:
        image,label=row_paths(row)
        require(sha256(bounded(root,image))==row['image_sha256'] and sha256(bounded(root,label))==row['label_sha256'],
                '选中媒体或标签 SHA 不符 '+row['key'])
    name=opts['model']['weights']
    require(name=='yolov8x.pt' and sha256(root/'扩展权重'/name)==ASSETS[name], 'YOLOv8x 官方初始权重 SHA 不符')
    return chosen,dev


def device_probe():
    """独立进程完成 CUDA 设备和算子检查，返回后完全释放设备。"""
    import psutil
    import torch
    import torchvision
    require(sys.version_info[:2]==(3,11) and torch.version.cuda=='12.8' and torch.cuda.is_available(),
            '需要 Python 3.11、锁定 CUDA 12.8 和可用 GPU')
    require((torch.__version__.split('+')[0],torchvision.__version__.split('+')[0],version('ultralytics'))==
            ('2.11.0','0.26.0','8.4.197'), '训练依赖版本不符')
    torch.cuda.set_device(0)
    props=torch.cuda.get_device_properties(0)
    free,total=torch.cuda.mem_get_info(0)
    with torch.inference_mode():
        boxes=torch.tensor([[0.,0.,10.,10.],[0.,0.,9.,9.]],device='cuda:0')
        scores=torch.tensor([.9,.8],device='cuda:0')
        require(torchvision.ops.nms(boxes,scores,.5).tolist()==[0], 'CUDA NMS 检查失败')
        conv=torch.nn.Conv2d(3,4,3).cuda()
        with torch.autocast('cuda',dtype=torch.float16):
            mixed=conv(torch.ones(1,3,16,16,device='cuda:0'))
        require(mixed.dtype==torch.float16 and torch.isfinite(mixed).all().item(), 'CUDA AMP 卷积检查失败')
        torch.cuda.synchronize()
    return dict(gpu=dict(uuid=str(props.uuid),name=props.name,total_mib=total/2**20,free_mib=free/2**20),
                available_ram_mib=psutil.virtual_memory().available/2**20,torch=torch.__version__,
                torchvision=torchvision.__version__,ultralytics=version('ultralytics'),cuda=torch.version.cuda,
                worker_cuda_visible_devices=worker_cuda_selector(0,os.environ.get('CUDA_VISIBLE_DEVICES')))


def environment(opts):
    limits=check_settings(opts)
    cmd=[sys.executable,str(PROJECT_ROOT/'scripts/train_n17_site.py'),'--device-probe']
    p=subprocess.run(cmd,check=True,capture_output=True,encoding='utf8',timeout=120,
                     env={**os.environ,'PYTHONUTF8':'1','PYTHONIOENCODING':'utf-8'})
    env=json.loads(p.stdout)
    gpu=env['gpu']
    disk=shutil.disk_usage(opts['OUTPUT_ROOT']).free/2**30
    require(limits['expected_gpu_name'].lower() in gpu['name'].lower() and gpu['free_mib']>=limits['minimum_free_gpu_mib']
            and env['available_ram_mib']>=limits['minimum_available_ram_mib'] and disk>=limits['minimum_free_disk_gib'],
            'GPU 型号、可用显存、系统内存或磁盘不满足本机门槛')
    env.update(free_disk_gib=disk,font_path=str(chinese_font()),source=source_info(),
               input_verification=dict(source_index_sha256=INDEX_SHA,media_files=2*(FIT_SPD+FIT_CARLA+DEVELOPMENT),
                                       held_out_media_opened=0,test_media_opened=0),
               minimum_available_ram_mib=1536,maximum_driver_mib=14336,sample_period_s=.2)
    return env


def stop_worker(process):
    import psutil
    try:
        owned=psutil.Process(process.pid)
    except psutil.NoSuchProcess:
        return
    children=owned.children(recursive=True)
    for item in [owned,*children]:
        try:
            item.kill()
        except psutil.NoSuchProcess:
            pass
    process.wait(timeout=30)


def train_worker(task, directory, env, *, entry='train_n17_site.py'):
    require(entry in ('train_n17_site.py','train_n17_site_quality.py'), '未知跨序列训练入口')
    command=[sys.executable,str(PROJECT_ROOT/'scripts'/entry),'--worker-task',str(task)]
    settings_dir=directory/'04_开发与复核/Ultralytics设置'
    prepare_font_cache(settings_dir,env['font_path'])
    child_env={**os.environ,'CUDA_VISIBLE_DEVICES':env['worker_cuda_visible_devices'],'PYTHONUTF8':'1',
               'PYTHONIOENCODING':'utf-8','YOLO_CONFIG_DIR':str(settings_dir),'YOLO_OFFLINE':'true','YOLO_AUTOINSTALL':'false'}
    with Sampler(directory,env['gpu']['uuid']) as sampler, (directory/'控制台.txt').open('xb') as log:
        process=subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
            env=child_env,creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
        try:
            while process.poll() is None:
                sampler.check()
                try:
                    process.wait(timeout=.2)
                except subprocess.TimeoutExpired:
                    pass
            sampler.check()
            require(process.returncode==0, f'训练 worker 退出码 {process.returncode}，见 {log.name}')
        except BaseException:
            if process.poll() is None:
                stop_worker(process)
            raise
    sampler.check()


@contextmanager
def private_label_cache(directory):
    """把 Ultralytics 标签缓存隔离到本 seed，避免访问便携包其他划分的混合缓存。"""
    from ultralytics.data.dataset import YOLODataset
    cache=directory/'本次训练标签缓存'
    cache.mkdir(exist_ok=False)
    original=YOLODataset._load_or_scan_cache

    def local_cache(dataset, cache_path, cache_hash):
        filename=hashlib.sha256(cache_hash.encode()).hexdigest()+'.cache'
        return original(dataset,cache/filename,cache_hash)

    YOLODataset._load_or_scan_cache=local_cache
    try:
        yield
    finally:
        YOLODataset._load_or_scan_cache=original


def scoped_worker(task_path):
    task=read_json(task_path)
    directory=Path(task['attempt']).resolve()
    require(task['family']==MODEL and task['seed'] in SEEDS and task_path.resolve()==directory/'任务参数.json',
            '专项 worker 身份不符')
    record=read_json(directory/'专项训练任务.json')
    require(record['status']=='training' and sha256(record['initial_weight_path'])==ASSETS['yolov8x.pt']
            and sha256(task['config'])==record['config_sha256'], '训练启动前官方权重或冻结配置发生变化')
    with private_label_cache(directory):
        worker(task_path)


def audit(directory, seed):
    record=read_json(directory/'专项训练任务.json')
    require(record['weight_name']=='yolov8x.pt' and record['initial_weight_sha256']==ASSETS['yolov8x.pt']
            and record['train_frames']==FIT_SPD+FIT_CARLA and record['dev_frames']==DEVELOPMENT,
            'V3 官方初始化或样本分母改变')
    result=audit_research_run(directory,SPLIT_SHA,MODEL,seed)
    training=directory/MODEL/f'seed_{seed}'/'训练'
    snapshot=directory/'冻结数据元信息'
    state=read_json(training.parent/'训练状态.json')
    require(sha256(snapshot/'逐帧数据索引.jsonl')==record['snapshot_index_sha256']==state['data_index_sha256']
            and sha256(snapshot/'数据清单.json')==record['snapshot_manifest_sha256']
            and state['source_fingerprint_sha256']==record['source_fingerprint_sha256'], '训练源码、冻结数据快照或状态 SHA 不符')
    args=yaml.safe_load((training/'运行选项.yaml').read_text(encoding='utf8'))
    require(all(args[k]==v for k,v in NATIVE.items()) and args['seed']==seed and
            Path(args['model']).resolve()==Path(record['initial_weight_path']).resolve(), 'V3 实际训练参数与冷启动配方不符')
    return dict(result, **audit_resources(directory))


def audit_resources(directory):
    stats=directory/'逐200毫秒显卡与系统内存.csv'
    with stats.open(encoding='utf8',newline='') as stream:
        samples=[(float(r['driver_mib']),float(r['available_ram_mib'])) for r in csv.DictReader(stream)]
    require(samples and all(0<mem<=14336 and math.isfinite(ram) and ram>=1536 for mem,ram in samples),
            '训练过程中实测显存或内存超界')
    return dict(resource_samples=len(samples), resource_sha256=sha256(stats),
                peak_driver_mib=max(g for g,_ in samples), minimum_ram_mib=min(r for _,r in samples))


def run(action, seed):
    opts=settings(seed)
    study=opts['OUTPUT_ROOT']/'02_运行产物'/STUDY
    split_path=study/'partition/split.json'
    raw_split=split_path.read_bytes()
    require(hashlib.sha256(raw_split).hexdigest()==SPLIT_SHA, 'V3 不可变划分 SHA 不符')
    split=json.loads(raw_split)
    group=study/ROUND
    job=group/f'seed_{seed}'
    status_file=job/'专项训练任务.json'
    with execution_lock(opts['OUTPUT_ROOT']/'.gpu_0.lock'):
        if job.exists() or action=='audit':
            record=read_json(status_file)
            require(record['status']=='completed','既有任务未完成，保留失败现场，不自动重跑')
            verified=audit(job,seed)
            require(verified==read_json(job/'专项训练审计.json') and verified['weights']==record['weights'],
                    'V3 训练审计不符')
            return job
        chosen,dev=verify_inputs(opts,split)
        env=environment(opts)
        if action=='check':
            return dict(status='passed',model=MODEL,seed=seed,fit_frames=len(chosen)-len(dev),dev_frames=len(dev),
                        split_sha256=SPLIT_SHA,initial_weight_sha256=ASSETS['yolov8x.pt'],gpu=env['gpu'],training_started=False)
        require(action=='train', '操作必须是 check、train 或 audit')
        identity=dict(model=MODEL,seeds=list(SEEDS),batch=2,nbs=2,imgsz=1280,epochs=5,split_sha256=SPLIT_SHA,
                      source_fingerprint=env['source']['source_fingerprint_sha256'],gpu_uuid=env['gpu']['uuid'],
                      initial_weight_sha256=ASSETS['yolov8x.pt'])
        common_file=group/'专项配方身份.json'
        if common_file.exists():
            require(read_json(common_file)==identity,'同一轮次不可混用参数、GPU、初始权重或源码')
        else:
            write_json(common_file,identity)
        job.mkdir(exist_ok=False)
        record=dict(run_id=ROUND,model=MODEL,seed=seed,status='preparing',started_at=now(),split_sha256=SPLIT_SHA,
                    train_frames=len(chosen)-len(dev),dev_frames=len(dev),source_commit=env['source']['source_commit'],
                    source_fingerprint_sha256=identity['source_fingerprint'],input_index_sha256=INDEX_SHA,weight_name='yolov8x.pt',
                    initial_weight_path=str(opts['INPUT_ROOT']/'扩展权重/yolov8x.pt'),initial_weight_sha256=ASSETS['yolov8x.pt'])
        write_json(status_file,record)
        try:
            write_json(job/'本机环境与输入核验.json',env)
            snapshot=stage_snapshot(opts['INPUT_ROOT'],chosen,job/'冻结数据元信息',train_dev_keys=dev)
            del chosen
            gc.collect()
            cfg=make_config(opts,env,snapshot,job,SPLIT_SHA)
            cfg_file=job/'冻结配置.yaml'
            cfg_file.write_text(yaml.safe_dump(cfg,allow_unicode=True,sort_keys=False),encoding='utf8')
            record.update(status='training',config_sha256=sha256(cfg_file),recipe_sha256=cfg['local_profile']['recipe_sha256'],
                          snapshot_index_sha256=snapshot['index_sha256'],snapshot_manifest_sha256=snapshot['manifest_sha256'])
            write_json(status_file,record)
            task=job/'任务参数.json'
            write_json(task,dict(kind='train',family=MODEL,seed=seed,config=str(cfg_file),attempt=str(job),
                                 training_directory=str(job/MODEL/f'seed_{seed}'),expected_gpu_uuid=env['gpu']['uuid'],
                                 worker_cuda_visible_devices=env['worker_cuda_visible_devices']))
            train_worker(task,job,env)
            result=audit(job,seed)
            write_json(job/'专项训练审计.json',result)
            record.update(status='completed',finished_at=now(),weights=result['weights'])
        except BaseException as exc:
            record.update(status='failed',finished_at=now(),error=repr(exc))
            raise
        finally:
            write_json(status_file,record)
    return job


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--action',choices=('check','train','audit'),default='check')
    parser.add_argument('--seed',type=int,choices=SEEDS,default=17)
    parser.add_argument('--device-probe',action='store_true',help=argparse.SUPPRESS)
    parser.add_argument('--worker-task',type=Path,help=argparse.SUPPRESS)
    args=parser.parse_args(argv)
    if args.worker_task:
        scoped_worker(args.worker_task)
        return
    result=device_probe() if args.device_probe else run(args.action,args.seed)
    print(json.dumps(result,ensure_ascii=False,default=str),flush=True)
