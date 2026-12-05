"""N17矩阵配置与串行真实GPU训练；每次失败仍在矩阵中。"""
from pathlib import Path
import os
import platform
import subprocess
import sys
import uuid

import yaml

from occluactisafe.common.config import PROJECT_ROOT
from .detector_data import load_index
from .run_store import now, sha256, read_json, write_json
from .source_version import source_info


def validate_matrix(cfg):
    if len(set(cfg['seeds'])) < 3:
        raise ValueError('N17至少三个不同训练种子')
    if cfg.get('model_sizes'):
        from .detector_models import expanded_models
        if cfg['models'] != expanded_models(cfg['model_sizes']):
            raise ValueError('三族全部指定尺寸必须完整保留，禁止身份混用或漏尺寸')
    elif {m['family'] for m in cfg['models']} != {'YOLO26', 'YOLOv8', 'YOLO11'}:
        raise ValueError('三族候选必须完整保留')
    if cfg['gates']['selection_split'] != 'model_val':
        raise ValueError('禁止用测试集选型')
    if cfg['training']['batch'] != cfg['training']['nbs']:
        raise ValueError('本次冻结有效batch必须等于物理batch')
    return [(m['family'], seed) for m in cfg['models'] for seed in cfg['seeds']]


def train_one(cfg, family, seed, directory):
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('N17必需本机CUDA，不回退CPU')
    device = int(cfg.get('device', 0))
    torch.cuda.set_device(device)
    settings = Path(cfg['output_root'])/'04_开发与复核'/'Ultralytics设置'
    settings.mkdir(parents=True, exist_ok=True)
    os.environ['YOLO_CONFIG_DIR'] = str(settings)
    os.environ['YOLO_OFFLINE'] = 'true'
    os.environ['YOLO_AUTOINSTALL'] = 'false'
    from .visual_fonts import prepare_font_cache
    prepare_font_cache(settings,cfg.get('font_path'))
    if cfg.get('font_path'):
        os.environ['OAS_CJK_FONT'] = cfg['font_path']
    from ultralytics import YOLO, __version__
    from ultralytics.utils.torch_utils import get_flops
    from .detector_training import trainer_class, training_plots
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    _, data = load_index(cfg)
    model_cfg = next(m for m in cfg['models'] if m['family'] == family)
    weight = Path(cfg.get('weights_root', Path(cfg['output_root'])/'02_运行产物'/'官方预训练权重'))/model_cfg['weights']
    if not weight.exists():
        raise FileNotFoundError('先运行prepare_detector.py显式准备权重')
    state = dict(family=family, seed=seed, started_at=now(), status='running',
                 config_sha256=cfg['_config_sha256'], data_index_sha256=data['index_sha256'],
                 initial_weight_sha256=sha256(weight), python=sys.version, platform=platform.platform(),
                 ultralytics=__version__, torch=torch.__version__, cuda=torch.version.cuda,
                 **source_info(), device=device, gpu_name=torch.cuda.get_device_name(device),
                 gpu_uuid=str(getattr(torch.cuda.get_device_properties(device),'uuid','unknown')))
    state.pop('protected_files')
    write_json(directory/'训练状态.json', state)
    try:
        local=cfg.get('local_profile')
        if local:
            from ultralytics import settings as native_settings
            native_settings.update({k:False for k in ('sync','wandb','mlflow','clearml','comet','neptune','hub','dvclive','tensorboard') if k in native_settings})
        resume=local.get('resume_checkpoint') if local else None
        model = YOLO(str(resume or weight))
        from .detector_transfer import apply_class_aliases, verify_person_transfer
        transfer = apply_class_aliases(model, cfg.get('class_name_aliases')) if not resume else local['original_class_transfer']
        state['class_name_aliases'] = transfer['aliases']
        state['class_transfer'] = transfer
        if transfer['aliases'] and not resume:
            state['class_transfer_check'] = verify_person_transfer(model, cfg['classes'])
        state['pretrained_parameter_count'] = sum(p.numel() for p in model.model.parameters())
        image_size = cfg['training']['imgsz']
        state[f'pretrained_gflops_{image_size}'] = float(get_flops(model.model, imgsz=image_size))
        write_json(directory/'训练状态.json', state)
        policy = cfg.get('budget_policy')
        factory=trainer_class(cfg['training']['batch'],policy,cfg.get('record_epoch_timing',False))
        extra={}
        if local:
            from .detector_local_training import rich_trainer_class
            from .detector_local_checkpoints import carry_committed_logs
            local={**local,'save_dir':str(directory/'训练')}
            if resume:
                destination=directory/'训练';destination.mkdir(parents=True)
                carry_committed_logs(local['resume_training_directory'],destination,local['resume_epoch'],
                                     {'逐批次优化尝试.csv':local['resume_batch_attempts'],
                                      '逐步优化指标.csv':local['resume_applied_updates'],'results.csv':local['resume_epoch']})
                import shutil
                (destination/'weights').mkdir()
                for name,path in [('last.pt',resume),('best.pt',local['resume_best_checkpoint'])]:
                    shutil.copy2(path,destination/'weights'/name)
                extra['resume']=str(resume)
            factory=rich_trainer_class(cfg['training']['batch'],policy,local)
            if local.get('controlled_trial'):
                from .detector_controlled_trial import validate_trial, controlled_trainer_class
                validate_trial(cfg, family, seed)
                factory=controlled_trainer_class(cfg['training']['batch'],policy,local)
        model.train(trainer=factory,data=str(Path(data['root'])/'dataset.yaml'),
                    device=device,seed=seed,project=str(directory),name='训练',exist_ok=bool(local),
                    plots=bool(local),save=True,save_period=-1 if local else cfg.get('checkpoint_period',1),val=True,pretrained=True,
                    **cfg['training'],**extra)
        selected = 'best.pt' if policy else 'last.pt'
        checkpoint = directory/'训练'/'weights'/selected
        if not checkpoint.is_file():
            raise FileNotFoundError('训练未产生'+selected)
        if policy:
            import json
            from .detector_stopping import replay_stopping
            trace = [json.loads(line) for line in (directory/'训练/早停判定.jsonl').read_text(encoding='utf-8').splitlines()]
            if local and local.get('controlled_trial'):
                from .detector_controlled_trial import controlled_termination
                state['termination'] = controlled_termination(trace, policy, cfg['training']['epochs'],
                                                            local['controlled_trial']['stop_after_epoch'])
            else:
                state['termination'] = replay_stopping(trace, policy, cfg['training']['epochs'])
            state['checkpoint_rule'] = 'native_model_val_best_fitness'
            state['last_checkpoint'] = str(directory/'训练/weights/last.pt')
            state['last_checkpoint_sha256'] = sha256(state['last_checkpoint'])
        state['amp_requested'] = cfg['training']['amp']
        state['amp_actual'] = bool(model.trainer.amp)
        if state['amp_actual'] != state['amp_requested']:
            raise RuntimeError('实际AMP与冻结配方不同，拒绝混比')
        state['parameter_count'] = sum(p.numel() for p in model.trainer.model.parameters())
        state[f'gflops_{image_size}'] = float(get_flops(model.trainer.model, imgsz=image_size))
        state.update(status='paused_at_declared_epoch' if local and local.get('controlled_trial') else 'completed',
                     finished_at=now(), checkpoint=str(checkpoint),
                     checkpoint_sha256=sha256(checkpoint),
                     peak_gpu_allocated_mib=torch.cuda.max_memory_allocated()/2**20)
        if local:
            from .detector_local_gallery import detection_gallery
            state['fixed_operating_point_diagnostics']=detection_gallery(cfg,directory/'训练')
    except BaseException as exc:
        state.update(status='failed', finished_at=now(), error=repr(exc))
        raise
    finally:
        write_json(directory/'训练状态.json', state)
        if cfg.get('local_profile'):
            from .detector_local_visuals import comprehensive_plots,normalize_native_images
            training_directory=directory/'训练';training_directory.mkdir(parents=True,exist_ok=True)
            comprehensive_plots(training_directory,cfg['local_profile']['plot_points_per_page'])
            normalize_native_images(training_directory)
        else:training_plots(directory/'训练')
    return state


def run_training_matrix(cfg):
    pairs = validate_matrix(cfg)
    _, data = load_index(cfg)
    root = Path(cfg['output_root'])/'02_运行产物'/('n17_train_'+uuid.uuid4().hex)
    root.mkdir(parents=True)
    state = {'run_id': root.name, 'started_at': now(), 'status': 'running',
             'config_sha256': cfg['_config_sha256'], 'data_index_sha256': data['index_sha256'], 'runs': []}
    (root/'冻结矩阵配置.yaml').write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding='utf-8')
    write_json(root/'训练矩阵.json', state)
    for family, seed in pairs:
        directory = root/family/('seed_'+str(seed))
        directory.parent.mkdir(parents=True, exist_ok=True)
        log = directory.parent/(directory.name+'_控制台.txt')
        command = [sys.executable, str(PROJECT_ROOT/'scripts/train_detector.py'), '--config', cfg['_config_path'],
                   '--family', family, '--seed', str(seed), '--output', str(directory)]
        print(f'N17开始 {family} seed={seed} epochs={cfg["training"]["epochs"]} batch={cfg["training"]["batch"]}', flush=True)
        with log.open('w', encoding='utf-8') as f:
            result = subprocess.run(command, stdout=f, stderr=subprocess.STDOUT,
                                    env={**os.environ, 'PYTHONIOENCODING': 'utf-8', 'PYTHONUTF8': '1'})
        status_path = directory/'训练状态.json'
        row = read_json(status_path) if status_path.exists() else {'family': family, 'seed': seed,
                                                                 'status': 'failed', 'error': 'worker退出且缺状态'}
        row['directory'] = str(directory)
        row['returncode'] = result.returncode
        state['runs'].append(row)
        write_json(root/'训练矩阵.json', state)
        print(f'N17结束 {family} seed={seed} status={row["status"]} log={log}', flush=True)
    state.update(status='completed' if all(r['status'] == 'completed' for r in state['runs']) else 'failed', finished_at=now())
    write_json(root/'训练矩阵.json', state)
    return root
