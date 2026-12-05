"""N17 同路口质量微调。从同 seed 已审计的五轮 best.pt 重新初始化优化器。"""
import argparse
from collections import Counter
from decimal import Decimal
import gc
import hashlib
import json
import math
import os
from pathlib import Path

import yaml

from . import detector_site_training as site
from .detector_data import load_config, load_index
from .detector_local import audit_training_outputs, digest
from .detector_local_gallery import detection_gallery
from .detector_local_visuals import comprehensive_plots, normalize_native_images
from .detector_portable import stage_snapshot
from .resolution_trial import CLASSES
from .run_store import append_json, now, read_json, sha256, write_json
from .source_version import source_info


GROUP = 'quality_yolov8x'
EPOCHS, MINIMUM, PATIENCE = 25, 3, 5
DELTA, LR = .002, .0003
POLICY = dict(criterion='pedestrian_ap50_and_three_class_macro_ap50_95', minimum_epochs=MINIMUM,
              patience=PATIENCE, minimum_improvement=DELTA, maximum_epochs=EPOCHS)
require = site.require


def baseline_reference(group, seed):
    from .detector_site_quality import quality_score
    job = group/f'seed_{seed}'
    status = read_json(job/'专项训练任务.json')
    saved = read_json(job/'专项训练审计.json')
    require(status['status']=='completed' and site.audit(job,seed)==saved and status['weights']==saved['weights'],
            '热启动要求同 seed 五轮已审计的实物')
    folder = job/site.MODEL/f'seed_{seed}'/'训练'
    path = folder/'weights/best.pt'
    raw_path = folder/'逐轮验证原值/最佳权重验证.json'
    raw = read_json(raw_path)
    require(raw['phase']=='best_checkpoint' and raw['input_long_side']==1280 and
            sum(raw['padded_tensor_shapes'].values())==site.DEVELOPMENT and
            sha256(path)==saved['weights']['best_sha256'], '五轮 best.pt 或其独立开发复验身份不符')
    return dict(seed=seed,model=site.MODEL,weight_path=str(path),weight_sha256=sha256(path),
                raw_path=str(raw_path),raw_sha256=sha256(raw_path),classes=raw['classes'],q=quality_score(raw['classes']),
                source_fingerprint_sha256=status['source_fingerprint_sha256'],training_audit_sha256=sha256(job/'专项训练审计.json'),
                snapshot_index_sha256=status['snapshot_index_sha256'])


def require_extension(study, seed):
    if seed==17:
        return
    receipt=read_json(study/'quality_evaluation/开发种子17扩展决定.json')
    source=study/GROUP/'seed_17/专项训练审计.json'
    result=read_json(source)
    delta=Decimal(str(result['best_epoch_q']))-Decimal(str(result['baseline_q']))
    require(receipt['status']=='completed' and receipt['seed']==17 and receipt['allowed'] is True and
            receipt['extend_29_43'] is True and delta>=Decimal('.005') and Decimal(receipt['delta_decimal'])==delta
            and receipt['warm_audit_sha256']==sha256(source) and result['status']=='passed' and
            receipt['warm_best_sha256']==result['weights']['best_sha256'], 'seed17 未通过质量组扩展门槛')


def config_for(opts, env, snapshot, job, baseline):
    opts = dict(opts, MAX_EPOCHS=EPOCHS,MIN_EPOCHS=MINIMUM,PATIENCE=PATIENCE,LR0=LR)
    cfg = site.make_config(opts,env,snapshot,job,site.SPLIT_SHA)
    cfg['budget_policy'] = dict(POLICY)
    group_recipe = dict(source='same_seed_five_epoch_best',policy=POLICY,base=cfg['local_profile']['recipe_sha256'],
                        optimizer_restart=True,tie_policy='earliest_actual_epoch',initial_lr=LR)
    cfg['local_profile']['recipe_sha256'] = digest(group_recipe)
    cfg['quality_training'] = dict(baseline=baseline,split_sha256=site.SPLIT_SHA,recipe=group_recipe)
    return cfg


def transfer_proof(source, target, classes):
    """在优化器创建前逐一比对参数、非参数缓冲区、五类检测头及其逐元素值。"""
    import torch
    expected = dict(enumerate(classes))
    require(source.names==target.names==expected, '微调起点或训练模型的类别/顺序不同')
    old,new = source.state_dict(),target.state_dict()
    require(set(old)==set(new) and old, '源模型和实际训练模型的张量集合不同')
    named = dict(target.named_parameters())
    head_keys = {f'model.{len(target.model)-1}.{k}' for k,_ in target.model[-1].named_parameters()}
    require(head_keys and head_keys<=set(named) and target.model[-1].nc==len(classes), '五类检测头不可核验')
    signature = hashlib.sha256()
    for key in sorted(old):
        first,second = old[key].detach().cpu(),new[key].detach().cpu()
        require(first.shape==second.shape and first.dtype==second.dtype and torch.equal(first,second),
                '微调起点张量不同 '+key)
        signature.update(json.dumps([key,str(first.dtype),list(first.shape)]).encode()+b'\0')
        signature.update(first.contiguous().numpy().tobytes())
    return dict(status='passed',classes=list(classes),verified_state_tensors=len(old),
                parameter_tensors=len(named),parameter_elements=sum(v.numel() for v in named.values()),
                trainable_tensors_before_setup=sum(v.requires_grad for v in named.values()),head_keys=sorted(head_keys),
                canonical_state_sha256=signature.hexdigest(),weight_source='native_deployment_ema_promoted_to_fp32')


class Stopper:
    """使用综合质量的无舍入值分别管理最佳权重和显著进步耐心。"""
    def __init__(self, baseline_q, trace):
        from .detector_site_quality import QualityMonitor
        self.monitor = QualityMonitor(baseline_q)
        self.trace = trace
        self.possible_stop = False
        self.best_fitness, self.best_epoch, self.last = None,0,None

    def __call__(self, epoch, fitness):
        decision = self.monitor.observe(epoch,fitness)
        self.best_fitness, self.best_epoch = decision['best_fitness'], decision['best_epoch']
        self.possible_stop = decision['possible_stop']
        self.last = {**decision,'patience':PATIENCE,'minimum_epochs':MINIMUM,'minimum_improvement':DELTA}
        append_json(self.trace,self.last)
        return decision['stop']


def quality_trainer(batch, options, reference):
    import torch
    from .detector_local_training import rich_trainer_class
    from .detector_site_quality import quality_from_validator
    base = rich_trainer_class(batch,None,options)

    class QualityTrainer(base):
        def get_model(self,cfg=None,weights=None,verbose=True):
            require(weights is not None and not self.args.resume, '必须用五轮项目权重热启动')
            result=super().get_model(cfg,weights,verbose)
            proof=transfer_proof(weights,result,CLASSES)
            write_json(self.save_dir/'热启动逐张量核验.json',dict(**proof,weight_sha256=reference['weight_sha256']))
            return result

        def _setup_train(self,*args,**kwargs):
            result=super()._setup_train(*args,**kwargs)
            require(self.start_epoch==0 and not self.resume and type(self.optimizer) is torch.optim.SGD
                    and not self.optimizer.state and self.ema.updates==0 and self.scheduler.last_epoch==-1,
                    '优化器、EMA、调度器或起始轮次承接了旧训练状态')
            trainable={id(p) for p in self.model.parameters() if p.requires_grad}
            optimized={id(p) for g in self.optimizer.param_groups for p in g['params']}
            require(trainable and trainable<=optimized and all(g['initial_lr']==LR for g in self.optimizer.param_groups),
                    '可训练参数未完整纳入新 SGD 或实际学习率不符')
            write_json(self.save_dir/'新优化器核验.json',dict(status='passed',optimizer='SGD',initial_lr=LR,
                optimizer_state_entries=len(self.optimizer.state),scheduler_last_epoch=self.scheduler.last_epoch,
                ema_updates=self.ema.updates,start_epoch=self.start_epoch,trainable_tensors=len(trainable),resume=False))
            self.stopper=Stopper(reference['q'],self.save_dir/'早停判定.jsonl')
            return result

        def validate(self):
            metrics,native=super().validate()
            q=quality_from_validator(self.validator)
            previous=self.stopper.best_fitness
            self._quality_new_best=previous is None or q>previous
            self.best_fitness=q if self._quality_new_best else previous
            metrics.update({'quality/Q':q,'quality/native_fitness':float(native)})
            return metrics,q

        def _handle_nan_recovery(self,epoch):
            require((self.loss is None or self.loss.isfinite().item()) and math.isfinite(self.fitness),
                    '质量微调出现非有限损失或质量值，拒绝自动重放')
            return False

        def save_model(self):
            d=self.stopper.last
            require(d['epoch']==self.epoch+1 and self.fitness==d['q'] and self.best_fitness==d['best_fitness']
                    and self._quality_new_best==d['retained_new_best'], '保存决策和逐轮 Q 不一致')
            require(super().save_model(), '原生权重未成功写入')
            state=read_json(self.save_dir/'检查点状态.json')
            require(state['epoch']==d['epoch'] and state['best_sha256'], '检查点事务未完整提交')
            append_json(self.save_dir/'质量检查点轨迹.jsonl',
                {**{k:d[k] for k in ('epoch','best_epoch','q','retained_new_best')},'last_sha256':state['last_sha256'],
                 'best_sha256':state['best_sha256']})
            return True

    return QualityTrainer


def worker(task_path):
    import torch
    from ultralytics import YOLO, settings as native_settings
    task=read_json(task_path)
    job=Path(task['attempt']).resolve()
    cfg=load_config(job/'冻结配置.yaml')
    seed=task['seed']
    current=read_json(job/'专项训练任务.json')
    starting=cfg['quality_training']['baseline']
    current_source=source_info()
    require(task_path.resolve()==job/'任务参数.json' and job.name==f'seed_{seed}' and job.parent.name==GROUP
            and current['status']=='training' and seed in site.SEEDS and current['seed']==starting['seed']==seed
            and cfg['_config_sha256']==current['config_sha256'] and
            current_source['source_fingerprint_sha256']==current['source_fingerprint_sha256'] and
            torch.cuda.is_available() and str(torch.cuda.get_device_properties(0).uuid)==current['gpu_uuid'],
            '质量训练 worker 的模型、GPU、源码、目录或任务身份不符')
    weight=Path(starting['weight_path'])
    baseline_job=job.parent.parent/site.ROUND/f'seed_{seed}'
    require(weight.resolve()==(baseline_job/site.MODEL/f'seed_{seed}/训练/weights/best.pt').resolve()
            and sha256(weight)==starting['weight_sha256']==current['initial_weight_sha256'], '热启动 best.pt 不符')
    os.environ['OAS_CJK_FONT']=cfg['font_path']
    native_settings.update({k:False for k in ('sync','wandb','mlflow','clearml','comet','neptune','hub','dvclive','tensorboard')
                            if k in native_settings})
    model=YOLO(str(weight))
    require(model.model.names==dict(enumerate(CLASSES)), '起点模型必须已具备五个项目类别')
    # 释放旧检查点的训练状态，保留部署模型载入的权重对象。
    for key in ('optimizer','scaler','n17_local','train_results'):
        model.ckpt.pop(key,None)
    gc.collect()
    parent=job/site.MODEL/f'seed_{seed}'
    parent.mkdir(parents=True,exist_ok=False)
    folder=parent/'训练'
    state=dict(family=site.MODEL,seed=seed,status='training',started_at=now(),config_sha256=cfg['_config_sha256'],
               initial_weight_sha256=starting['weight_sha256'],official_ancestor_sha256=site.ASSETS['yolov8x.pt'],
               data_index_sha256=cfg['dataset_snapshot']['index_sha256'],gpu_uuid=current['gpu_uuid'],
               source_commit=current_source['source_commit'],source_fingerprint_sha256=current_source['source_fingerprint_sha256'])
    write_json(parent/'训练状态.json',state)
    try:
        with site.private_label_cache(job):
            factory=quality_trainer(cfg['training']['batch'],{**cfg['local_profile'],'save_dir':str(folder)},starting)
            model.train(trainer=factory,data=str(Path(cfg['dataset_snapshot']['root'])/'dataset.yaml'),
                        device=0,seed=seed,project=str(parent),name='训练',exist_ok=True,pretrained=True,resume=False,
                        plots=True,save=True,save_period=-1,val=True,**cfg['training'])
        state.update(amp_actual=bool(model.trainer.amp),checkpoint=str(folder/'weights/best.pt'))
        require(state['amp_actual'], '质量微调未实际启用 AMP')
        state['fixed_operating_point_diagnostics']=detection_gallery(cfg,folder)
        state['status']='completed'
    except BaseException as exc:
        state.update(status='failed',error=repr(exc))
        raise
    finally:
        write_json(parent/'训练状态.json',dict(state,finished_at=now()))
        if folder.exists():
            comprehensive_plots(folder,cfg['local_profile']['plot_points_per_page'])
            normalize_native_images(folder)


def audit(job, seed, baseline):
    from .detector_site_quality import audit_quality, quality_score
    cfg=load_config(job/'冻结配置.yaml')
    task=read_json(job/'专项训练任务.json')
    folder=job/site.MODEL/f'seed_{seed}'/'训练'
    state=read_json(folder.parent/'训练状态.json')
    require(task['config_sha256']==cfg['_config_sha256']==state['config_sha256'] and
            cfg['quality_training']['baseline']==baseline and task['initial_weight_sha256']==state['initial_weight_sha256']==baseline['weight_sha256']
            and task['source_fingerprint_sha256']==state['source_fingerprint_sha256'] and
            task['gpu_uuid']==state['gpu_uuid'] and state['status']=='completed' and state['amp_actual'],
            '质量微调实际状态、模型起点、GPU、配置或源码不符')
    require(cfg['budget_policy']==POLICY and cfg['quality_training']['split_sha256']==site.SPLIT_SHA
            and cfg['dataset_snapshot']['index_sha256']==baseline['snapshot_index_sha256']==state['data_index_sha256'],
            '质量微调划分或预算规则改变')
    args=yaml.safe_load((folder/'运行选项.yaml').read_text(encoding='utf8'))
    native=dict(site.NATIVE,epochs=EPOCHS,patience=PATIENCE,lr0=LR)
    require(all(args[k]==v for k,v in native.items()) and args['seed']==seed and
            Path(args['model']).resolve()==Path(baseline['weight_path']).resolve(), '实测质量微调配方不符')
    quality=audit_quality(folder,baseline['classes'],max_epochs=EPOCHS,expected_seed=seed)
    trace=[json.loads(line) for line in (folder/'早停判定.jsonl').read_text(encoding='utf8').splitlines()]
    final=trace[-1]
    termination=dict(actual_epochs=len(trace),maximum_epochs=EPOCHS,best_epoch=final['best_epoch'],best_fitness=final['best_fitness'],
                     stop_reason='early_stopping' if len(trace)<EPOCHS else 'maximum_epochs',criterion=POLICY['criterion'])
    rows,_=load_index(cfg)
    expected=Counter(str(Path(r['image']).resolve()) for r in rows if r['role']=='train')
    verified=audit_training_outputs(cfg,folder,expected,termination)
    for path in [folder/'逐轮验证原值/最佳权重验证.json',*(folder/f'逐轮验证原值/第{i:04d}轮.json' for i in range(1,len(trace)+1))]:
        raw=read_json(path)
        require(raw['input_long_side']==1280 and sum(raw['padded_tensor_shapes'].values())==site.DEVELOPMENT,'开发尺度或分母不符')
    initial,optimizer=(read_json(folder/name) for name in ('热启动逐张量核验.json','新优化器核验.json'))
    require(initial['status']==optimizer['status']=='passed' and initial['weight_sha256']==baseline['weight_sha256']
            and initial['parameter_tensors']>=optimizer['trainable_tensors']>0 and initial['head_keys'] and
            optimizer['optimizer_state_entries']==optimizer['start_epoch']==optimizer['ema_updates']==0, '热启动或重建优化器核验失败')
    return dict(verified,**site.audit_resources(job),quality=quality,baseline_q=baseline['q'],best_epoch=final['best_epoch'],
                best_epoch_q=final['best_fitness'],best_revalidation_q=quality_score(read_json(folder/'逐轮验证原值/最佳权重验证.json')['classes']))


def run(action, seed):
    opts=site.settings(seed)
    study=opts['OUTPUT_ROOT']/'02_运行产物'/site.STUDY
    group=study/GROUP
    job=group/f'seed_{seed}'
    split_path=study/'partition/split.json'
    raw_split=split_path.read_bytes()
    require(hashlib.sha256(raw_split).hexdigest()==site.SPLIT_SHA,'划分 SHA 不符')
    with site.execution_lock(opts['OUTPUT_ROOT']/'.gpu_0.lock'):
        if action=='train':
            require_extension(study,seed)
        baseline=baseline_reference(study/site.ROUND,seed)
        status_file=job/'专项训练任务.json'
        if job.exists() or action=='audit':
            task=read_json(status_file)
            require(task['status']=='completed','保留未完成的质量微调，不重放或自动重试')
            result=audit(job,seed,baseline)
            require(result==read_json(job/'专项训练审计.json') and task['weights']==result['weights'],'质量组审计与封存改变')
            return job
        chosen,dev=site.verify_inputs(opts,json.loads(raw_split))
        env=site.environment(opts)
        if action=='check':
            return dict(status='passed',model=site.MODEL,seed=seed,policy=POLICY,initial_weight_sha256=baseline['weight_sha256'],
                        baseline_q=baseline['q'],gpu=env['gpu'],train_frames=len(chosen)-len(dev),dev_frames=len(dev),training_started=False)
        require(action=='train','未知操作')
        identity=dict(model=site.MODEL,seeds=list(site.SEEDS),parent_round=site.ROUND,split_sha256=site.SPLIT_SHA,
                      policy=POLICY,batch=2,nbs=2,imgsz=1280,lr0=LR,optimizer='SGD',source_fingerprint=env['source']['source_fingerprint_sha256'],
                      gpu_uuid=env['gpu']['uuid'],initialization='audited_same_seed_five_epoch_best')
        shared=group/'专项配方身份.json'
        if shared.exists():
            require(read_json(shared)==identity,'同组不能混用训练源码、GPU 或质量配方')
        else:
            write_json(shared,identity)
        job.mkdir(exist_ok=False)
        task=dict(run_id=GROUP,model=site.MODEL,seed=seed,status='preparing',split_sha256=site.SPLIT_SHA,
                  input_index_sha256=site.INDEX_SHA,started_at=now(),
                  train_frames=len(chosen)-len(dev),dev_frames=len(dev),source_commit=env['source']['source_commit'],
                  source_fingerprint_sha256=identity['source_fingerprint'],gpu_uuid=identity['gpu_uuid'],
                  initial_weight_path=baseline['weight_path'],initial_weight_sha256=baseline['weight_sha256'],
                  official_ancestor_sha256=site.ASSETS['yolov8x.pt'],baseline_q=baseline['q'],maximum_additional_epochs=EPOCHS)
        write_json(status_file,task)
        try:
            write_json(job/'本机环境与输入核验.json',env)
            write_json(job/'五轮热启动来源.json',baseline)
            snapshot=stage_snapshot(opts['INPUT_ROOT'],chosen,job/'冻结数据元信息',train_dev_keys=dev)
            del chosen
            gc.collect()
            require(snapshot['index_sha256']==baseline['snapshot_index_sha256'],'追加训练快照与五轮基线不同')
            cfg=config_for(opts,env,snapshot,job,baseline)
            config_path=job/'冻结配置.yaml'
            config_path.write_text(yaml.safe_dump(cfg,allow_unicode=True,sort_keys=False),encoding='utf8')
            task.update(status='training',config_sha256=sha256(config_path),recipe_sha256=cfg['local_profile']['recipe_sha256'],
                        snapshot_index_sha256=snapshot['index_sha256'],snapshot_manifest_sha256=snapshot['manifest_sha256'])
            write_json(status_file,task)
            params=job/'任务参数.json'
            write_json(params,dict(attempt=str(job),seed=seed))
            site.train_worker(params,job,env,entry='train_n17_site_quality.py')
            result=audit(job,seed,baseline)
            write_json(job/'专项训练审计.json',result)
            task.update(status='completed',weights=result['weights'],best_epoch=result['best_epoch'],best_epoch_q=result['best_epoch_q'])
        except BaseException as exc:
            task.update(status='failed',error=repr(exc))
            raise
        finally:
            write_json(status_file,dict(task,finished_at=now()))
    return job


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--action',choices=('check','train','audit'),default='check')
    parser.add_argument('--seed',choices=site.SEEDS,type=int,default=17)
    parser.add_argument('--worker-task',type=Path,help=argparse.SUPPRESS)
    args=parser.parse_args(argv)
    if args.worker_task:
        worker(args.worker_task)
    else:
        print(json.dumps(run(args.action,args.seed),ensure_ascii=False,default=str),flush=True)
