"""N17 追加训练的逐类验证质量、学习平台期与真实双权重审计。"""
from decimal import Decimal
import json
import math
from numbers import Integral
from pathlib import Path

from .detector_local_checkpoints import verify_checkpoint
from .run_store import read_json, sha256


PRIMARY = ('vehicle', 'pedestrian', 'cyclist')
MIN_EPOCHS = 3
PATIENCE = 5
MIN_DELTA = Decimal('0.002')


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _rate(value):
    _require(type(value) in (int,float) and math.isfinite(value) and 0<=value<=1, 'AP或Q须为[0,1]有限实数')
    return float(value)


def _primary(classes):
    rows = {}
    for item in classes:
        name = item['name']
        if name in PRIMARY:
            _require(name not in rows and type(item['class_id']) is int and item['class_id']==PRIMARY.index(name)
                     and type(item['gt']) is int and item['gt']>0 and item['valid'] is True,
                     '三类中有重复/错位的类别、缺失GT或无效原值')
            _rate(item['ap50'])
            _rate(item['ap50_95'])
            rows[name]=item
    _require(set(rows)==set(PRIMARY),'缺少三类完整原生验证原值')
    return rows


def quality_score(classes):
    """Q = 0.5×行人AP50 + 0.5×车辆、行人、骑行者等权平均AP50:95。"""
    rows = _primary(classes)
    macro = math.fsum(rows[c]['ap50_95'] for c in PRIMARY)/3
    return (rows['pedestrian']['ap50']+macro)/2


def quality_from_validator(validator):
    """复用相同一次原生验证已算出的逐类指标，不调用模型。"""
    metrics = validator.metrics
    _require(all(isinstance(i,Integral) and not isinstance(i,bool) for i in metrics.box.ap_class_index),
             '原生AP类别索引必须为整数')
    indices = [int(i) for i in metrics.box.ap_class_index]
    _require(len(indices)==len(set(indices)),'原生AP类别索引重复')
    records = []
    for pos,index in enumerate(indices):
        name = metrics.names[index]
        if name in PRIMARY:
            gt = metrics.nt_per_class[index]
            _require(isinstance(gt,Integral) and not isinstance(gt,bool),'原生GT分母必须为整数')
            records.append(dict(name=name,class_id=index,gt=int(gt),valid=True,
                                ap50=float(metrics.box.ap50[pos]),ap50_95=float(metrics.box.ap[pos])))
    return quality_score(records)


class QualityMonitor:
    """基线是epoch 0显著进步锚点。warm训练的首个真实验证为epoch 1。"""
    def __init__(self, baseline_q):
        self.baseline_q = self.anchor_q = _rate(baseline_q)
        self.anchor_epoch = self.best_epoch = self.epoch = 0
        self.best_fitness = None
        self.stop = self.possible_stop = False

    def observe(self, epoch, q):
        _require(not self.stop and type(epoch) is int and epoch==self.epoch+1,'轮次重复、缺失或已触发早停')
        q = _rate(q)
        improved = self.best_fitness is None or q>self.best_fitness
        significant = Decimal(str(q))-Decimal(str(self.anchor_q)) >= MIN_DELTA
        if improved:
            self.best_epoch,self.best_fitness = epoch,q
        if significant:
            self.anchor_epoch,self.anchor_q = epoch,q
        self.epoch = epoch
        wait = epoch-self.anchor_epoch
        self.stop = epoch>=MIN_EPOCHS and wait>=PATIENCE
        self.possible_stop = epoch+1>=MIN_EPOCHS and wait+1>=PATIENCE
        return dict(epoch=epoch,q=q,fitness=q,best_fitness=self.best_fitness,best_epoch=self.best_epoch,
                    retained_new_best=improved,baseline_q=self.baseline_q,anchor_epoch=self.anchor_epoch,
                    anchor_q=self.anchor_q,significant_improvement=significant,epochs_without_improvement=wait,
                    possible_stop=self.possible_stop,stop=self.stop)


def _lines(path):
    with path.open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream]


def _checkpoint_identity(path):
    # 调用者已核对本机自建检查点的字节SHA。mmap按需读取元数据，不复制大模型的两个优化器状态。
    import torch
    checkpoint = torch.load(path,map_location='cpu',weights_only=False,mmap=True)
    local = checkpoint['n17_local']
    _require(type(checkpoint['epoch']) is int and type(local['epoch']) is int
             and checkpoint['epoch']+1==local['epoch'], 'checkpoint内置轮次不一致')
    return dict(epoch=local['epoch'],seed=local['seed'],quality=_rate(checkpoint['train_metrics']['fitness']),
                best_fitness=_rate(checkpoint['best_fitness']))


def audit_quality(training, baseline_classes, *, max_epochs, expected_seed=None):
    """据全量原值重播选权/早停，并核实独立best与last文件的字节、轮次、seed及当轮Q。"""
    _require(type(max_epochs) is int and max_epochs>=MIN_EPOCHS,'训练上限小于冻结最少轮数')
    training = Path(training)
    directory = training/'逐轮验证原值'
    quality_log,check_log,index_path = (training/p for p in ('早停判定.jsonl','质量检查点轨迹.jsonl','逐轮分类验证指标.jsonl'))
    raw_index,quality_records,checkpoints = map(_lines,(index_path,quality_log,check_log))
    total = len(raw_index)
    _require(MIN_EPOCHS<=total<=max_epochs and len(quality_records)==len(checkpoints)==total,
             '训练轮数、原生分类索引、质量轨迹或检查点轨迹不完整')
    expected_files={f'第{i:04d}轮.json' for i in range(1,total+1)}
    _require({p.name for p in directory.glob('第*轮.json')}==expected_files,'逐轮验证原件集合与训练轮数不同')
    baseline = _primary(baseline_classes)
    monitor = QualityMonitor(quality_score(baseline_classes))
    best_hash = None
    for epoch,(indexed, quality, published) in enumerate(zip(raw_index,quality_records,checkpoints),1):
        path=directory/f'第{epoch:04d}轮.json'
        raw=read_json(path)
        _require(raw['phase']=='epoch' and raw['epoch']==indexed['epoch']==epoch and indexed['sha256']==sha256(path)
                 and raw['classes']==indexed['classes'], '逐轮分类指标原值/轮次或来源SHA不符')
        classes=_primary(raw['classes'])
        _require(all(classes[c]['gt']==baseline[c]['gt'] for c in PRIMARY),'质量比较的开发集三类GT分母不相同')
        expected=monitor.observe(epoch,quality_score(raw['classes']))
        _require(all(k in quality and quality[k]==v for k,v in expected.items()),'实际早停或最优轮选择与质量轨迹不符')
        _require(published['epoch']==epoch and published['q']==expected['q']
                 and published['best_epoch']==monitor.best_epoch and published['retained_new_best'] is expected['retained_new_best'],
                 '逐轮双权重发布未按同分优先最早轮的Q选择')
        if expected['retained_new_best']:
            best_hash=published['last_sha256']
        _require(best_hash==published['best_sha256'] and isinstance(best_hash,str) and len(best_hash)==64,
                 '历轮best未保留选中轮的真实检查点SHA')
    _require(monitor.stop or total==max_epochs,'未达准停条件或预算上限却提前结束')
    state=verify_checkpoint(training)
    weights=training/'weights'
    _require({p.name for p in weights.iterdir()}=={'last.pt','best.pt'} and state['status']=='completed'
             and state['epoch']==total and state['last_sha256']==checkpoints[-1]['last_sha256']
             and state['best_sha256']==best_hash,'双权重文件或最终发布签名不符')
    best=_checkpoint_identity(weights/'best.pt')
    last=_checkpoint_identity(weights/'last.pt')
    _require(best['epoch']==monitor.best_epoch and last['epoch']==total and best['quality']==monitor.best_fitness
             and best['best_fitness']==last['best_fitness']==monitor.best_fitness
             and last['quality']==quality_records[-1]['q'] and best['seed']==last['seed']
             and (expected_seed is None or last['seed']==expected_seed),'双检查点内置轮次、Q或seed不符')
    final_path=directory/'最佳权重验证.json'
    recheck=read_json(final_path)
    _require(recheck['phase']=='best_checkpoint' and recheck['epoch']==total
             and all(r['gt']==baseline[k]['gt'] for k,r in _primary(recheck['classes']).items()),
             '最佳权重复验来源、完成轮数或GT分母不符')
    prefer_new=monitor.best_fitness>monitor.baseline_q
    return dict(baseline_q=monitor.baseline_q,trained_best_q=monitor.best_fitness,trained_best_epoch=monitor.best_epoch,
                selected_source='refinement' if prefer_new else 'baseline',
                selected_q=max(monitor.baseline_q,monitor.best_fitness),actual_epochs=total,max_epochs=max_epochs,
                stop_reason='quality_plateau' if monitor.stop else 'epoch_limit',seed=last['seed'],
                weights={k:state[k] for k in ('last_sha256','best_sha256')},
                best_recheck_q=quality_score(recheck['classes']),baseline_gt={k:v['gt'] for k,v in baseline.items()},
                source_sha256={p.name:sha256(p) for p in (quality_log,check_log,index_path,final_path)})
