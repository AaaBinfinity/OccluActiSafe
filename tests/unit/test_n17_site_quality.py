from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from occluactisafe.experiments.detector_site_quality import (
    PRIMARY, QualityMonitor, audit_quality, quality_from_validator, quality_score)
from occluactisafe.experiments.run_store import sha256


def native(q):
    return [dict(class_id=i,name=c,gt=100+i,ap50=q,ap50_95=q,valid=True) for i,c in enumerate(PRIMARY)]


def write(path, data):
    path.write_text(json.dumps(data),encoding='utf-8')


def lines(path, records):
    path.write_text(''.join(json.dumps(row)+'\n' for row in records),encoding='utf-8')


class SiteQualityTests(unittest.TestCase):
    def test_equal_class_weights_and_existing_validator_ignores_extra_class(self):
        raw=native(.6)
        raw[0]['ap50_95'],raw[1]['ap50_95'],raw[2]['ap50_95']=.9,.4,.2
        raw[1]['ap50']=.7
        self.assertEqual(quality_score(raw),(.7+.5)/2)
        validator=SimpleNamespace(metrics=SimpleNamespace(names={0:'vehicle',1:'pedestrian',2:'cyclist',4:'traffic_cone'},
            nt_per_class=[100,101,102,0,13],box=SimpleNamespace(ap_class_index=[2,4,0,1],
            ap50=[.6,None,.6,.7],ap=[.2,None,.9,.4])))
        self.assertEqual(quality_from_validator(validator),quality_score(raw))
        for mutate in (lambda r:r[1].update(gt=0),lambda r:r.pop(0),lambda r:r[0].update(valid=False),
                       lambda r:r[1].update(ap50=float('nan')),lambda r:r[2].update(ap50_95=1.0001),
                       lambda r:r[0].update(class_id=2),lambda r:r.append(r[2])):
            invalid=native(.5)
            mutate(invalid)
            with self.assertRaises(ValueError):
                quality_score(invalid)

    def test_baseline_epoch_zero_and_first_training_epoch_counts(self):
        monitor=QualityMonitor(.6)
        states=[monitor.observe(i,value) for i,value in enumerate([.55,.59,.601,.60,.601],1)]
        self.assertFalse(any(s['stop'] for s in states[:-1]))
        self.assertTrue(states[3]['possible_stop'])
        self.assertTrue(states[4]['stop'])
        self.assertEqual(states[4]['anchor_epoch'],0)
        self.assertEqual(states[4]['best_epoch'],3)
        self.assertFalse(states[4]['retained_new_best'])
        with self.assertRaisesRegex(ValueError,'已触发'):
            monitor.observe(6,.7)

    def test_inclusive_significant_delta_and_subdelta_best_do_not_reset_patience(self):
        monitor=QualityMonitor(.6)
        self.assertFalse(monitor.observe(1,.601)['significant_improvement'])
        self.assertTrue(monitor.observe(2,.602)['significant_improvement'])
        self.assertEqual(monitor.observe(3,.603)['anchor_epoch'],2)
        for i in (4,5,6):
            self.assertFalse(monitor.observe(i,.60)['stop'])
        self.assertTrue(monitor.observe(7,.6029)['stop'])
        self.assertEqual(monitor.best_epoch,3)
        with self.assertRaises(ValueError):
            QualityMonitor(.0).observe(2,.5)

    def check_fixture(self, root, qs, baseline):
        import torch
        raw_dir=root/'逐轮验证原值'
        raw_dir.mkdir()
        weights=root/'weights'
        weights.mkdir()
        monitor=QualityMonitor(baseline)
        index,decisions,receipts=[],[],[]
        for epoch,q in enumerate(qs,1):
            classes=native(q)
            row=monitor.observe(epoch,quality_score(classes))
            path=raw_dir/f'第{epoch:04d}轮.json'
            write(path,dict(epoch=epoch,phase='epoch',classes=classes))
            index.append(dict(epoch=epoch,classes=classes,sha256=sha256(path)))
            stream=BytesIO()
            torch.save(dict(epoch=epoch-1,n17_local={'epoch':epoch,'seed':17},best_fitness=row['best_fitness'],
                            train_metrics={'fitness':row['q']},ema=torch.tensor([epoch])),stream)
            (weights/'last.pt').write_bytes(stream.getvalue())
            if row['retained_new_best']:
                (weights/'best.pt').write_bytes(stream.getvalue())
            decisions.append(row)
            receipts.append(dict(epoch=epoch,q=row['q'],best_epoch=row['best_epoch'],retained_new_best=row['retained_new_best'],
                                 last_sha256=sha256(weights/'last.pt'),best_sha256=sha256(weights/'best.pt')))
        lines(root/'逐轮分类验证指标.jsonl',index)
        lines(root/'早停判定.jsonl',decisions)
        lines(root/'质量检查点轨迹.jsonl',receipts)
        final=dict(status='completed',epoch=len(qs),**{k:receipts[-1][k] for k in ('last_sha256','best_sha256')})
        write(root/'检查点状态.json',final)
        write(root/'检查点发布事务.json',final)
        write(raw_dir/'最佳权重验证.json',dict(epoch=len(qs),phase='best_checkpoint',classes=native(.501)))
        return decisions,receipts

    def test_real_checkpoint_epoch_proof_tie_keeps_baseline_and_recheck_separate(self):
        with TemporaryDirectory() as d:
            root=Path(d)
            self.check_fixture(root,[.6,.58,.6,.59,.595],.6)
            audit=audit_quality(root,native(.6),max_epochs=20,expected_seed=17)
            self.assertEqual((audit['trained_best_epoch'],audit['selected_source'],audit['actual_epochs']),(1,'baseline',5))
            self.assertEqual(audit['best_recheck_q'],.501)
            self.assertEqual(audit['stop_reason'],'quality_plateau')
            with self.assertRaisesRegex(ValueError,'seed'):
                audit_quality(root,native(.6),max_epochs=20,expected_seed=29)

    def test_cap_selects_actual_top_and_rejects_wrong_best_publication(self):
        with TemporaryDirectory() as d:
            root=Path(d)
            _,rows=self.check_fixture(root,[.59,.61,.608],.6)
            best=audit_quality(root,native(.6),max_epochs=3)
            self.assertEqual((best['selected_source'],best['trained_best_epoch'],best['stop_reason']),('refinement',2,'epoch_limit'))
            with self.assertRaisesRegex(ValueError,'提前结束'):
                audit_quality(root,native(.6),max_epochs=20)
            rows[-1]['best_sha256']=rows[-1]['last_sha256']
            lines(root/'质量检查点轨迹.jsonl',rows)
            with self.assertRaisesRegex(ValueError,'真实检查点'):
                audit_quality(root,native(.6),max_epochs=3)
