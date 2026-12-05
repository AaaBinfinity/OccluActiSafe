import copy
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock, patch

from occluactisafe.experiments import detector_site_quality_training as quality
from occluactisafe.experiments.run_store import read_json, sha256, write_json


class QualityTrainingTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()

    def test_seed_specific_source_and_common_recipe(self):
        env=dict(gpu={'uuid':'GPU'},source={'source_fingerprint_sha256':'src'},font_path='f',
                 input_verification={'source_index_sha256':'idx'})
        recipes=set()
        for seed in quality.site.SEEDS:
            baseline=dict(seed=seed,weight_sha256=f'weight{seed}',q=.45)
            cfg=quality.config_for(quality.site.settings(seed),env,{'index_sha256':'index'},self.root,baseline)
            expected=dict(epochs=25,batch=2,nbs=2,workers=2,amp=True,optimizer='SGD',lr0=.0003,imgsz=1280,patience=5)
            self.assertEqual({k:cfg['training'][k] for k in expected},expected)
            self.assertEqual(cfg['budget_policy']['minimum_epochs'],3)
            self.assertEqual(cfg['budget_policy']['minimum_improvement'],.002)
            self.assertEqual(cfg['quality_training']['baseline'],baseline)
            self.assertNotIn('resume_checkpoint',cfg['local_profile'])
            recipes.add(cfg['local_profile']['recipe_sha256'])
        self.assertEqual(len(recipes),1)

    def test_full_transfer_detects_backbone_head_and_buffer_changes(self):
        import torch
        class Toy(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.model=torch.nn.ModuleList([torch.nn.BatchNorm1d(2),torch.nn.Linear(2,len(quality.CLASSES))])
                self.model[-1].nc=len(quality.CLASSES)
                self.names=dict(enumerate(quality.CLASSES))
        original=Toy()
        proof=quality.transfer_proof(original,copy.deepcopy(original),quality.CLASSES)
        self.assertEqual(proof['verified_state_tensors'],len(original.state_dict()))
        self.assertEqual(proof['head_keys'],['model.1.bias','model.1.weight'])
        for key in ('model.0.weight','model.1.bias','model.0.num_batches_tracked'):
            changed=copy.deepcopy(original)
            changed.state_dict()[key].add_(1)
            with self.subTest(key=key), self.assertRaisesRegex(ValueError,'张量不同'):
                quality.transfer_proof(original,changed,quality.CLASSES)
        changed=copy.deepcopy(original)
        changed.names[1]='other'
        with self.assertRaisesRegex(ValueError,'类别'):
            quality.transfer_proof(original,changed,quality.CLASSES)

    def test_actual_callback_order_records_ties_and_plateau(self):
        from occluactisafe.experiments import detector_local_training,detector_site_quality
        folder=self.root
        class FakeTrainer:
            def validate(self):
                self.best_fitness=.9999  # 原生fitness不能改变Q记录
                return {},.9999
            def save_model(self):
                best=self.epoch+1 if self._quality_new_best else self.stopper.best_epoch
                write_json(folder/'检查点状态.json',dict(epoch=self.epoch+1,last_sha256=str(self.epoch+1),best_sha256=str(best)))
                return True
        with patch.object(detector_local_training,'rich_trainer_class',return_value=FakeTrainer), \
                patch.object(detector_site_quality,'quality_from_validator',side_effect=[.501,.501,.503,.503,.503,.503,.503,.503]):
            trainer=quality.quality_trainer(2,{},dict(q=.5))()
            trainer.stopper=quality.Stopper(.5,folder/'早停判定.jsonl')
            trainer.validator=Mock()
            trainer.save_dir=folder
            for i in range(8):
                trainer.epoch=i
                metrics,trainer.fitness=trainer.validate()
                self.assertEqual(metrics['quality/Q'],trainer.fitness)
                self.assertEqual(metrics['quality/native_fitness'],.9999)
                self.assertEqual(trainer.stopper(i+1,trainer.fitness),i==7)
                trainer.save_model()
            trail=[json.loads(s) for s in (folder/'质量检查点轨迹.jsonl').read_text('utf8').splitlines()]
            self.assertEqual([r['retained_new_best'] for r in trail],[True,False,True,False,False,False,False,False])
            self.assertEqual(trail[-1]['best_epoch'],3)
            self.assertAlmostEqual(trainer.best_fitness,.503)

    def test_unverified_baseline_cannot_start_quality_training(self):
        job=self.root/'seed_17'
        write_json(job/'专项训练任务.json',{'status':'completed','weights':{'best_sha256':'fake'}})
        write_json(job/'专项训练审计.json',{'weights':{'best_sha256':'different'}})
        with patch.object(quality.site,'audit',return_value={'wrong':'fixture'}), self.assertRaisesRegex(ValueError,'已审计'):
            quality.baseline_reference(self.root,17)

    def test_other_seeds_require_pilot_extension_bound_to_audit(self):
        quality.require_extension(self.root,17)
        proof=self.root/quality.GROUP/'seed_17/专项训练审计.json'
        write_json(proof,dict(status='passed',best_epoch_q=.505,baseline_q=.5,weights={'best_sha256':'pilot'}))
        decision=self.root/'quality_evaluation/开发种子17扩展决定.json'
        approved=dict(seed=17,status='completed',allowed=True,extend_29_43=True,delta_decimal='0.005',
                      warm_best_sha256='pilot',warm_audit_sha256=sha256(proof))
        for seed in (29,43):
            write_json(decision,approved)
            quality.require_extension(self.root,seed)
            for changes in ({'allowed':False},{'delta_decimal':'.00501'},{'warm_audit_sha256':'wrong'}):
                write_json(decision,dict(approved,**changes))
                with self.subTest(changes=changes,seed=seed), self.assertRaisesRegex(ValueError,'扩展门槛'):
                    quality.require_extension(self.root,seed)

    def test_changed_split_and_failed_attempt_do_not_spawn_worker(self):
        opts=dict(OUTPUT_ROOT=self.root)
        study=self.root/'02_运行产物'/quality.site.STUDY
        split=study/'partition/split.json'
        write_json(split,{'fixture':True})
        with patch.object(quality.site,'settings',return_value=opts),patch.object(quality,'baseline_reference') as baseline, \
                patch.object(quality.site,'train_worker') as train:
            with self.assertRaisesRegex(ValueError,'划分 SHA'):
                quality.run('train',17)
            baseline.assert_not_called()
            status=study/quality.GROUP/'seed_17/专项训练任务.json'
            write_json(status,dict(status='failed',error='原始故障'))
            digest=sha256(status)
            with patch.object(quality.site,'SPLIT_SHA',sha256(split)),self.assertRaisesRegex(ValueError,'不重放'):
                quality.run('train',17)
            train.assert_not_called()
            self.assertEqual(sha256(status),digest)
