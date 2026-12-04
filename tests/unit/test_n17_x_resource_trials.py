"""只用机制夹具检验选择、预算、防重票据和回调。不启动 CUDA 训练。"""
from pathlib import Path
import tempfile
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from occluactisafe.experiments import detector_x_resource_trials as trials


def rows():
    return [dict(model=m,batch=b,status='passed',steady_images_per_second={1:10,2:13,4:14}[b],
                 epoch_seconds={1:15,2:14,4:13}[b],gpu_samples=20,minimum_ram_mib=1536,
                 peak_driver_mib=14336,mean_gpu_utilization=65) for m,b in trials.CASES]


class SelectionTests(unittest.TestCase):
    def test_both_faster(self):
        self.assertEqual(trials.selection(rows())['selected_batch'],4)

    def test_weaker_family_matters(self):
        r=rows()
        r[-1]['steady_images_per_second']=11
        self.assertEqual(trials.selection(r)['selected_batch'],2)

    def test_tie_takes_small_batch(self):
        r=rows()
        r[2]['steady_images_per_second']=13
        self.assertEqual(trials.selection(r)['selected_batch'],2)

    def test_each_gate(self):
        for changes in ({'epoch_seconds':15},{'steady_images_per_second':10},{'gpu_samples':19},
                        {'minimum_ram_mib':1535.9},{'peak_driver_mib':14336.01},
                        {'epoch_seconds':float('nan')},{'status':'failed'}):
            r=rows()
            r[2].update(changes)
            with self.subTest(changes=changes):
                self.assertEqual(trials.selection(r)['selected_batch'],2)

    def test_failed_baseline_and_no_promotion(self):
        r=rows()
        r[3]['status']='failed'
        self.assertIsNone(trials.selection(r)['selected_batch'])
        r=rows()
        for row in r:
            if row['batch']>1:row['epoch_seconds']=16
        self.assertEqual(trials.selection(r)['status'],'baseline_retained')

    def test_only_resource_and_speed_matter(self):
        r=rows()
        before=trials.selection(r)
        for row in r:
            row.update(map50=1.0 if row['batch']==2 else .01,mean_gpu_utilization=5.0 if row['batch']==4 else 99)
        self.assertEqual(trials.selection(r)['selected_batch'],before['selected_batch'])

    def test_missing_or_duplicate(self):
        r=rows()
        for invalid in (r[:-1],r[:-1]+[r[0]],r+[r[0]]):
            with self.assertRaises(ValueError):trials.selection(invalid)


class EntryTests(unittest.TestCase):
    def test_historical_plan_and_current_commit_are_independent(self):
        old_plan={'model':'YOLOv8n','seeds':[17],'action':'train',
                  'source':{'source_fingerprint_sha256':trials.SOURCE}}
        current={'source_commit':'1'*40, 'source_fingerprint_sha256':'2'*64,'protected_files':{}}
        with (patch.object(trials,'sha256',return_value=trials.BASELINE_PLAN_SHA),
              patch.object(trials,'read_json',return_value=old_plan),
              patch('occluactisafe.experiments.source_version.source_info',return_value=current)):
            with patch.object(trials,'EXPECTED',None):
                self.assertEqual(trials.check_source()['source_fingerprint_sha256'],'2'*64)
            with patch.object(trials,'EXPECTED','f'*64):
                with self.assertRaises(ValueError):trials.check_source()
            with patch.object(trials,'sha256',return_value='f'*64):
                with self.assertRaises(ValueError):trials.check_source()

    def test_normal_import_ignores_cli_and_does_not_read_site_config(self):
        code = ("import sys; sys.path.insert(0,sys.argv[1]);"
                "sys.argv=['unrelated','--repo','invalid-repo'];"
                "from unittest.mock import patch;"
                "p=patch('occluactisafe.experiments.detector_local.local_options',side_effect=AssertionError);"
                "p.start();from occluactisafe.experiments import detector_x_resource_gate,detector_x_resource_trials;"
                "assert detector_x_resource_trials.NODE is None")
        with tempfile.TemporaryDirectory() as cwd:
            run=subprocess.run([sys.executable,'-I','-B','-c',code,str(trials.REPO/'src')],cwd=cwd,
                               capture_output=True,text=True)
            self.assertEqual(run.returncode,0,run.stderr)

    def test_formal_entry_rejects_unfrozen_worker(self):
        with patch.object(trials,'bind_paths'),patch.object(trials,'ROOT',Path(trials.__file__).parent):
            with self.assertRaisesRegex(ValueError,'只允许本次冻结'):
                trials.main(['--worker','YOLOv8x','1'])


class BudgetTests(unittest.TestCase):
    def setUp(self):
        self.area=tempfile.TemporaryDirectory()
        self.addCleanup(self.area.cleanup)
        self.log=Path(self.area.name)/'曝光.jsonl'
        self.b=trials.Budget([dict(role='train',image='a.jpg'),dict(role='train',image='b.jpg'),
                              dict(role='model_val',image='v.jpg')])

    def test_same_val_images_once_per_phase(self):
        for phase,files in [('train',['a.jpg','b.jpg']),('epoch',['v.jpg']),('best_checkpoint',['v.jpg'])]:
            self.b.consume(phase,files,self.log)
        self.assertEqual(self.b.seen,self.b.expected)

    def test_guard_before_computation(self):
        self.b.consume('train',['a.jpg'],self.log)
        for phase,files in [('train',['a.jpg']),('train',['b.jpg','b.jpg']),('test',['v.jpg']),('train',['v.jpg'])]:
            with self.assertRaises(ValueError):self.b.consume(phase,files,self.log)
        self.assertEqual(len(self.log.read_text('utf-8').splitlines()),1)

    def test_ticket_is_exclusive(self):
        trials.issue(self.log,{'limit':512})
        with self.assertRaises(FileExistsError):trials.issue(self.log,{'limit':1024})

    def test_oom_retry_block_and_val_account(self):
        class Validator:
            _n17_phase='epoch'
            def preprocess(self,data):return data
        class Trainer:
            epoch=0
            _oom_retries=0
            def add_callback(self,*args):pass
            def preprocess_batch(self,data):return data
            def get_validator(self):return Validator()
        with patch.dict('sys.modules',torch=SimpleNamespace(cuda=SimpleNamespace(synchronize=lambda:None))):
            factory=trials.measured_trainer(lambda *args:Trainer,Path(self.area.name),self.b,
                                            SimpleNamespace(check=lambda:None),[])
            worker=factory(1,None,None)()
            worker.begin(worker)
            self.assertEqual(worker._oom_retries,3)
            worker.preprocess_batch({'im_file':['a.jpg']})
            with self.assertRaises(ValueError):worker.begin(worker)
            validator=worker.get_validator()
            validator.preprocess({'im_file':['v.jpg']})
            validator._n17_phase='best_checkpoint'
            validator.preprocess({'im_file':['v.jpg']})
            with self.assertRaises(ValueError):validator.preprocess({'im_file':['v.jpg']})


if __name__=='__main__':
    unittest.main(verbosity=2)
