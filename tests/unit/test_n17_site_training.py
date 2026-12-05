import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import yaml

from occluactisafe.experiments import detector_site_training as site
from occluactisafe.experiments.run_store import sha256, write_json


class SiteTrainingTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        limits = patch.multiple(site, FIT_SPD=1, FIT_CARLA=1, DEVELOPMENT=1)
        limits.start()
        self.addCleanup(limits.stop)
        self.rows = [dict(key=k, role='train', domain=dom, image=k+'.jpg', source_image=k+'.jpg',
                          namespace={'episode_id':k}, image_sha256=k)
                     for k, dom in [('fit', 'SPD'), ('carla', 'CARLA'), ('dev', 'SPD'), ('reserved', 'SPD')]]
        self.split = dict(train_keys=['fit','carla'], dev_keys=['dev'], source_index_sha256=site.INDEX_SHA)

    def test_fixed_three_seeds_and_only_official_initialization(self):
        env = dict(font_path='F', gpu={'uuid':'u'}, source={'source_fingerprint_sha256':'s'},
                   input_verification={'source_index_sha256':'i'})
        recipes = set()
        for seed in site.SEEDS:
            opts = site.settings(seed)
            cfg = site.make_config(opts, env, {'index_sha256':'idx'}, self.root, site.SPLIT_SHA)
            self.assertEqual(opts['model']['weights'], 'yolov8x.pt')
            self.assertEqual(Path(cfg['weights_root']), opts['INPUT_ROOT']/'扩展权重')
            self.assertEqual(cfg['training']['imgsz'], 1280)
            self.assertEqual(cfg['evaluation']['imgsz'], 1280)
            for k in ('batch','nbs','epochs','patience','imgsz','lr0','optimizer','amp','workers'):
                self.assertEqual(cfg['training'][k], site.NATIVE[k])
            self.assertEqual(cfg['budget_policy'], {'criterion':'native_fitness','minimum_epochs':5,'patience':5})
            profile = cfg['local_profile']
            self.assertNotIn('resume_checkpoint', profile)
            self.assertEqual((profile['seed'],profile['validation_workers'],profile['validation_batch'],
                              profile['prefetch_factor'],profile['cpu_threads']), (seed,0,4,1,4))
            recipes.add(profile['recipe_sha256'])
        self.assertEqual(len(recipes), 1)
        with self.assertRaisesRegex(ValueError, 'seed'):
            site.settings(1)

    def test_rejects_changed_domain_role_content_episode_and_duplicate_keys(self):
        for alteration in [dict(domain='CARLA'), dict(role='model_val'), dict(image_sha256='fit'),
                           dict(namespace={'episode_id':'carla'},domain='CARLA'),
                           dict(namespace={'episode_id':'fit'}), dict(key='fit')]:
            with self.subTest(alteration=alteration), self.assertRaises(ValueError):
                site.choose_rows(self.split, [*self.rows[:2], {**self.rows[2], **alteration}])
        with self.assertRaisesRegex(ValueError, '重复'):
            site.choose_rows(dict(self.split, dev_keys=['fit']), self.rows)
        with self.assertRaisesRegex(ValueError, '分母'):
            site.choose_rows(dict(self.split, dev_keys=[]), self.rows)

    def test_only_selected_assets_are_opened_and_sha_checked(self):
        # reserved 的媒体/标注均不存在，索引仍保留它的身份。
        for row in self.rows[:3]:
            for rel, field in zip(site.row_paths(row), ('image_sha256','label_sha256')):
                path = self.root/rel
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(rel, encoding='utf8')
                row[field] = sha256(path)
        index = self.root/'data/逐帧数据索引.jsonl'
        index.write_text(''.join(json.dumps(r)+'\n' for r in self.rows), encoding='utf8')
        weight = self.root/'扩展权重/yolov8x.pt'
        weight.parent.mkdir()
        weight.write_bytes(b'fixture')
        opts = dict(INPUT_ROOT=self.root, model={'weights':weight.name})
        with patch.object(site, 'INDEX_SHA', sha256(index)), patch.dict(site.ASSETS,{weight.name:sha256(weight)}):
            split = dict(self.split, source_index_sha256=sha256(index))
            chosen,dev = site.verify_inputs(opts,split)
            self.assertEqual([r['key'] for r in chosen], ['fit','carla','dev'])
            self.assertEqual(dev, {'dev'})
            weight.write_bytes(b'foreign finetune')
            with self.assertRaisesRegex(ValueError, '官方'):
                site.verify_inputs(opts,split)
            (self.root/site.row_paths(self.rows[2])[1]).write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'SHA 不符 dev'):
                site.verify_inputs(opts,split)

    def test_changed_split_and_previous_failed_run_never_start_worker(self):
        area = self.root/'02_运行产物'/site.STUDY
        split = area/'partition/split.json'
        write_json(split,self.split)
        with patch.object(site, 'settings', return_value={'OUTPUT_ROOT':self.root}), patch.object(site,'environment') as probe:
            with self.assertRaisesRegex(ValueError,'划分 SHA'):
                site.run('train',17)
            path = area/site.ROUND/'seed_17/专项训练任务.json'
            write_json(path, {'status':'failed','note':'保留原始证据'})
            digest = sha256(path)
            with patch.object(site,'SPLIT_SHA',sha256(split)), self.assertRaisesRegex(ValueError,'既有任务未完成'):
                site.run('train',17)
            probe.assert_not_called()
            self.assertEqual(sha256(path),digest)

    def test_worker_uses_only_private_cache_and_restores_native_hook_on_failure(self):
        class Dataset:
            def _load_or_scan_cache(self,path,key):
                return path, key

        task = self.root/'任务参数.json'
        cfg = self.root/'冻结配置.yaml'
        weight = self.root/'yolov8x.pt'
        cfg.write_bytes(b'fixture')
        weight.write_bytes(b'official-fixture')
        write_json(task,dict(family=site.MODEL,seed=17,config=str(cfg),attempt=str(self.root)))
        write_json(self.root/'专项训练任务.json',dict(status='training',initial_weight_path=str(weight),config_sha256=sha256(cfg)))
        original = Dataset._load_or_scan_cache
        def exercise(_):
            for split in ('fit','val'):
                expected = self.root/'本次训练标签缓存'/(hashlib.sha256(split.encode()).hexdigest()+'.cache')
                self.assertEqual(Dataset()._load_or_scan_cache(Path('old-train.cache'),split),(expected,split))
            raise RuntimeError('中断夹具')
        with patch.dict(sys.modules,{'ultralytics.data.dataset': SimpleNamespace(YOLODataset=Dataset)}), \
                patch.dict(site.ASSETS,{'yolov8x.pt':sha256(weight)}), patch.object(site,'worker',side_effect=exercise), \
                self.assertRaisesRegex(RuntimeError,'中断夹具'):
            site.scoped_worker(task)
        self.assertIs(Dataset._load_or_scan_cache,original)

    def test_live_memory_guard_stops_its_owned_process(self):
        process = Mock()
        process.poll.return_value = None
        env = dict(font_path='font',gpu={'uuid':'u'},worker_cuda_visible_devices='0')
        with patch.object(site,'Sampler') as sampler, patch.object(site,'prepare_font_cache'), \
                patch.object(site.subprocess,'Popen',return_value=process), patch.object(site,'stop_worker') as stop:
            sampler.return_value.__enter__.return_value.check.side_effect = ValueError('显存超界')
            with self.assertRaisesRegex(ValueError,'显存超界'):
                site.train_worker(self.root/'任务参数.json',self.root,env)
            stop.assert_called_once_with(process)

    def test_audit_native_settings_and_measured_limits(self):
        idx = self.root/'冻结数据元信息/逐帧数据索引.jsonl'
        meta = self.root/'冻结数据元信息/数据清单.json'
        write_json(idx, {})
        write_json(meta, {})
        initial = str(self.root/'扩展权重/yolov8x.pt')
        record = dict(train_frames=2,dev_frames=1,weight_name='yolov8x.pt',initial_weight_path=initial,
                      initial_weight_sha256=site.ASSETS['yolov8x.pt'],snapshot_index_sha256=sha256(idx),
                      snapshot_manifest_sha256=sha256(meta),source_fingerprint_sha256='src')
        write_json(self.root/'专项训练任务.json',record)
        model = self.root/site.MODEL/'seed_17'
        write_json(model/'训练状态.json', dict(source_fingerprint_sha256='src',data_index_sha256=sha256(idx)))
        native = model/'训练/运行选项.yaml'
        native.parent.mkdir()
        args = dict(site.NATIVE,seed=17,model=initial)
        native.write_text(yaml.safe_dump(args), encoding='utf8')
        stats = self.root/'逐200毫秒显卡与系统内存.csv'
        with patch.object(site,'audit_research_run',return_value={'weights':{}}):
            def sample(gpu,ram):
                stats.write_text(f'driver_mib,available_ram_mib\n{gpu},{ram}\n', encoding='utf8')
            sample(14336,1536)
            self.assertEqual(site.audit(self.root,17)['resource_samples'],1)
            for gpu,ram in ((14336.1,1536),(100,1535.9),(100,'inf')):
                sample(gpu,ram)
                with self.assertRaisesRegex(ValueError,'超界'):
                    site.audit(self.root,17)
            sample(1234,2345)
            native.write_text(yaml.safe_dump(dict(args,batch=1)), encoding='utf8')
            with self.assertRaisesRegex(ValueError,'训练参数'):
                site.audit(self.root,17)
