import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import yaml

from occluactisafe.experiments.detector_portable import stage_snapshot
from occluactisafe.experiments.detector_research_training import BATCHES, choose_rows, make_config, run, settings


class ResearchTrainingTest(unittest.TestCase):
    def setUp(self):
        def row(k, domain, episode):
            return dict(key=k, role='train', domain=domain, image_sha256=k,
                        namespace={'episode_id': episode}, image=k+'.jpg', source_image=k+'.jpg')
        self.fit = [row('a', 'SPD', 'site-A')] + [row('c'+str(i), 'CARLA', 'scenario-A') for i in range(300)]
        self.dev = row('b', 'SPD', 'site-B')
        self.rows = [*self.fit, self.dev, dict(self.dev, key='holdout', role='model_val')]
        self.split = {'train_keys': [r['key'] for r in self.fit], 'dev_keys': ['b']}

    def test_snapshot_keeps_original_paths_and_rebinds_only_development_role(self):
        chosen, dev = choose_rows(self.split, self.rows)
        self.assertEqual(len(chosen), 302)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            snapshot = stage_snapshot(root, chosen, root/'snapshot', train_dev_keys=dev)
            data = Path(snapshot['root'])
            indexed = [json.loads(s) for s in (data/'逐帧数据索引.jsonl').read_text('utf-8').splitlines()]
            self.assertEqual((indexed[-1]['role'], indexed[-1]['source_role']), ('model_val', 'train'))
            self.assertEqual(Path(indexed[-1]['image']), (root/'data/images/train/b.jpg').resolve())
            self.assertEqual(len((data/'train.txt').read_text('utf-8').splitlines()), 301)
            self.assertEqual((data/'model_val.txt').read_text('utf-8').splitlines(), [indexed[-1]['image']])
            self.assertNotIn('holdout', [r['key'] for r in indexed])
            self.assertEqual(self.dev['role'], 'train')
            self.assertEqual(Path(yaml.safe_load((data/'dataset.yaml').read_text('utf-8'))['val']), data/'model_val.txt')

    def test_leakage_is_rejected(self):
        for change, message in ((dict(key='a'), '重复'), (dict(key='holdout'), '原train'),
                                (dict(image_sha256='a'), '泄漏'), (dict(namespace={'episode_id':'site-A'}), '泄漏')):
            with self.subTest(change=change):
                changed = {**self.dev, **change}
                split = dict(self.split, dev_keys=[changed['key']])
                rows = [*self.fit, changed] if changed['key'] != 'holdout' else self.rows
                with self.assertRaisesRegex(ValueError, message):
                    choose_rows(split, rows)

    def test_budget_is_checked_before_staging(self):
        with self.assertRaisesRegex(ValueError, '训练曝光上限'):
            choose_rows(dict(self.split, train_keys=self.split['train_keys'][:-1]), self.rows)

    def test_three_seeds_have_same_recipe_and_resolution(self):
        env = dict(font_path='font', gpu={'uuid':'test'}, source={'source_fingerprint_sha256':'s'},
                   input_verification={'source_index_sha256':'i'})
        hashes = set()
        with tempfile.TemporaryDirectory() as d:
            for seed in (17, 29, 43):
                opts = settings('YOLO11n', seed)
                cfg = make_config(opts, env, {'index_sha256':'index'}, Path(d), 'split')
                self.assertEqual(cfg['training']['imgsz'], cfg['evaluation']['imgsz'])
                self.assertEqual(cfg['training']['imgsz'], 1280)
                self.assertEqual(cfg['training']['batch'], BATCHES['YOLO11n'])
                self.assertEqual(cfg['training']['epochs'], 5)
                self.assertEqual(cfg['local_profile']['seed'], seed)
                self.assertNotIn('resume_checkpoint', cfg['local_profile'])
                hashes.add(cfg['local_profile']['recipe_sha256'])
            self.assertEqual(len(hashes), 1)

    def test_changed_split_does_not_start_preflight(self):
        with tempfile.TemporaryDirectory() as d, patch('occluactisafe.experiments.detector_research_training.settings',
                return_value={'OUTPUT_ROOT':Path(d)}) , patch(
                'occluactisafe.experiments.detector_research_training.isolated_preflight') as precheck:
            path = Path(d)/'split.json'
            path.write_text('{}', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'SHA-256'):
                run('train', 'YOLO11n', 17, path, 'incorrect', Path(d)/'02_运行产物'/ 'round01')
            precheck.assert_not_called()
