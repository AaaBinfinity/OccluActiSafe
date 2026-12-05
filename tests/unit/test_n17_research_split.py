import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
import prepare_n17_research as split


def fixture():
    rows = []
    for site in split.SITES:
        for ep in range(5):
            for cam in ('vehicle', 'roadside'):
                for w in (32, 33, 0):
                    key = f'{site}-{ep}/{cam}/{w}'
                    row = dict(role='train', domain='SPD', key=key, image_sha256=key,
                               namespace={'episode_id': f'{site}-{ep}'}, camera_side=cam)
                    if site != 'yizhuang10':
                        row['gt'] = ([{'class_id': 'pedestrian', 'xyxy': [10, 10, 10+w, 10+w]}] if w else [])
                    rows.append(row)
    rows.append(dict(role='train', domain='CARLA', key='carla', camera_side='vehicle', image_sha256='carla',
                     namespace={'episode_id': 'scene'}, gt=[]))
    rows.append(dict(role='model_val', domain='SPD', key='old-val', image_sha256='old-val'))
    return rows


class ResearchSplitTests(unittest.TestCase):
    def test_site_episode_pairing_and_determinism_without_confirmation_annotations(self):
        rows = fixture()
        docs = split.partition(rows, (4, 5, 6))
        self.assertEqual(docs, split.partition(reversed(rows), (4, 5, 6)))
        fit = json.loads(docs['split.json'])
        conf = json.loads(docs['confirmation.json'])
        self.assertEqual(conf['confirm_keys'], sorted(r['key'] for r in rows if r['key'].startswith('yizhuang10')))
        self.assertEqual(fit['confirmation_sha256'], hashlib.sha256(docs['confirmation.json']).hexdigest())
        self.assertEqual(len(fit['dev_keys']), 3 * 6)
        self.assertEqual(len(fit['train_keys']), 15 + 1)
        self.assertIn('carla', fit['train_keys'])
        self.assertFalse(set(conf['confirm_keys']) & set(fit['dev_keys'] + fit['train_keys']))
        for site, assignments in fit['sites'].items():
            lowest = min([f'{site}-{i}' for i in range(5)], key=lambda e:split.rank('dev', e))
            self.assertEqual(assignments['dev_episodes'], [lowest])
            for cam in ('vehicle', 'roadside'):
                self.assertIn(f'{lowest}/{cam}/0', fit['dev_keys'])
        self.assertFalse(fit['confirmation_gt_scored'])
        self.assertNotIn('old-val', fit['dev_keys'] + fit['train_keys'] + conf['confirm_keys'])
        self.assertEqual(fit['train_denominators']['SPD'], {'frames':15, 'empty':6, 'gt':{'pedestrian':9}})

    def test_rare_layer_shortfalls_and_multiple_pedestrians_with_boundary(self):
        rows = fixture()
        for r in rows:
            if 'gt' in r and r['gt'] and r['gt'][0]['xyxy'][2] == 43:
                r['gt'].append({'class_id':'pedestrian','xyxy':[0, 0, 32, 30]})
        doc = json.loads(split.partition(rows, (1, 5, 3))['split.json'])
        self.assertEqual([doc['train_strata'][s]['selected'] for s in split.STRATA], [6, 0, 3])
        doc = json.loads(split.partition(rows, (1000, 1000, 1000))['split.json'])
        self.assertEqual(doc['spd_fit_unselected'], 0)
        self.assertEqual(len(doc['train_keys']), 3 * 4 * 6 + 1)

    def test_round_robin_takes_one_from_each_episode_camera_before_repeating(self):
        rows = [dict(episode='e',camera=cam,key=f'{cam}-{i}') for cam in ('a','b') for i in range(3)]
        ordered = split.round_robin(rows)
        for i in (0,2,4):
            self.assertEqual({r['camera'] for r in ordered[i:i+2]}, {'a','b'})
        self.assertEqual(ordered, split.round_robin(reversed(rows)))

    def test_cross_partition_duplicates_and_prohibited_roles_fail(self):
        rows=fixture()
        rows[-1]['image_sha256']=rows[-2]['image_sha256']
        with self.assertRaisesRegex(ValueError, '重复图像'):
            split.partition(rows)
        rows[-1]['role']='test'
        with self.assertRaisesRegex(ValueError, '非授权角色'):
            split.partition(rows)

    def test_idempotent_publish_failure_evidence_and_preview(self):
        payloads = split.partition(fixture(), (4, 5, 6))
        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            output = Path(directory)/'partition'
            with patch.object(split, 'frozen_partition', return_value=payloads):
                self.assertEqual(split.prepare(Path('index'), output)['status'], 'preview')
                self.assertFalse(output.exists())
                result = split.prepare(Path('index'), output, apply=True)
                mtimes = [p.stat().st_mtime_ns for p in sorted(output.iterdir())]
                self.assertEqual(result, split.prepare(Path('index'), output, apply=True))
                self.assertEqual(mtimes, [p.stat().st_mtime_ns for p in sorted(output.iterdir())])
                (output/'split.json').write_bytes(b'changed')
                with self.assertRaisesRegex(ValueError, '与复算不符'):
                    split.prepare(Path('index'), output, apply=True)
                self.assertEqual((output/'split.json').read_bytes(), b'changed')
                self.assertEqual(len(list(output.parent.glob('划分失败_*.json'))), 1)

    def test_corrupted_frozen_index_prevents_materialization(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            original = Path(directory)/'源.jsonl'
            original.write_bytes(b''.join((json.dumps(r)+'\n').encode() for r in fixture()))
            output = Path(directory)/'partition'
            with self.assertRaisesRegex(ValueError, 'SHA-256'):
                split.prepare(original, output, apply=True)
            self.assertFalse(output.exists())
            self.assertEqual(len(list(output.parent.glob('划分失败_*.json'))), 1)
