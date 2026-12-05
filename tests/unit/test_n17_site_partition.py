import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))
import prepare_n17_site as cli
from occluactisafe.experiments import detector_site_partition as site


def source():
    fit, rows = set(), []
    for name, size in zip(site.SITES, (8, 16, 17, 4)):
        episodes = [f'{name}-{i:04}' for i in range(size)]
        ordered = sorted(episodes, key=lambda s: hashlib.sha256(('n17-v3-site-episode-v1/' + s).encode()).digest())
        n = (size + 4) // 5
        fit.update(ordered[2*n:])
        for episode in episodes:
            for camera in ('vehicle-side', 'infrastructure-side'):
                for variant in (0, 32, 33):
                    k = f'{episode}/{camera}/{variant}'
                    row = dict(key=k, domain='SPD', role='train', image_sha256=k, camera_side=camera,
                               namespace={'episode_id': episode})
                    if episode in fit:
                        row['gt'] = [{'class_id': 'pedestrian', 'xyxy': [0, 0, variant, variant]}] if variant else []
                    rows.append(row)
    for role in ('train', 'model_val'):
        for camera in ('vehicle', 'roadside'):
            k = f'carla/{role}/{camera}'
            row = dict(key=k, domain='CARLA', role=role, image_sha256=k, camera_side=camera,
                       namespace={'episode_id': 'Town/' + role})
            if role == 'train':
                row['gt'] = []
            rows.append(row)
    rows.append(dict(key='old-val', domain='SPD', role='model_val', image_sha256='old-val',
                     camera_side='vehicle-side', namespace={'episode_id':'yizhuang08-001'}))
    return rows


class SitePartitionTests(unittest.TestCase):
    def test_four_sites_grouped_roles_no_held_annotations_or_media(self):
        rows = source()
        files = site.partition(lambda: iter(rows))
        self.assertEqual(files, site.partition(lambda: reversed(rows)))
        doc = json.loads(files['split.json'])
        actual_confirm = set(json.loads(files['confirmation.json'])['confirm_keys'])
        self.assertEqual(hashlib.sha256(files['confirmation.json']).hexdigest(), doc['confirmation_sha256'])
        self.assertEqual((len(actual_confirm), len(doc['dev_keys'])), (11*6, 11*6))
        for name, n in zip(site.SITES, (2, 4, 4, 1)):
            sub = doc['sites'][name]
            self.assertEqual(len(sub['confirm_episodes']), n)
            self.assertEqual(len(sub['dev_episodes']), n)
            self.assertGreaterEqual(len(sub['fit_episodes']), 2)
            for phase, expected in [('confirm', actual_confirm), ('dev', set(doc['dev_keys'])), ('fit', set(doc['train_keys']))]:
                for ep in sub[phase+'_episodes']:
                    self.assertTrue({r['key'] for r in rows if r['namespace']['episode_id'] == ep} <= expected)
        self.assertEqual(set(doc['train_keys']) | set(doc['dev_keys']) | actual_confirm,
                         {r['key'] for r in rows if r['role'] == 'train'})
        self.assertFalse(doc['confirmation_gt_scored'] or doc['development_gt_read_during_partition'])
        self.assertEqual(doc['train_denominators']['CARLA'], dict(frames=2, gt={}, empty=2))

    def test_fit_only_mutually_exclusive_layers_shortfall_and_frame_conservation(self):
        rows = source()
        ann = {'class_id': 'pedestrian', 'xyxy': [2, 3, 34, 35]}
        self.assertEqual(site.stratum([{'class_id':'pedestrian','xyxy':[0, 0, 33, 33]}, ann]), 'small_pedestrian')
        self.assertEqual(site.stratum([{'class_id':'cyclist','xyxy':[0, 0, 1, 1]}]), 'no_pedestrian')
        doc = json.loads(site.partition(lambda: iter(rows), (60, 0, 7))['split.json'])
        self.assertEqual([doc['train_strata'][k]['selected'] for k in site.LAYERS], [46, 14, 7])
        selected = set(doc['train_keys'])
        unselected = set(doc['fit_unselected_keys'])
        self.assertFalse(selected & unselected)
        self.assertEqual(len(selected) + len(unselected), 23*6+2)
        self.assertEqual(doc['train_denominators']['SPD'], dict(frames=67, empty=7, gt={'pedestrian':60}))

    def test_interleave_covers_sites_cameras_then_distinct_episodes(self):
        frames = {f'{s}/{e}/{c}/{i}': (s, s+'-'+e, c) for s in 'AB' for c in 'IR'
                  for e in ('s1','s2') for i in range(3)}
        order = site.ordered_layer(frames, frames)
        self.assertEqual(len(order), len(set(order)))
        for i in range(0, len(order), 4):
            self.assertEqual({(frames[k][0], frames[k][2]) for k in order[i:i+4]}, {(s,c) for s in 'AB' for c in 'IR'})
        for s in 'AB':
            for c in 'IR':
                episodes = [frames[k][1] for k in order if frames[k][0]==s and frames[k][2]==c]
                self.assertEqual(len(set(episodes[:2])), 2)

    def test_cross_role_leak_in_unsampled_frame_and_invalid_source_fail_closed(self):
        rows = source()
        fit = next(r for r in rows if r['domain']=='SPD' and r.get('gt'))
        rows[-1]['image_sha256'] = fit['image_sha256']
        with self.assertRaisesRegex(ValueError, '重复图像'):
            site.partition(lambda: iter(rows), (0,0,0))
        rows[-1]['image_sha256'] = 'old-val'
        rows[-1]['namespace'] = fit['namespace']
        with self.assertRaisesRegex(ValueError, '序列交叉'):
            site.partition(lambda: iter(rows))
        rows[-1]['role'] = 'test'
        with self.assertRaisesRegex(ValueError, '非授权角色'):
            site.partition(lambda: iter(rows))

    def test_rejects_missing_camera_and_an_undersized_site(self):
        rows = source()
        ep = rows[0]['namespace']['episode_id']
        kept = [r for r in rows if r['namespace']['episode_id'] != ep or r['camera_side']=='vehicle-side']
        with self.assertRaisesRegex(ValueError, '缺少车端或路侧'):
            site.partition(lambda: iter(kept))
        with self.assertRaisesRegex(ValueError, '不足两组'):
            site.allocate_episodes({s: [s+'-1', s+'-2', s+'-3'] for s in site.SITES})

    def test_atomic_preview_publish_no_overwrite_and_bad_source_receipt(self):
        rows = source()
        files = site.partition(lambda: iter(rows))
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            folder = Path(tmp)
            out, index = folder/'partition', folder/'index.jsonl'
            index.write_bytes(b''.join((json.dumps(row)+'\n').encode() for row in rows))
            with self.assertRaisesRegex(ValueError, 'SHA-256'):
                cli.prepare(index, out, True)
            self.assertEqual(len(list(folder.glob('V3划分失败_*.json'))), 1)
            with patch.object(cli, 'frozen_partition', return_value=files):
                self.assertEqual(cli.prepare(index, out)['status'], 'preview')
                self.assertFalse(out.exists())
                result = cli.prepare(index, out, True)
                self.assertEqual(result, cli.prepare(index, out, True))
                (out/'split.json').write_bytes(b'preserve this')
                with self.assertRaisesRegex(ValueError, '复算不符'):
                    cli.prepare(index, out, True)
                self.assertEqual((out/'split.json').read_bytes(), b'preserve this')
