"""十八项封存训练的原生验证、来源哈希和阶段标记。"""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from occluactisafe.experiments import detector_comparison_data as data


def write(path, value):
    content = json.dumps(value).encode() if not isinstance(value, bytes) else value
    path.write_bytes(content)
    return hashlib.sha256(content).hexdigest()


def native(value, phase, epoch):
    classes = []
    for i, n in enumerate(data.GT_COUNTS):
        scores = dict.fromkeys(('precision', 'recall', 'f1', 'ap50', 'ap50_95'), value if n else None)
        classes.append(dict(class_id=i, name=data.CLASS_NAMES[i], gt=n, valid=bool(n), **scores))
    return dict(epoch=epoch, phase=phase, class_ids_with_gt=[0, 1, 2], classes=classes,
                native_metrics=dict.fromkeys(data.NATIVE_KEYS.values(), value))


class ComparisonDataTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.raw = self.root/'run'/'YOLO26x'/'seed_43'/'训练'/'逐轮验证原值'
        self.raw.mkdir(parents=True)
        timings = [dict(epoch=i, seconds_including_validation_and_save=2,
                        source='native_epoch_wall_clock_including_validation_and_checkpoints') for i in range(1, 6)]
        durations = ('\n'.join(json.dumps(r) for r in timings) + '\n').encode()
        time_sha = write(self.raw.parent/'逐轮耗时.jsonl', durations)
        # 第二轮选中，最后轮与 best.pt 单独复验值各不同，防止误用同一字段。
        sequence = [.3, .8, .5, .4, .2]
        epoch_sha = [write(self.raw/f'第{i:04d}轮.json', native(v, 'epoch', i)) for i, v in enumerate(sequence, 1)]
        best_sha = write(self.raw/'最佳权重验证.json', native(.79, 'best_checkpoint', 5))
        self.record = dict(model='YOLO26x', seed=43, run_id='run', training=r'H:\归档\run\YOLO26x\seed_43\训练',
                           group='五轮固定预算', batch=1, epochs=5, selected_epoch=2, budget=dict(maximum=5, minimum=5, patience=5),
                           status='已复核', stop='maximum_epochs', exposures=85015, updates=84000,
                           epoch_raw_sha256=epoch_sha, epoch_seconds=[2]*5, seconds_including_validation_and_save=10,
                           time_source_sha256=time_sha, final_best_validation_sha256=best_sha,
                           final_best_pt_validation={'mAP50': .79, 'mAP50_95': .79}, selected_epoch_metrics={'mAP50': .8, 'mAP50_95': .8},
                           last_epoch_metrics={'mAP50': .2, 'mAP50_95': .2}, recipe_sha256='recipe', best_sha256='best', last_sha256='last')

    def test_migrated_run_uses_distinct_best_selected_and_last_sources(self):
        run, epochs, classes = data._read_run(self.record, self.root)
        self.assertEqual((run['best_map50_95'], run['selected_map50_95'], run['last_map50_95']), (.79,.8,.2))
        self.assertEqual([r['gt'] for r in classes], [20079,1427,6091])
        self.assertEqual([r['epoch'] for r in epochs], [1,2,3,4,5])
        self.assertEqual((run['total_seconds'], run['epoch_seconds_mean']), (10,2))
        self.assertEqual({r['source_sha256'] for r in classes}, {run['source_sha256']})
        self.assertEqual((run['selected_source_sha256'], run['last_source_sha256']),
                         (epochs[1]['source_sha256'], epochs[-1]['source_sha256']))

    def test_unsealed_or_mismatched_files_are_rejected(self):
        fake_summary = self.root/'summary.json'
        write(fake_summary, {'reviewed': 18})
        with self.assertRaisesRegex(ValueError, 'SHA-256'):
            data.load_comparison(fake_summary, self.root)
        for path in (self.raw/'第0003轮.json', self.raw/'最佳权重验证.json', self.raw.parent/'逐轮耗时.jsonl'):
            with self.subTest(path=path.name):
                original = path.read_bytes()
                path.write_bytes(original + b' ')
                with self.assertRaisesRegex(ValueError, 'SHA-256'):
                    data._read_run(self.record, self.root)
                path.write_bytes(original)

    def test_phase_and_class_denominators_cannot_be_swapped(self):
        path = self.raw/'最佳权重验证.json'
        changed = native(.79, 'epoch', 2)
        self.record['final_best_validation_sha256'] = write(path, changed)
        with self.assertRaisesRegex(ValueError, '阶段或轮次'):
            data._read_run(self.record, self.root)
        changed = native(.79, 'best_checkpoint', 5)
        changed['classes'][1]['gt'] = 0
        self.record['final_best_validation_sha256'] = write(path, changed)
        with self.assertRaisesRegex(ValueError, '真值分母'):
            data._read_run(self.record, self.root)


if __name__ == '__main__':
    unittest.main()
