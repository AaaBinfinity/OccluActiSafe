"""N17 比较图的目录发布和只读复核机制。训练原生结果解析由数据层单独测试。"""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch


SCRIPT = Path(__file__).resolve().parents[2] / 'scripts/plot_n17_model_comparison.py'
SPEC = importlib.util.spec_from_file_location('n17_comparison_entry', SCRIPT)
entry = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(entry)


def fixture_figures(data, staging):
    names = {name: ['runs'] for name in entry.FIGURE_NOTES}
    for name in names:
        (staging / (name + '.png')).write_bytes(b'\x89PNG\r\n\x1a\n')
        (staging / (name + '.svg')).write_text('<svg xmlns="http://www.w3.org/2000/svg"/>')
    return names


class ComparisonExportTests(unittest.TestCase):
    def setUp(self):
        # 在实际工作卷验证目录改名；Windows 应用容器映射的 TEMP 可能不支持目录原子发布。
        tmp = tempfile.TemporaryDirectory(dir=SCRIPT.parents[1])
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.output = self.root / '发布结果'
        original = self.root / '测量.json'
        original.write_bytes(b'{}')
        sha = hashlib.sha256(original.read_bytes()).hexdigest()
        row = dict(source=str(original), source_sha256=sha, measurement=0.875)
        self.data = dict.fromkeys(entry.TABLES, [row])
        self.data['summary_sha256'] = sha
        self.enterContext(patch.object(entry.detector_comparison_data, 'load_comparison', return_value=self.data))
        self.renderer = SimpleNamespace(render_figures=fixture_figures)
        self.enterContext(patch.dict(sys.modules, {
            'occluactisafe.experiments.detector_comparison_figures': self.renderer}))

    def test_publication_and_idempotent_read_only_verification(self):
        sha = entry.export(self.root, self.output)
        manifest = json.loads((self.output / entry.MANIFEST).read_bytes())
        self.assertEqual(len(manifest['files']), 16)
        self.assertEqual(manifest['inputs'][0]['path'], '测量.json')
        csv_text = (self.output / entry.TABLES['runs']).read_text(encoding='utf-8-sig')
        self.assertIn('测量.json', csv_text)
        self.assertNotIn(str(self.root), csv_text)
        times = {p: p.stat().st_mtime_ns for p in self.output.iterdir()}
        with patch.object(self.renderer, 'render_figures', side_effect=AssertionError('只读时启动绘制')):
            self.assertEqual(entry.export(self.root, self.output), sha)
            self.assertEqual(entry.export(self.root, self.output, verify_only=True, expected_sha=sha), sha)
        self.assertEqual({p: p.stat().st_mtime_ns for p in self.output.iterdir()}, times)

    def test_missing_or_preexisting_target_is_never_replaced(self):
        with self.assertRaises(FileNotFoundError):
            entry.export(self.root, self.output, verify_only=True)
        self.assertFalse(self.output.exists())
        self.output.mkdir()
        with self.assertRaises(FileNotFoundError):
            entry.export(self.root, self.output)
        self.assertEqual(list(self.output.iterdir()), [])
        staging = self.root / '待发布'
        staging.mkdir()
        with self.assertRaises(FileExistsError):
            entry.publish_directory(staging, self.output)
        self.assertTrue(staging.is_dir())
        self.assertTrue(self.output.is_dir())

    def test_interrupted_render_leaves_no_partial_directory(self):
        def interrupt(data, staging):
            (staging / '不完整图片').write_bytes(b'partial')
            raise RuntimeError('受控绘图错误')
        with patch.object(self.renderer, 'render_figures', side_effect=interrupt):
            with self.assertRaisesRegex(RuntimeError, '受控绘图错误'):
                entry.export(self.root, self.output)
        self.assertEqual({p.name for p in self.root.iterdir()}, {'测量.json'})

    def test_tampering_or_wrong_manifest_anchor_is_rejected(self):
        entry.export(self.root, self.output)
        with self.assertRaisesRegex(ValueError, '指定值不同'):
            entry.export(self.root, self.output, expected_sha='0' * 64)
        (self.output / entry.TABLES['runs']).write_text('修改过的数据')
        with self.assertRaisesRegex(ValueError, 'CSV 原值'):
            entry.export(self.root, self.output, verify_only=True)

    def test_input_change_cannot_hide_in_manifest(self):
        entry.export(self.root, self.output)
        for row in self.data['classes']:
            row['measurement'] = 0.4
        with self.assertRaisesRegex(ValueError, 'CSV 原值'):
            entry.export(self.root, self.output, verify_only=True)


if __name__ == '__main__':
    unittest.main()
