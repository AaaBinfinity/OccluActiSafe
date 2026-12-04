"""资源复核机制测试。数据均为临时夹具，不代表 GPU 训练成绩。"""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from occluactisafe.experiments import detector_x_resource_gate as gate


class Tests(unittest.TestCase):
    def setUp(self):
        # 本夹具同时验证物理路径与同卷原子发布，使用已解析的测试目录避开 Windows 沙箱的 TEMP 联接。
        temp=tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent)
        self.addCleanup(temp.cleanup)
        self.dir=Path(temp.name)

    def test_anchor_and_tamper(self):
        p=self.dir/'evidence'
        p.write_bytes(b'one')
        expected=gate.sha256(p)
        self.assertEqual(gate.anchored(p,expected,self.dir),p)
        p.write_bytes(b'changed')
        with self.assertRaises(ValueError):gate.anchored(p,expected,self.dir)
        with self.assertRaises(ValueError):gate.physical(Path(__file__),self.dir)

    def test_validation_ledger(self):
        ids={'train':{Path('a.jpg')},'epoch':{Path('b.jpg')},'best_checkpoint':{Path('b.jpg')}}
        p=self.dir/'ledger'
        rows=[dict(phase=k,images=[str(next(iter(v)))],count=1) for k,v in ids.items()]
        def save(entries):
            p.write_text(''.join(json.dumps(r)+'\n' for r in entries),'utf-8')
        save(rows)
        self.assertEqual(gate.count_exposures(p,ids,1,True),{k:1 for k in ids})
        save(rows[:-1])
        with self.assertRaises(ValueError):gate.count_exposures(p,ids,1,True)
        save(rows+[rows[0]])
        with self.assertRaises(ValueError):gate.count_exposures(p,ids,1,False)

    def test_reread_timing_and_insufficient_samples(self):
        t=self.dir/'逐批同步结束时间.jsonl'
        t.write_text(''.join(json.dumps(dict(batch=i,images_seen=4*i,monotonic_s=i))+'\n' for i in range(1,129)),'utf-8')
        g=self.dir/'逐200毫秒显卡与系统内存.csv'
        head='monotonic_s,gpu_percent,driver_mib,available_ram_mib\n'
        g.write_text(head+''.join(f'{i},80,12345,4200\n' for i in range(130)),'utf-8')
        (self.dir/'逐轮耗时.jsonl').write_text('{"epoch":1,"seconds_including_validation_and_save":150}\n','utf-8')
        r=gate.measure(self.dir,self.dir,4)
        self.assertEqual((r['steady_images_per_second'],r['gpu_samples'],r['mean_gpu_utilization']),(4,126,80))
        g.write_text(head+'1,80,12345,4200\n','utf-8')
        with self.assertRaises(ValueError):gate.measure(self.dir,self.dir,4)

    def test_untrusted_index_location(self):
        fake=self.dir/'共同batch选择.json'
        fake.write_text('{}','utf-8')
        with self.assertRaises(ValueError):gate.verify_resource(fake,gate.sha256(fake))

    def test_public_gate_recomputes_selection(self):
        node=self.dir/'node'
        root=node/'04_开发与复核/工况'
        root.mkdir(parents=True)
        source=root/'已冻结资源短测.py'
        source.write_bytes(b'fixture')
        own=gate.sha256(source)
        guard=dict(output_root=str(root),protocol=gate.study.PROTOCOL,script_sha256=own)
        gate.study.write_json(node/'03_验收证据/n17_x_batch_budget_20261204.json',guard)
        source_files={'src/example.py':'00'*32}
        fp=hashlib.sha256(json.dumps(source_files,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        identity=dict(source_commit='0'*40,source_fingerprint_sha256=fp)
        freeze=dict(protocol=gate.study.PROTOCOL,script_sha256=own,source=identity,
            environment={'source':dict(identity,protected_files=source_files)},snapshot=gate.study.SNAP,
            actual_snapshot={'root':str(root/'冻结真实输入')})
        gate.study.write_json(root/'冻结资源工况与环境.json',freeze)
        fi={'script_sha256':own,'figures':{}}
        for ext in ('png','svg'):
            fig=root/('双型号三批量资源对照.'+ext)
            fig.write_bytes(b'fixture')
            fi['figures'][fig.name]=gate.sha256(fig)
        source=root/'资源图表来源.json'
        gate.study.write_json(source,fi)
        records=[dict(model=m,batch=b,status='passed',steady_images_per_second=100+b,
            epoch_seconds=50-b,minimum_ram_mib=2000,peak_driver_mib=11000,gpu_samples=30,
            mean_gpu_utilization=30) for m,b in gate.study.CASES]
        doc=dict(gate.study.selection(records),protocol=gate.study.PROTOCOL,script_sha256=own,
                 figure_source_sha256=gate.sha256(source))
        index=root/'共同batch选择.json'
        with patch.object(gate,'NODE',node),patch.object(gate.study,'frozen_rows',return_value=[]),patch.object(gate,'verify_cases',return_value=(records,[])):
            gate.study.write_json(index,doc)
            self.assertEqual(gate.verify_resource(index,gate.sha256(index))['batch'],4)
            doc['selected_batch']=2
            gate.study.write_json(index,doc)
            with self.assertRaises(ValueError):gate.verify_resource(index,gate.sha256(index))
            records[0]['status']='failed'
            doc.update(gate.study.selection(records))
            gate.study.write_json(index,doc)
            with self.assertRaises(ValueError):gate.verify_resource(index,gate.sha256(index))


if __name__=='__main__':
    unittest.main(verbosity=2)
