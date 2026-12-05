import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from xml.etree import ElementTree

from PIL import Image

from occluactisafe.experiments.detector_site_figures import ARMS, FOLDER, write_figures
from occluactisafe.experiments.detector_site_scoring import BANDS, PRIMARY, SCOPES
from occluactisafe.experiments.run_store import write_json


class SiteFiguresTest(unittest.TestCase):
    def test_real_raster_vector_null_ap_hashes_and_immutable_rerun(self):
        values=dict(gt=2,pred=1,tp=1,fp=0,fn=1,precision=1.,recall=.5,f1=2/3)
        empty=dict(gt=0,pred=0,tp=0,fp=0,fn=0,precision=None,recall=None,f1=None)
        def subset(v):
            return dict(frames=2,scopes={s:dict.fromkeys(PRIMARY,v) for s in SCOPES},
                        bands={b:dict.fromkeys(PRIMARY,v) for b in BANDS})
        with TemporaryDirectory() as temporary:
            root=Path(temporary)
            arms={}
            for name in ARMS:
                ids=dict(weight_sha256=name,data_index_sha256='data',config_sha256='config')
                arms[name]=dict(model='YOLOv8n',seed=None if name=='official' else int(name[-2:]),
                                stage='pretrained' if name=='official' else 'finetuned',predictions_sha256=name,
                                **ids,sample_size={'SPD':2,'CARLA':300},carla_negative_frames=60,carla_negative_fp=2,
                                detector_p95_ms={'SPD':22.,'CARLA':23.},summary=subset(values),
                                by_site={'road':subset(values)},by_camera={'left':subset(empty)},
                                by_site_camera={'road':{'left':subset(empty)}})
                write_json(root/name/'验证指标.json',dict(**ids,status='completed',domains={'SPD':{
                    'ap50_by_class':{'pedestrian':.7},'ap50_95_by_class':{'pedestrian':.4}}}))
            produced=write_figures(root,'dev',arms)
            self.assertEqual(len(produced),9)
            dates={f:(root/f).stat().st_mtime_ns for f in produced}
            self.assertEqual(write_figures(root,'dev',arms),produced)
            self.assertEqual(dates,{f:(root/f).stat().st_mtime_ns for f in produced})
            docs=root/FOLDER
            for p in docs.glob('*.png'):
                with Image.open(p) as im:
                    self.assertGreater(im.width,2000)
                    im.verify()
            for p in docs.glob('*.svg'):
                self.assertTrue(ElementTree.parse(p).getroot().tag.endswith('svg'))
            with (docs/'逐类逐路口指标原值.csv').open(encoding='utf-8-sig') as stream:
                table=list(csv.DictReader(stream))
            self.assertEqual(len(table),4*4*(3+3)*3)
            self.assertTrue(any(r['AP50']=='0.7' and r['原图最长边范围']=='ALL' for r in table))
            self.assertTrue(all(r['AP50']=='' for r in table if r['分层']=='视角'))
            self.assertTrue(any(r['精确率']=='' and r['GT']=='0' for r in table))
            (docs/'全部目标四权重比较.svg').write_text('changed',encoding='utf8')
            with self.assertRaisesRegex(ValueError,'改变'):
                write_figures(root,'dev',arms)
