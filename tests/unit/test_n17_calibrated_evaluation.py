"""V2.1 冻结谱、实时工作点和离线 AP/跟踪使用相同帧的无 GPU 断言。"""
from contextlib import ExitStack, contextmanager
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
from PIL import Image

from occluactisafe.evaluation.detection_metrics import GroundTruthObject, MetricFrame
from occluactisafe.perception.operating_point import CalibratedDetector, VehicleOperatingPoint
from occluactisafe.perception.types import Detection, Detections, TrackNamespace, ZeroAreaPrediction
from occluactisafe.experiments import detector_calibrated_evaluation as calibrated
from occluactisafe.experiments import detector_evaluation as core
from occluactisafe.experiments import detector_research_evaluation as ev


class Profile(unittest.TestCase):
    def test_profile_requires_complete_weights_split_backend_thresholds_and_receipt(self):
        weights = {f'seed_{s}':f'digest{s}' for s in ev.SEEDS}
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            file = base/'vehicle_calibration'/calibrated.PROFILE_NAME
            decision = base/'vehicle_calibration_decision/NMS后端决定.json'
            ev.write_json(decision,{'selected_backend':'original'})
            profile = dict(schema='n17-vehicle-operating-v1',status='completed',weights=weights,model='YOLO11n',
                           vehicle_threshold=.35,thresholds=VehicleOperatingPoint(.35).thresholds,nms_backend='original',
                           nms_decision_sha256=ev.sha256(decision),split_sha256=ev.PARTITION_SHA,
                           confirmed_test_media_opened=0,calibration_order_sha256='c'*64)
            def put(data):
                ev.write_json(file,data)
                digest = ev.sha256(file)
                (file.parent/'车辆操作点.sha256').write_text(digest+'\n',encoding='utf8')
                ev.write_json(file.parent/'产物清单.json',[dict(path=file.name,sha256=digest,bytes=file.stat().st_size)])
                return digest
            with patch.object(calibrated,'source_info',return_value={'source_fingerprint_sha256':'algorithm'}):
                digest = put(profile)
                policy, identity = calibrated.load_profile(file,digest,weights)
                self.assertEqual(policy.vehicle_threshold,.35)
                self.assertEqual(identity['calibration_sha256'],digest)
                for delta in (dict(weights={'seed_17':'x'}),dict(thresholds=dict(policy.thresholds,pedestrian=.3)),
                              dict(confirmed_test_media_opened=1),dict(split_sha256='another'),
                              dict(nms_backend='torchvision'),dict(calibration_order_sha256='')):
                    with self.subTest(delta=delta), self.assertRaises(ValueError):
                        calibrated.load_profile(file,put(dict(profile,**delta)),weights)
                digest=put(profile)
                with self.assertRaises(ValueError):
                    calibrated.load_profile(file,'0'*64,weights)
                ev.write_json(file.parent/'产物清单.json',[])
                with self.assertRaises(ValueError):
                    calibrated.load_profile(file,digest,weights)

    def test_changed_protocol_or_prior_confirmation_blocks_before_reading_holdout_rows(self):
        weights = {f'seed_{s}':str(s) for s in ev.SEEDS}
        current = dict(schema='n17-v2.1',calibration_sha256='cal',algorithm_sha256='alg',nms_backend='original')
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            node=Path(tmp)
            base=node/'02_运行产物'/ev.STUDY
            study=base/'round01_yolo11n/evaluation_v21'
            index=node/'02_运行产物'/ev.RUN/'冻结数据元信息/逐帧数据索引.jsonl'
            index.parent.mkdir(parents=True)
            index.write_bytes(b'fixture')
            split,hold,official=[node/(name+'.json') for name in ('split','confirm','official')]
            for p in (split,hold,official):
                ev.write_json(p,{})
            for name,value in dict(ROOT=node,INDEX=ev.sha256(index),PARTITION_SHA=ev.sha256(split),
                                   CONFIRMATION_SHA=ev.sha256(hold),ASSETS={'yolo11n.pt':ev.sha256(official)}).items():
                stack.enter_context(patch.object(ev,name,value))
            stack.enter_context(patch.object(ev,'weight_identity',return_value=weights))
            stack.enter_context(patch.object(ev,'check_decisions'))
            sample=stack.enter_context(patch.object(ev,'evaluation_rows',side_effect=AssertionError('确认帧不能被提前读取')))
            stack.enter_context(patch.object(calibrated,'load_profile',return_value=(VehicleOperatingPoint(.35),current)))
            args=SimpleNamespace(phase='confirm',study=study,model='YOLO11n',weights=None,official=official,
                                 split=split,confirmation=hold,probe_seed=None,baseline_only=False)
            state=dict(phase='dev',eligible=True,weights=weights,split_sha256=ev.sha256(split),confirmation_sha256=ev.sha256(hold),
                       official_sha256=ev.sha256(official),model='YOLO11n',decisions={s:{'eligible':True} for s in weights})
            dev=study/'dev/阶段结果.json'
            ticket=node/'03_验收证据'/ev.STUDY/'路口一次确认冻结.json'
            ev.write_json(dev,dict(state,operating_protocol=dict(current,algorithm_sha256='changed')))
            with self.assertRaisesRegex(ValueError,'与开发版本不符'):
                ev.run(args,calibration=(node/'p','cal'))
            self.assertFalse(ticket.exists())
            ev.write_json(dev,dict(state,operating_protocol=current))
            ev.write_json(ticket,{'other':'已开启的旧确认'})
            previous=ev.sha256(ticket)
            with self.assertRaisesRegex(ValueError,'冻结内容已改变'):
                ev.run(args,calibration=(node/'p','cal'))
            sample.assert_not_called()
            self.assertEqual(ev.sha256(ticket),previous)


class Online(unittest.TestCase):
    def test_runtime_keeps_raw_tracking_and_exact_class_boundary_with_one_forward(self):
        policy=VehicleOperatingPoint(.4)
        ns=TrackNamespace('s','c','e')
        raw=(Detection((1,1,4,4),.399,'vehicle'),Detection((2,1,5,4),.4,'vehicle'),
             Detection((2,1,4,5),.15,'pedestrian'),ZeroAreaPrediction((1,0,1,3),.15,'cyclist'),
             Detection((2,2,5,5),.149,'barrowlist'),Detection((1,1,7,7),.15,'traffic_cone'))
        strict=Detections('x',0.,10,10,ns,tuple(p for p in raw if isinstance(p,Detection)))
        engine=MagicMock()
        engine.detect_for_scoring.return_value=(strict,raw)
        output=CalibratedDetector(engine,policy).predict(object(),frame_id='x',timestamp_s=0.,namespace=ns)
        engine.detect_for_scoring.assert_called_once()
        self.assertIs(output.tracking_input,strict)
        self.assertIs(output.raw,raw)
        self.assertEqual(output.operating_indices,(1,2,3,5))
        self.assertEqual(output.operating_boxes,(raw[1],raw[2],raw[5]))

    def test_selected_frames_used_at_every_operating_point_raw_ranking_remains_identical(self):
        m=(('camera_side','road'),('namespace','s:c:e'))
        g=GroundTruthObject((1,1,4,4),'vehicle',None,pixel_scale='small')
        hit=Detection((1,1,4,4),.25,'vehicle')
        extra=ZeroAreaPrediction((2,2,2,3),.39,'vehicle')
        frames=[MetricFrame('a',(g,),(hit,),(),m),MetricFrame('b',(),(extra,),(),m)]
        ref=core.metric_summary(frames,.15)
        new=core.metric_summary(frames,.15,operating_indices={'a':(),'b':()})
        self.assertEqual((ref['tp'],ref['fp'],ref['false_positives_in_negative_frames']),(1,1,1))
        self.assertEqual((new['tp'],new['fp'],new['fn'],new['false_positives_in_negative_frames']),(0,0,1,0))
        self.assertEqual(new['conditional_strata']['pixel_scale']['small']['tp'],0)
        self.assertEqual(new['ap50_by_class'],ref['ap50_by_class'])
        self.assertEqual(new['tracking'],ref['tracking'])

    def test_real_scoring_entry_calculates_and_records_policy_for_both_domains(self):
        from test_n17_research_zero_area import native_result
        cfg=dict(operating_protocol=dict(calibration_sha256='sha',algorithm_sha256='algorithm',nms_backend='original'),
                 _config_sha256='fixture',classes=['vehicle','pedestrian'],gates={'minimum_recall_iou50':{'vehicle':1}},
                 evaluation=dict(imgsz=1280,confidence_keep=.01,confidence_operating=.15,half=False,
                                 iou_nms=.7,max_det=300,warmup_frames=1))
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp)
            image,weights=base/'input.png',base/'model.pt'
            Image.fromarray(np.zeros((10,10,3),dtype=np.uint8)).save(image)
            weights.write_bytes(b'fixture')
            cfg['output_root']=str(base)
            gt=[dict(xyxy=[1,1,3,3],class_id='vehicle',track_id=None)]
            rows=[dict(role='model_val',key=d,frame_id=d,domain=d,camera_side='road',
                       namespace=dict(source_id=d,sensor_id='cam',episode_id='unit'),timestamp_s=0.,
                       image=str(image),image_sha256=ev.sha256(image),gt=gt if d=='SPD' else []) for d in ('SPD','CARLA')]
            model,audit,torch,track=MagicMock(),MagicMock(),MagicMock(),MagicMock()
            torch.cuda.get_device_name.return_value='fake'
            torch.cuda.max_memory_allocated.return_value=0
            audit.report.return_value={}
            track.track.return_value=()
            native=native_result([((1,1,3,3),.28,0),((1,1,1,4),.2,0),((0,0,3,3),.15,1)])
            calls={'backend':'original','postprocess_calls':0,'kernel_calls':0}
            def compute(**kwargs):
                calls['postprocess_calls']+=1; calls['kernel_calls']+=1
                return native
            model.predict.side_effect=compute
            @contextmanager
            def guard(name):
                self.assertEqual(name,'original')
                yield calls
            modules={'torch':torch,'ultralytics':SimpleNamespace(YOLO=lambda _:model,__version__='fixture'),
                     'ultralytics.utils.torch_utils':SimpleNamespace(get_flops=MagicMock())}
            run=base/'run'
            with patch.dict(sys.modules,modules), patch.object(core,'source_info',return_value={'protected_files':{}}), \
                    patch.object(core,'load_index',return_value=(rows,{'index_sha256':'fixture'})), \
                    patch.object(core,'overlay'), patch.object(core,'ByteTrack',return_value=track), \
                    patch('occluactisafe.experiments.visual_fonts.prepare_font_cache'), \
                    patch('occluactisafe.perception.nms_backend.locked_nms_backend',guard):
                r=core.evaluate_one(cfg,dict(family='YOLO11n',end2end=False),weights,'finetuned',17,run,forward_audit=audit,
                                    retain_zero_area=True,operating_policy=VehicleOperatingPoint(.35))
            import json
            logged=[json.loads(l) for l in (run/'逐帧预测跟踪与计时.jsonl').read_text(encoding='utf8').splitlines()]
            self.assertEqual([f['operating_indices'] for f in logged],[[2],[2]])
            self.assertEqual([f['zero_area_operating_fp'] for f in logged],[0,0])
            self.assertEqual([f['tracking_input_count'] for f in logged],[2,2])
            self.assertEqual([len(f['detections']) for f in logged],[3,3])
            self.assertEqual(r['domains']['SPD']['ap50_by_class']['vehicle'],1.)
            self.assertEqual(r['domains']['SPD']['tp'],0)
            self.assertEqual(r['domains']['CARLA']['false_positives_in_negative_frames'],1)
            self.assertEqual(r['actual_nms']['postprocess_calls'],3)
            self.assertTrue(r['operating_point']['timed_in_detector'])


class NmsBackend(unittest.TestCase):
    def test_both_paths_count_real_calls_and_restore_original_functions(self):
        from types import ModuleType
        from occluactisafe.perception import nms_backend as locked
        mods={k: ModuleType(k) for k in ('torch','ultralytics','ultralytics.utils','ultralytics.utils.nms',
                                         'torchvision','torchvision.ops','torchvision.ops.boxes')}
        nms=mods['ultralytics.utils.nms']
        mods['ultralytics.utils'].nms=nms
        tv,ops,boxes=mods['torchvision'],mods['torchvision.ops'],mods['torchvision.ops.boxes']
        tv.ops,ops.boxes=ops,boxes
        torch=mods['torch']
        torch.float32='fp32'
        torch._C=SimpleNamespace(_dispatch_has_kernel_for_dispatch_key=lambda *args:True)
        arg=SimpleNamespace(dtype='fp32',device=SimpleNamespace(type='cuda'))
        def native(*args):
            return 'kept'
        class TorchNMS:
            nms=staticmethod(native)
        nms.TorchNMS=TorchNMS
        nms.non_max_suppression=native
        ops.nms=native
        nms.__file__=boxes.__file__=__file__
        sha=ev.sha256(__file__)
        for mode in ('original','torchvision'):
            with self.subTest(mode=mode), patch.dict(sys.modules,mods), \
                    patch.object(locked,'ULTRA_NMS_SHA',sha), patch.object(locked,'TV_BOXES_SHA',sha):
                if mode=='original':
                    sys.modules.pop('torchvision')
                with locked.locked_nms_backend(mode) as report:
                    nms.non_max_suppression()
                    target=nms.TorchNMS.nms if mode=='original' else ops.nms
                    self.assertEqual(target(arg,arg,.7),'kept')
                    if mode=='torchvision':
                        with self.assertRaises(ValueError):
                            nms.TorchNMS.nms(arg,arg,.7)
                    self.assertEqual(report,dict(backend=mode,postprocess_calls=1,kernel_calls=1))
                self.assertIs(nms.TorchNMS.nms,native)
                self.assertIs(nms.non_max_suppression,native)
                self.assertIs(ops.nms,native)

    def test_unknown_mode_and_contaminated_original_mode_fail_before_prediction(self):
        from occluactisafe.perception import nms_backend as locked
        fake=SimpleNamespace(__file__=__file__)
        with patch.dict(sys.modules,{'torch':MagicMock(),'torchvision':MagicMock(),
                                     'ultralytics.utils':SimpleNamespace(nms=fake)}), \
                patch.object(locked,'ULTRA_NMS_SHA',ev.sha256(__file__)):
            for choice in ('unregistered','original'):
                with self.subTest(choice=choice), self.assertRaises(ValueError), locked.locked_nms_backend(choice):
                    self.fail('错误后端不能开始检测')


if __name__=='__main__':
    unittest.main()
