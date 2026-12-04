"""分辨率对照机制。使用元数据、仿真张量属性及临时目录，无GPU和模型推理。"""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from occluactisafe.experiments import resolution_trial as t
from occluactisafe.evaluation.detection_metrics import GroundTruthObject
from occluactisafe.perception.types import Detection


class BudgetTest(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.b=t.ForwardBudget(960, Path(self.tmp.name)/'前向.json')
        self.module=MagicMock()
        self.predictor=SimpleNamespace(model=SimpleNamespace(format='pt',fp16=False,
                 backend=SimpleNamespace(model=self.module)),args=SimpleNamespace(
                 compile=False,augment=False,visualize=False,embed=None),done_warmup=False)
        self.torch=SimpleNamespace(float32='f32',is_autocast_enabled=lambda:False)
        self.tensor=SimpleNamespace(dtype='f32',device=SimpleNamespace(type='cuda',index=0),ndim=4,shape=(1,3,544,960))
        ctx=patch.dict(sys.modules,{'torch':self.torch})
        ctx.start()
        self.addCleanup(ctx.stop)
        self.b.on_predict_start(self.predictor)

    def forward(self):
        self.b.before_forward(self.module,[self.tensor])

    def test_callback_suppresses_implicit_warmup_and_registers_hook_once(self):
        self.assertTrue(self.predictor.done_warmup)
        self.b.on_predict_start(self.predictor)
        self.module.register_forward_pre_hook.assert_called_once()
        self.b.close()
        self.module.register_forward_pre_hook.return_value.remove.assert_called_once()

    def test_duplicate_and_unallocated_forward_rejected_before_execution(self):
        with self.assertRaises(ValueError):self.forward()
        self.b.begin('warmup')
        self.forward()
        with self.assertRaises(ValueError):self.forward()
        self.assertEqual(self.b.counts['warmup'],1)
        self.b.finish()
        with self.assertRaises(ValueError):self.b.begin('model_val')

    def test_precision_resolution_or_batch_mismatch_rejects_before_debit(self):
        self.b.begin('warmup')
        for shape,precision,device in [((2,3,544,960),'f32','cuda'),((1,3,640,640),'f32','cuda'),
                                       ((1,3,544,960),'f16','cuda'),((1,3,544,960),'f32','cpu')]:
            self.tensor.shape,self.tensor.dtype,self.tensor.device.type=shape,precision,device
            with self.assertRaises(ValueError):self.forward()
        self.assertEqual(self.b.counts,{'warmup':0,'model_val':0})

    def test_exact_budget_and_overflow(self):
        for _ in range(t.WARM):
            self.b.begin('warmup')
            self.forward()
            self.b.finish()
        with self.assertRaises(ValueError):self.b.begin('warmup')
        self.b.end_warmup()
        with self.assertRaises(ValueError):self.b.verify_complete()
        for _ in range(t.SCORED):
            self.b.begin('model_val')
            self.forward()
            self.b.finish()
        self.b.verify_complete()
        with self.assertRaises(ValueError):self.b.begin('model_val')
        self.assertEqual(t.read_json(self.b.state_path)['observed_forward_starts'],{'warmup':20,'model_val':3185})

    def test_missing_forward_and_replaced_backend(self):
        self.b.begin('warmup')
        with self.assertRaises(ValueError):self.b.finish()
        self.predictor.model.backend.model=MagicMock()
        with self.assertRaises(ValueError):self.b.on_predict_start(self.predictor)

    def test_profiler_or_setup_copy_cannot_execute_before_predictor_is_bound(self):
        import copy
        model=MagicMock()
        model.model.names=dict(enumerate(t.CLASSES))
        self.b.attach(model,t.CLASSES,'8.4.197')
        guard=copy.deepcopy(model.model.register_forward_pre_hook.call_args.args[0])
        with self.assertRaisesRegex(ValueError,'额外模型副本'):
            guard(MagicMock(),[self.tensor])
        self.assertEqual(self.b.counts,{'warmup':0,'model_val':0})


class ReportTest(unittest.TestCase):
    def test_size_boundary_and_matching_at_operating_threshold(self):
        def gt(coords,kind='pedestrian'):
            return GroundTruthObject(class_id=kind,xyxy=coords,track_id=None)
        g=[gt((0,0,32,32)),gt((0,0,39,39)),gt((60,60,92,92)),gt((120,0,216,96)),
           gt((240,0,337,97)),gt((400,0,410,10),'cyclist')]
        p=[Detection((0,0,39,39),.8,'pedestrian'),Detection((60,60,92,92),.25,'pedestrian'),
           Detection((120,0,216,96),.2499,'pedestrian'),Detection((240,0,337,97),.8,'cyclist')]
        self.assertEqual([(scale,tp) for scale,_,tp in t.strata_for_frame(g,p)],
                         [('≤32 px',0),('32～96 px',1),('≤32 px',1),('32～96 px',0),('>96 px',0)])

    def test_zero_ground_truth_recall_and_no_empty_frames_are_undefined(self):
        result={'domains':{},'detector_p95_ms':10.0}
        for d,count in t.DOMAINS.items():
            result['domains'][d]={
                'by_class':{'vehicle':{'tp':1,'gt':2}},'false_positives_in_negative_frames':0,
                'negative_frames':0,'false_positives_per_empty_frame':None,
                'latency':{k:{'p95':10,'count':count} for k in ('detector_ms','detection_tracking_ms')}}
        rows=t.compare_domain_rows(960,result,t.CLASSES)
        self.assertEqual(next(r['数值'] for r in rows if r['指标']=='分类召回' and r['分层']=='vehicle'),.5)
        self.assertIsNone(next(r['数值'] for r in rows if r['指标']=='分类召回' and r['分层']=='traffic_cone'))
        self.assertIsNone(next(r['数值'] for r in rows if r['指标']=='每空帧误报'))
        self.assertEqual(rows[-1]['分母'],3185)

    def test_validate_paired_predictions_checks_order_and_missing_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            pred=Path(tmp)/'raw.jsonl'
            index=Path(tmp)/'index.jsonl'
            index.write_text(json.dumps({'key':'one','domain':'SPD','role':'model_val'})+'\n',encoding='utf-8')
            for content in ('',json.dumps({'key':'two','domain':'SPD','status':'empty'})):
                pred.write_text(content,encoding='utf-8')
                with self.assertRaises(ValueError):t.pedestrian_rows(960,index,pred)

    def test_existing_ticket_rejects_run_even_without_result_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            node=Path(tmp)
            (node/'03_验收证据'/t.EXPERIMENT).mkdir(parents=True)
            with patch.object(t,'evaluate_one') as evaluate, self.assertRaises(FileExistsError):
                t.run({'output_root':str(node)},Path('x'),Path('idx'),{})
            evaluate.assert_not_called()

    def test_interrupted_first_arm_preserves_budget_and_never_starts_second(self):
        with tempfile.TemporaryDirectory() as tmp:
            node=Path(tmp)
            with patch.object(t,'evaluate_one',side_effect=RuntimeError('模拟中断')) as evaluate:
                with self.assertRaisesRegex(RuntimeError,'模拟中断'):
                    t.run({'output_root':str(node),'evaluation':{}},Path('x'),Path('idx'),{})
                self.assertEqual(evaluate.call_count,1)
            state=t.read_json(node/'02_运行产物'/t.EXPERIMENT/'对照状态.json')
            self.assertEqual(state['status'],'failed_or_interrupted')
            self.assertEqual(state['arms']['960']['status'],'failed_or_interrupted')
            self.assertEqual(state['arms']['1280']['status'],'not_started')
            self.assertEqual(state['arms']['960']['forward_audit']['observed_forward_starts'],{'warmup':0,'model_val':0})


class ProjectEvaluatorTest(unittest.TestCase):
    def test_frozen_evaluator_uses_only_allocated_native_calls_and_stable_manifest(self):
        from types import ModuleType
        from PIL import Image
        import numpy as np
        from occluactisafe.experiments import detector_evaluation as core
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            weights=root/'example.pt'
            weights.write_bytes(b'cpu-only mechanism')
            image=root/'example.png'
            Image.fromarray(np.zeros((4,4,3),dtype='uint8')).save(image)
            rows=[dict(role='model_val',key=domain,frame_id=domain,domain=domain,camera_side='road',
                  image=str(image),image_sha256=t.sha256(image),gt=[dict(class_id='vehicle',xyxy=[0.,0.,2.,2.],track_id=None)],
                  namespace=dict(source_id=domain,sensor_id='cam',episode_id='unit'),timestamp_s=0.)
                  for domain in ('SPD','CARLA')]
            cfg={'output_root':str(root),'_config_sha256':'fixture','evaluation':dict(imgsz=960,
                 confidence_keep=.01,confidence_operating=.25,half=False,iou_nms=.7,max_det=300,warmup_frames=2),
                 'gates':{'minimum_recall_iou50':{'vehicle':.95}},'classes':list(t.CLASSES)}
            fake_torch=ModuleType('torch')
            fake_torch.float32='float32'
            fake_torch.is_autocast_enabled=lambda:False
            fake_torch.cuda=MagicMock()
            fake_torch.cuda.is_available.return_value=True
            fake_torch.cuda.get_device_name.return_value='fixture'
            fake_torch.cuda.get_device_properties.return_value=SimpleNamespace(uuid='fixture')
            fake_torch.cuda.max_memory_allocated.return_value=0
            torch_utils=ModuleType('ultralytics.utils.torch_utils')
            torch_utils.get_flops=MagicMock(side_effect=AssertionError('不允许分析算力'))
            ultra=ModuleType('ultralytics')
            ultra.__version__='8.4.197'
            class FakeModel:
                def __init__(self,_):
                    self.model=MagicMock()
                    self.model.names=dict(enumerate(t.CLASSES))
                    self.model.parameters.return_value=[]
                    self.module=MagicMock()
                    self.predictor=SimpleNamespace(model=SimpleNamespace(format='pt',fp16=False,backend=SimpleNamespace(model=self.module)),
                              args=SimpleNamespace(compile=False,embed=None,augment=False,visualize=False),done_warmup=False)
                def add_callback(self,event,function):
                    self.cb=function
                def predict(self,**kwargs):
                    self.cb(self.predictor)
                    if not self.predictor.done_warmup:
                        raise AssertionError('后端首次隐式预热仍开启')
                    hook=self.module.register_forward_pre_hook.call_args.args[0]
                    hook(self.module,[SimpleNamespace(dtype='float32',ndim=4,shape=(1,3,544,960),
                                                     device=SimpleNamespace(type='cuda',index=0))])
                    return []
            ultra.YOLO=FakeModel
            modules={'torch':fake_torch,'ultralytics':ultra,'ultralytics.utils.torch_utils':torch_utils}
            audit=t.ForwardBudget(960,root/'counts.json')
            with patch.dict(sys.modules,modules), patch.object(t,'WARM',2), patch.object(t,'SCORED',2), \
                    patch.object(core,'load_index',return_value=(rows,{'index_sha256':'fixture'})), \
                    patch.object(core,'source_info',return_value={'protected_files':{}}), \
                    patch.object(core,'overlay'), patch('occluactisafe.experiments.visual_fonts.prepare_font_cache'):
                where=root/'run'
                result=core.evaluate_one(cfg,{'family':'YOLO26x','end2end':True},weights,'finetuned_best',17,where,
                                         forward_audit=audit)
                self.assertEqual(result['status'],'completed')
                self.assertEqual(result['forward_budget']['observed_forward_starts'],{'warmup':2,'model_val':2})
                self.assertEqual(result,t.read_json(where/'验证指标.json'))
                self.assertEqual(result,t.read_json(where/'评测状态.json'))
                for entry in t.read_json(where/'产物清单.json'):
                    self.assertEqual(t.sha256(where/entry['path']),entry['sha256'])
                torch_utils.get_flops.assert_not_called()

    def test_signed_comparison_rechecks_all_files_source_links_and_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/t.EXPERIMENT
            root.mkdir()
            state=dict(status='completed',model='YOLO26x',seed=17,stage='finetuned_best',weight_sha256=t.WEIGHT,
                       snapshot={'index_sha256':t.INDEX,'manifest_sha256':t.MANIFEST},base_config_sha256=t.BASE,
                       model_val_by_domain=t.DOMAINS,actual_scored=6370,actual_warmup=40,actual_training=0,
                       ordered_model_val_keys_and_rgb_sha256=t.ORDERED,test_media_opened=0,arms={})
            sources={}
            raw_keys=t.hashlib.sha256()
            raw_lines=[]
            for d,count in t.DOMAINS.items():
                for i in range(count):
                    key=f'fixture_{d}_{i}'
                    raw_keys.update((key+'\t'+d+'\n').encode())
                    raw_lines.append(json.dumps(dict(key=key,domain=d,status='empty',error=None,
                                                     detector_ms=12.,detection_tracking_ms=12.))+'\n')
            plot_rows=[]
            for size in t.SIZES:
                arm=root/f'输入{size}'
                arm.mkdir()
                budget={'observed_forward_starts':{'warmup':20,'model_val':3185},'batch':1,'precision':'FP32',
                        'gpu':0,'imgsz':size,'warmup_complete':True,'pending_phase':None}
                state['arms'][str(size)]={'status':'completed','actual_frames':3185,'forward_audit':budget}
                result=dict(status='completed',errors=[],actual_frames=3185,split='model_val',stage='finetuned_best',
                            weight_sha256=t.WEIGHT,data_index_sha256=t.INDEX,forward_budget=budget,
                            detector_p95_ms=12.,domains={})
                for d,num in t.DOMAINS.items():
                    result['domains'][d]=dict(frames=num,by_class={k:{'tp':1,'gt':2} for k in t.CLASSES},
                        false_positives_in_negative_frames=0,negative_frames=60 if d=='CARLA' else 0,
                        false_positives_per_empty_frame=0. if d=='CARLA' else None,
                        latency={k:{'count':num,'p95':12.,'unit':'ms'} for k in ('detector_ms','detection_tracking_ms')})
                plot_rows.extend(t.compare_domain_rows(size,result,t.CLASSES))
                for name in ['≤32 px','32～96 px','>96 px']:
                    plot_rows.append(dict(分辨率=size,域='SPD',分层=name,指标='行人分层召回',分子=1,分母=2,数值=.5,单位='比例'))
                t.write_json(root/f'实际网络前向_{size}.json',budget)
                t.write_json(arm/'验证指标.json',result)
                (arm/'逐帧预测跟踪与计时.jsonl').write_text(''.join(raw_lines),encoding='utf8')
                frozen=root/f'冻结评测配置_{size}.yaml'
                frozen.write_text('fixture',encoding='utf8')
                for file in (arm/'逐帧预测跟踪与计时.jsonl',arm/'验证指标.json',frozen):
                    sources[file.relative_to(root).as_posix()]=t.sha256(file)
                t.write_json(arm/'产物清单.json',t.manifest(arm))
            t.write_json(root/'对照状态.json',state)
            with patch.dict('os.environ',{'MPLCONFIGDIR':str(Path(tmp)/'matplotlib')}):
                t.save_comparison(root,plot_rows,{'scope':'mechanism'},sources)
            entries=t.manifest(root)
            for path in root.glob('输入*/产物清单.json'):
                entries.append(dict(path=path.relative_to(root).as_posix(),bytes=path.stat().st_size,sha256=t.sha256(path)))
            index=root/'产物清单.json'
            t.write_json(index,entries)
            with patch.object(t,'ORDERED_KEYS',raw_keys.hexdigest()):
                self.assertEqual(t.verify_resolution(index,t.sha256(index))['status'],'verified')
            (root/'分辨率双域指标对照.csv').write_text('unexpected',encoding='utf8')
            with self.assertRaisesRegex(ValueError,'长度错误'):
                t.verify_resolution(index,t.sha256(index))


    def test_verify_rejects_hash_mismatch_and_incomplete_inventory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/t.EXPERIMENT
            root.mkdir()
            index=root/'产物清单.json'
            t.write_json(index,[])
            with self.assertRaisesRegex(ValueError,'总清单SHA不符'):
                t.verify_resolution(index,'wrong')
            (root/'额外文件').touch()
            with self.assertRaisesRegex(ValueError,'集合'):
                t.verify_resolution(index,t.sha256(index))


if __name__=='__main__':
    unittest.main()
