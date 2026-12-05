from contextlib import contextmanager
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from occluactisafe.experiments import detector_site_evaluation as site
from occluactisafe.experiments.run_store import read_json, sha256, write_json


def rows_and_split():
    rows, sites = [], {}
    train, dev, confirm, unused = [], [], [], []
    for name in sorted(site.SITES):
        sets = {k+'_episodes':[name+'-'+k] for k in ('fit','dev','confirm')}
        sites[name] = sets
        for role, keys in (('fit',train),('dev',dev),('confirm',confirm)):
            ep = sets[role+'_episodes'][0]
            for cam in ('vehicle-side','infrastructure-side'):
                key = ep+'/'+cam
                rows.append(dict(role='train',domain='SPD',key=key,camera_side=cam,image_sha256=key,
                                 namespace={'episode_id':ep}))
                (unused if role=='fit' and cam=='vehicle-side' else keys).append(key)
    for domain, role in (('CARLA','train'),('CARLA','model_val'),('SPD','model_val')):
        key = domain+role
        rows.append(dict(role=role, domain=domain, key=key, image_sha256=key))
        if role=='train':
            train.append(key)
    return rows,dict(sites=sites,train_keys=train,fit_unselected_keys=unused,dev_keys=dev),dict(confirm_keys=confirm)


class SiteEvaluationTests(unittest.TestCase):
    def test_complete_phase_rows_and_v1_never_select_training_frames(self):
        rows,split,held = rows_and_split()
        for phase,expect in (('dev',set(split['dev_keys'])|{'CARLAmodel_val'}),
                             ('confirm',set(held['confirm_keys'])|{'CARLAmodel_val'}),
                             ('v1',{'SPDmodel_val','CARLAmodel_val'})):
            selected = site.select_rows(iter(rows),split,held,phase)
            self.assertEqual({r['key'] for r in selected},expect)
            self.assertEqual([r['key'] for r in selected],[r['key'] for r in rows if r['key'] in expect])
            self.assertTrue(all(r['role']=='model_val' for r in selected))
        self.assertTrue(all('original_n15_role' not in r for r in rows))

    def test_missing_source_episode_or_test_role_and_duplicate_sha_refused(self):
        rows,split,held = rows_and_split()
        with self.assertRaisesRegex(ValueError,'缺失'):
            site.select_rows(rows[1:],split,held,'dev')
        contaminated = deepcopy(rows)
        contaminated[0]['image_sha256'] = rows[-1]['image_sha256']
        with self.assertRaisesRegex(ValueError,'相同媒体'):
            site.select_rows(contaminated,split,held,'dev')
        contaminated[0]['role']='test'
        with self.assertRaisesRegex(ValueError,'测试角色'):
            site.select_rows(contaminated,split,held,'dev')
        mixed = deepcopy(split)
        site_id = next(iter(mixed['sites']))
        mixed['sites'][site_id]['dev_episodes'] += mixed['sites'][site_id]['confirm_episodes']
        with self.assertRaisesRegex(ValueError,'角色冲突'):
            site.select_rows(rows,mixed,held,'dev')

    def test_raw_fixed_threshold_and_original_backend_for_v1(self):
        for p in ('dev','confirm','v1'):
            config = site.protocol(p)
            self.assertEqual((config['confidence_keep'],config['confidence_operating'],config['match_iou']),(.01,.25,.5))
            self.assertEqual((config['imgsz'],config['nms_backend']),
                             (960,'original') if p=='v1' else (1280,'torchvision'))
        self.assertEqual(site.COUNTS['dev'],{'SPD':4275,'CARLA':300})
        self.assertEqual(site.COUNTS['confirm'],{'SPD':4121,'CARLA':300})
        self.assertEqual(site.COUNTS['v1'],{'SPD':2885,'CARLA':300})

    def test_confirmation_arm_once_reopens_only_complete_receipt_without_nms(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out, proof = root/'confirm',root/'audit/official.json'
            out.mkdir()
            counter = dict(pending_phase=None,observed_forward_starts=dict(warmup=20,model_val=2))
            record = dict(postprocessing='standard_nms',forward_budget=counter)
            def native(folder, cfg, model, name, weight, digest, count):
                arm = folder/name
                if not arm.is_dir():
                    arm.mkdir()
                    write_json(arm/'验证指标.json',record)
                    write_json(arm/'产物清单.json',[dict(path='验证指标.json',sha256=sha256(arm/'验证指标.json'))])
                    write_json(folder/(name+'_封存.json'),dict(weight_sha256=digest))
                    write_json(folder/(name+'_前向计数.json'),counter)
                return record
            calls = []
            @contextmanager
            def backend(which):
                calls.append(which)
                yield dict(backend=which,postprocess_calls=22,kernel_calls=17)
            args = (out,{}, {},'official',None,'weight',2,'torchvision',(proof,{'arm':'official'}))
            with patch.object(site.ev,'evaluate_arm',side_effect=native), patch.object(site,'locked_nms_backend',side_effect=backend):
                self.assertEqual(site.run_arm(*args),record)
                self.assertEqual(site.run_arm(*args),record)
                self.assertEqual(calls,['torchvision'])
                (out/'official/验证指标.json').write_text('{}')
                with self.assertRaisesRegex(ValueError,'封存文件'):
                    site.run_arm(*args)
                (out/'official_实际NMS.json').unlink()
                with self.assertRaisesRegex(ValueError,'拒绝再次前向'):
                    site.run_arm(*args)
                self.assertEqual(calls,['torchvision'])

    def test_no_receipt_replay_after_failure_and_kernel_call_checks(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            args = (out,{}, {},'seed_17',None,'sha',3,'torchvision')
            @contextmanager
            def backend(which):
                yield {'backend':which,'postprocess_calls':1,'kernel_calls':0}
            with patch.object(site,'locked_nms_backend',side_effect=backend), patch.object(
                    site.ev,'evaluate_arm',side_effect=RuntimeError('fixture interruption')) as native:
                with self.assertRaisesRegex(RuntimeError,'interruption'):
                    site.run_arm(*args)
                self.assertTrue((out/'seed_17_NMS中断.json').is_file())
                with self.assertRaisesRegex(ValueError,'不能重放'):
                    site.run_arm(*args)
                self.assertEqual(native.call_count,1)
        for actual in (dict(backend='original',postprocess_calls=23,kernel_calls=23),
                       dict(backend='torchvision',postprocess_calls=22,kernel_calls=22),
                       dict(backend='torchvision',postprocess_calls=23,kernel_calls=0)):
            with self.assertRaisesRegex(ValueError,'NMS'):
                site.check_nms(actual,'torchvision',3)

    def test_development_raw_provenance_unanimity_and_recomputed_decision(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            pred_name, metric_name = '逐帧预测跟踪与计时.jsonl','验证指标.json'
            flat = out/'验证数据元信息'
            flat.mkdir()
            (flat/'逐帧数据索引.jsonl').write_text('{}\n',encoding='utf8')
            arms = ('official',*site.ARMS)
            weights = {k:k+'-sha' for k in arms}
            scores, metrics = {},{}
            for name in arms:
                child = out/name
                child.mkdir()
                (child/pred_name).write_text(json.dumps(name),encoding='utf8')
                item = dict(predictions_sha256=sha256(child/pred_name),weight_sha256=weights[name])
                scores[name] = item
                write_json(child/metric_name,item)
                metrics[name] = sha256(child/metric_name)
                write_json(out/(name+'_像素分层.json'),item)
                write_json(out/(name+'_封存.json'),dict(weight_sha256=weights[name],files={
                    pred_name:sha256(child/pred_name),metric_name:metrics[name]}))
                for suffix in ('_实际NMS.json','_前向计数.json'):
                    write_json(out/(name+suffix),{})
            candidates = {k:weights[k] for k in site.ARMS}
            stage = {'scopes':{s:dict(eligible=(s=='>96')) for s in site.SCOPES}}
            with patch.object(site,'score_stage',return_value=stage), patch.object(
                    site,'score_arm',side_effect=lambda rows,path,r:r):
                _,files=site.assemble_stage(out,'dev',scores)
                summary=dict(phase='dev',model=site.MODEL,weights=candidates,algorithm_sha256='alg',
                             official_sha256=weights['official'],split_sha256=site.SPLIT,confirmation_sha256=site.CONFIRMATION,
                             counts=site.COUNTS['dev'],protocol=site.protocol('dev'),artifacts=files,training_identity={'gpu_uuid':'fixture'},
                             metrics_sha256=metrics,score_stage=stage,qualified_scopes=['>96'],eligible=True)
                path=out/'阶段结果.json'
                write_json(path,summary)
                identity=summary['training_identity']
                self.assertEqual(site.check_development(out,candidates,'alg',weights['official'],identity)['qualified_scopes'],['>96'])
                with self.assertRaisesRegex(ValueError,'身份'):
                    site.check_development(out,candidates,'another',weights['official'],identity)
                summary['qualified_scopes']=['ALL']
                write_json(path,summary)
                with self.assertRaisesRegex(ValueError,'未达标或摘要'):
                    site.check_development(out,candidates,'alg',weights['official'],identity)
                (out/'seed_29'/pred_name).write_text('changed')
                with self.assertRaisesRegex(ValueError,'封存文件'):
                    site.check_development(out,candidates,'alg',weights['official'],identity)

    def test_training_identity_binds_three_independent_audits_and_gpu(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)
            weights={name:name+'-fixture' for name in site.ARMS}
            group=dict(model=site.MODEL,seeds=list(site.ev.SEEDS),split_sha256=site.SPLIT,initial_weight_sha256='official',
                       batch=2,nbs=2,epochs=5,imgsz=1280,gpu_uuid='gpu',source_fingerprint='code')
            write_json(out/'专项配方身份.json',group)
            for s in site.ev.SEEDS:
                name=f'seed_{s}'
                w={'best_sha256':weights[name]}
                write_json(out/name/'专项训练审计.json',dict(status='passed',weights=w,actual_epochs=5,image_exposures=27100))
                write_json(out/name/'专项训练任务.json',dict(weights=w,source_fingerprint_sha256='code'))
                write_json(out/name/site.MODEL/name/'训练状态.json', dict(gpu_uuid='gpu',source_fingerprint_sha256='code'))
            identity=site.training_identity(out,weights,'official')
            self.assertEqual(len(identity['files']),7)
            self.assertEqual(identity['gpu_uuid'],'gpu')
            write_json(out/'seed_43'/site.MODEL/'seed_43/训练状态.json',dict(gpu_uuid='other',source_fingerprint_sha256='code'))
            with self.assertRaisesRegex(ValueError,'硬件'):
                site.training_identity(out,weights,'official')
