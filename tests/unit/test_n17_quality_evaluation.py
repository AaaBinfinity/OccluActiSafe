from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from occluactisafe.experiments import detector_quality_evaluation as quality
from occluactisafe.experiments.run_store import read_json, sha256, write_json


def stage(group, scopes=('>32',), pedestrian=(5,5,5), other=5, latency=50):
    weights={arm:group+arm for arm in quality.site.ARMS}
    arms={}
    for arm,tp in zip(weights,pedestrian):
        arms[arm]={'classes':{key:dict(tp=n,fp=10-n,fn=10-n) for key,n in (
            ('vehicle',other),('pedestrian',tp),('cyclist',other))}}
    measured={arm:{'SPD':latency,'CARLA':20} for arm in weights}
    passed={scope:dict(eligible=scope in scopes,decisions=arms) for scope in quality.SCOPES}
    return dict(score_stage=dict(phase='dev',weights=weights,data_index_sha256='data',scopes=passed),
                selected_group=group,weights=weights,eligible=bool(scopes),qualified_scopes=list(scopes),
                counts=quality.site.COUNTS['dev'],config_sha256='cfg',algorithm_sha256='alg',
                official_sha256='weights',protocol=quality.site.protocol('dev'),
                metrics_sha256={'official':'single_official'},training_identity={'gpu_uuid':'gpu'},measured_p95_ms=measured)


class QualityEvaluationTests(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.node=Path(temp.name)
        self.study=self.node/'02_运行产物'/quality.site.STUDY
        self.evidence=self.node/'03_验收证据'/quality.site.STUDY
        write_json(self.evidence/quality.PAUSE,dict(confirmation_opened=False,active_gpu_training_interrupted=False))

    def test_transfer_never_opens_holdout_and_irreversibly_blocks_legacy_freeze(self):
        receipt=quality.run('supersede',self.node)
        sentinel=self.evidence/quality.GLOBAL
        self.assertEqual(sha256(sentinel),read_json(receipt)['marker_sha256'])
        self.assertIs(read_json(sentinel)['confirmation_opened'],False)
        with self.assertRaisesRegex(ValueError,'冻结内容已改变'):
            quality.ev.freeze(sentinel,{'model':'YOLOv8x'})
        self.assertEqual(quality.supersede(self.study,self.evidence),quality.run('supersede',self.node))
        self.assertFalse((self.study/quality.QUALITY/'selected/confirm').exists())
        with patch.object(quality.ev,'expanded_models',side_effect=AssertionError('模型不应读取')):
            with self.assertRaisesRegex(ValueError,'旧五轮确认已经暂停'):
                quality.site.run('confirm',self.node)

    def test_transfer_refuses_prior_ticket_and_orphan_confirmation_without_touching_either(self):
        sentinel=self.evidence/quality.GLOBAL
        write_json(sentinel,{'model':'YOLOv8x','real':'permission'})
        frozen=sha256(sentinel)
        with self.assertRaisesRegex(ValueError,'真实确认授权'):
            quality.run('supersede',self.node)
        self.assertEqual(sha256(sentinel),frozen)
        sentinel.unlink()
        (self.study/quality.QUALITY/'selected/confirm').mkdir(parents=True)
        with self.assertRaisesRegex(ValueError,'已经出现确认尝试'):
            quality.run('supersede',self.node)
        self.assertFalse(sentinel.exists())

    def test_pilot_gate_uses_exact_epoch_improvement_not_best_recheck(self):
        base=dict(seed=17,baseline_q=.7,best_revalidation_q=.6,warm_best_sha256='w',warm_audit_sha256='a')
        for tag,value,expected in [('boundary',.705,True),('under',.704999999,False)]:
            path=self.study/tag
            with self.subTest(tag=tag), patch.object(quality,'warm_audit',return_value=dict(base,best_epoch_q=value)):
                result=quality.pilot_decision(path)
                self.assertIs(result['extend_29_43'],expected)
                self.assertIs(result['allowed'],expected)
                self.assertEqual(result,read_json(path/quality.QUALITY/quality.GATE))
                self.assertEqual(result,quality.pilot_decision(path))
            with patch.object(quality,'warm_audit',return_value=dict(base,best_epoch_q=.99)):
                with self.assertRaisesRegex(ValueError,'冻结内容已改变'):
                    quality.pilot_decision(path)

    def test_rank_scopes_then_worst_pedestrian_then_macro_then_latency_then_baseline(self):
        conditions=[
            (dict(scopes=('ALL',),pedestrian=(2,2,2)),dict(scopes=('>32','>96'),pedestrian=(9,9,9)),'baseline'),
            (dict(pedestrian=(10,10,4)),dict(pedestrian=(5,5,5)),'warm'),
            (dict(other=5),dict(other=6),'warm'),
            (dict(latency=50),dict(latency=49),'warm'),
            ({},{},'baseline'),
            (dict(scopes=()),dict(scopes=()),None),
        ]
        for cold,warm,expected in conditions:
            with self.subTest(cold=cold,warm=warm):
                groups={'baseline':stage('baseline',**cold),'warm':stage('warm',**warm)}
                decision=quality.compare_development(groups)
                self.assertEqual(decision['selected_group'],expected)
                self.assertEqual(decision['v1_group'],expected or 'baseline')

    def test_development_comparison_refuses_different_official_or_frame_set(self):
        for field,value in [('metrics_sha256',{'official':'second_forward'}),('counts',{}),('protocol',{}),
                            ('training_identity',{'gpu_uuid':'other'})]:
            with self.subTest(field=field):
                base,warm=stage('baseline'),stage('warm')
                warm[field]=value
                with self.assertRaisesRegex(ValueError,'各组开发帧'):
                    quality.compare_development({'baseline':base,'warm':warm})

    def test_baseline_stage_can_run_before_pilot_and_is_read_only_on_second_call(self):
        quality.run('supersede',self.node)
        with patch.object(quality,'official_asset',return_value=({},self.node/'official.pt','sha')), \
                patch.object(quality,'pilot_decision',side_effect=AssertionError('不应查看追加训练')), \
                patch.object(quality,'measure') as measured,patch.object(quality,'review_development') as review:
            result=quality.run('baseline-dev',self.node)
            self.assertEqual(measured.call_args.args[2:4],('baseline','dev'))
            review.assert_not_called()
            write_json(result,{'test':True})
            self.assertEqual(quality.run('baseline-dev',self.node),result)
            measured.assert_called_once()
            review.assert_called_once_with(self.study,'baseline',{},'sha')

    def test_dev_rescores_frozen_baseline_without_inference_and_only_trains_approved_arms(self):
        quality.run('supersede',self.node)
        for extend in (False,True):
            with self.subTest(extend=extend):
                pilot={'extend_29_43':extend}
                frozen=self.study/quality.QUALITY/'development/baseline/阶段结果.json'
                write_json(frozen,stage('baseline'))
                write_json(self.study/quality.QUALITY/quality.GATE,pilot)
                def additional(node,study,group,phase,*args):
                    self.assertEqual((group,phase),('warm','dev'))
                    value=stage(group,pedestrian=(8,8,8))
                    write_json(study/quality.QUALITY/'development'/group/'阶段结果.json',value)
                    return value
                with patch.object(quality,'official_asset',return_value=({},self.node/'off.pt','sha')), \
                        patch.object(quality,'pilot_decision',return_value=pilot), \
                        patch.object(quality,'review_development',return_value=stage('baseline')) as review, \
                        patch.object(quality,'measure',side_effect=additional) as measured:
                    path=quality.run('dev',self.node)
                    decision=read_json(path)
                    self.assertEqual(decision['selected_group'],'warm' if extend else 'baseline')
                    self.assertEqual(decision['confirmation_frames_used_to_select'],0)
                    self.assertEqual(measured.call_count,int(extend))
                    review.assert_called_once()
                    self.assertFalse((self.evidence/'质量选组'/quality.RELEASE).exists())
                    path.unlink()

    def test_both_dev_arms_reference_the_same_official_raw_directory(self):
        root=self.study/quality.QUALITY
        _,bc,base=quality.member_roots(root,'dev','baseline')
        _,wc,warm=quality.member_roots(root,'dev','warm')
        self.assertEqual(base['official'],warm['official'])
        self.assertNotEqual(bc,wc)
        self.assertNotEqual(base['seed_17'],warm['seed_17'])
        self.assertNotIn('official',quality.member_roots(root,'v1','baseline')[2])
        self.assertNotEqual(base['official'],quality.member_roots(root,'confirm','baseline')[2]['official'])

    def test_confirmation_refuses_empty_development_and_emits_no_ticket(self):
        quality.run('supersede',self.node)
        base=stage('baseline',scopes=())
        pilot={'extend_29_43':False}
        write_json(self.study/quality.QUALITY/'development/baseline/阶段结果.json',base)
        write_json(self.study/quality.QUALITY/quality.GATE,pilot)
        decision=quality.selection(self.study,pilot,{'baseline':base})
        write_json(self.study/quality.QUALITY/quality.SELECTION,decision)
        with patch.object(quality,'official_asset',return_value=({},self.node/'off.pt','sha')), \
                patch.object(quality,'pilot_decision',return_value=pilot), \
                patch.object(quality,'review_development',return_value=base), \
                patch.object(quality,'measure',side_effect=AssertionError('禁止确认前向')):
            with self.assertRaisesRegex(ValueError,'没有经过开发准入'):
                quality.run('confirm',self.node)
        self.assertFalse((self.evidence/'质量选组'/quality.RELEASE).exists())


if __name__=='__main__':
    unittest.main()
