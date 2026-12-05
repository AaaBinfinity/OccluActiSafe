from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from occluactisafe.experiments import detector_joint_evaluation as joint
from occluactisafe.experiments.run_store import read_json,sha256,write_json


def example(name,scopes=(),fine_tp=4,broad=True,ped=(6,6,6),other=6,p95=51):
    weights={a:name+a for a in joint.site.ARMS}
    classes={k:dict(tp=fine_tp,fp=10-fine_tp,fn=10-fine_tp) for k in ('vehicle','pedestrian','cyclist')}
    scopes_score={s:dict(eligible=s in scopes,decisions={a:dict(classes=classes) for a in weights}) for s in joint.SCOPES}
    vru={a:dict(pedestrian_tp=n,pedestrian_gt=10,
                broad_counts={c:dict(tp=other,fp=10-other,fn=10-other) for c in ('vehicle','vulnerable_road_user')},
                e2e_p95_ms={'SPD':p95,'CARLA':57}) for a,n in zip(weights,ped)}
    return dict(selected_group=name,score_stage=dict(phase='dev',data_index_sha256='keys',weights=weights,scopes=scopes_score),
                weights=weights,qualified_scopes=list(scopes),eligible=bool(scopes),vru_stage=dict(qualified=broad,summaries=vru),
                official_sha256='official',config_sha256='cfg',counts=joint.site.COUNTS['dev'],algorithm_sha256='alg',
                protocol={'vru_observation':joint.MODE},training_identity={'gpu_uuid':'gpu'},metrics_sha256={'official':'shared'},
                measured_p95_ms={a:{'SPD':35,'CARLA':40} for a in weights})


class JointTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.node,self.study,self.proof=joint.paths(Path(tmp.name))
        write_json(self.proof/joint.quality.PAUSE,dict(confirmation_opened=False,active_gpu_training_interrupted=False))
        joint.quality.run('supersede',self.node)

    def test_joint_handoff_permanently_blocks_frozen_quality_host_and_reenters(self):
        with patch.object(joint.quality,'official_asset',side_effect=AssertionError('禁止模型或数据访问')):
            marker=joint.run('supersede',self.node)
            self.assertEqual(joint.run('supersede',self.node),marker)
        old=self.proof/'质量选组'/joint.quality.RELEASE
        self.assertEqual(sha256(old),read_json(marker)['old_quality_marker_sha256'])
        self.assertIs(read_json(marker)['confirmation_opened'],False)
        with self.assertRaisesRegex(ValueError,'冻结内容已改变'):
            joint.ev.freeze(old,{'schema':'n17-quality-once-v1','selected_group':'warm'})
        self.assertFalse((self.study/joint.JOINT/'selected/confirm').exists())

    def test_handoff_keeps_existing_real_permission_or_confirmation_attempt(self):
        old=self.proof/'质量选组'/joint.quality.RELEASE
        write_json(old,{'schema':'n17-quality-once-v1','selected_group':'baseline'})
        saved=sha256(old)
        with self.assertRaisesRegex(ValueError,'真实确认授权'):
            joint.run('supersede',self.node)
        self.assertEqual(saved,sha256(old))
        self.assertFalse((self.proof/joint.LEDGER/joint.TRANSFER).exists())
        old.unlink()
        (self.proof/'质量选组/一次确认臂').mkdir()
        with self.assertRaisesRegex(ValueError,'已经开启'):
            joint.run('supersede',self.node)
        self.assertFalse(old.exists())

    def test_fine_precedes_broad_and_both_fine_evaluations_must_support_the_scope(self):
        both={'baseline':example('baseline',scopes=('>96',),broad=False),'warm':example('warm',scopes=('ALL',))}
        earlier={'baseline':example('baseline',scopes=('>96',)),'warm':example('warm',scopes=())}
        d=joint.choose(both,earlier)
        self.assertEqual((d['selected_group'],d['qualification_route']),('baseline','fine'))
        self.assertEqual(d['fine_scopes'],{'baseline':['>96'],'warm':[]})
        earlier['warm']['official_sha256']='other'
        with self.assertRaisesRegex(ValueError,'帧或权重不同'):
            joint.choose(both,earlier)

    def test_broad_requires_all_seeds_then_ranks_worst_recall_f1_latency_and_baseline(self):
        for b,w,result in [
            (dict(broad=False,ped=(9,9,9)),dict(),'warm'),
            (dict(ped=(9,9,1)),dict(ped=(5,5,5)),'warm'),
            (dict(other=2),dict(other=3),'warm'),
            (dict(p95=65),dict(p95=64),'warm'),({},{},'baseline'),
            (dict(broad=False),dict(broad=False),None),
        ]:
            groups={'baseline':example('baseline',**b),'warm':example('warm',**w)}
            with self.subTest(b=b,w=w):
                decision=joint.choose(groups,groups)
                self.assertEqual((decision['selected_group'],decision['qualification_route']),(result,'vru' if result else None))
                self.assertEqual(decision['confirmation_frames_used_to_select'],0)

    def test_undefined_broad_denominators_remain_unavailable(self):
        s=example('baseline',broad=False)
        for val in s['vru_stage']['summaries'].values():
            val['pedestrian_gt']=0
            for klass in val['broad_counts']:
                val['broad_counts'][klass]=dict(tp=0,fp=0,fn=0)
        d=joint.choose({'baseline':s},{'baseline':s})
        self.assertIsNone(d['selected_group'])
        self.assertIsNone(d['vru_groups']['baseline']['worst_macro_f1'])
        self.assertIsNone(d['vru_groups']['baseline']['worst_pedestrian_vru_recall'])

    def test_baseline_only_uses_shared_original_official_and_can_precede_pilot(self):
        joint.run('supersede',self.node)
        with patch.object(joint.quality,'official_asset',return_value=({},Path('official.pt'),'off')), \
                patch.object(joint,'stage') as stage, patch.object(joint,'development',side_effect=AssertionError('pilot')):
            report=joint.run('baseline-dev',self.node)
            self.assertTrue(stage.call_args.kwargs['create'])
            write_json(report,{'unit':True})
            self.assertEqual(joint.run('baseline-dev',self.node),report)
            self.assertFalse(stage.call_args.kwargs['create'])
        _,_,base=joint.quality.member_roots(self.study/joint.JOINT,'dev','baseline')
        _,_,warm=joint.quality.member_roots(self.study/joint.JOINT,'dev','warm')
        self.assertEqual(base['official'],warm['official'])
        self.assertNotEqual(base['seed_17'],warm['seed_17'])

    def test_verify_cannot_open_holdout_if_v1_or_confirmation_incomplete(self):
        manifest=self.study/joint.JOINT/'selected/confirm/阶段结果.json'
        write_json(manifest,{'unseen':True})
        with patch.object(joint,'stage',side_effect=AssertionError('不应查看确认记录')):
            with self.assertRaisesRegex(ValueError,'首先完整封存'):
                joint.verify_admission(self.node)

    def test_release_requires_frozen_dev_scores_and_zero_orphan_attempts(self):
        decision={'selected_group':None}
        with patch.object(joint,'stage',side_effect=AssertionError('禁止开启确认')):
            with self.assertRaisesRegex(ValueError,'没有通过开发准入'):
                joint.confirmed_stage(self.node,self.study,self.proof,decision,{},('m','p','h'),create=True)
        joint.run('supersede',self.node)
        root=self.study/joint.JOINT
        dev=example('baseline')
        dev['vru_algorithm_sha256']='vru'
        write_json(root/'development/baseline/阶段结果.json',dev)
        decision=joint.choose({'baseline':dev},{'baseline':dev})
        decision['selected_dev_sha256']=sha256(root/'development/baseline/阶段结果.json')
        write_json(root/joint.SELECTION,decision)
        orphan=self.proof/joint.LEDGER/'一次确认臂'
        orphan.mkdir()
        with self.assertRaisesRegex(ValueError,'全局票据丢失'):
            joint.confirmed_stage(self.node,self.study,self.proof,decision,{'baseline':dev},('m','p','h'),create=True)
        orphan.rmdir()
        with patch.object(joint,'stage') as stage:
            joint.confirmed_stage(self.node,self.study,self.proof,decision,{'baseline':dev},('m','p','h'),create=True)
            released=stage.call_args.kwargs['release']
            self.assertEqual(released['weights'],dev['weights'])
            self.assertTrue(released['vru_development_qualified'])
            self.assertEqual(released['fine_scopes'],[])
            self.assertEqual(released,read_json(self.proof/joint.LEDGER/joint.RELEASE))

    def test_v1_waits_for_the_same_previously_scheduled_original_weights(self):
        joint.run('supersede',self.node)
        old=self.study/joint.quality.QUALITY/joint.quality.SELECTION
        write_json(old,dict(selected_group=None,v1_group='baseline'))
        d=dict(selected_group=None,v1_group='baseline')
        with patch.object(joint,'development',return_value=({},d)),patch.object(joint.quality,'official_asset',return_value=('m','p','h')), \
                patch.object(joint,'v1_stage') as measure:
            with self.assertRaisesRegex(ValueError,'禁止重复前向'):
                joint.run('v1',self.node)
            measure.assert_not_called()


if __name__=='__main__':
    unittest.main()
