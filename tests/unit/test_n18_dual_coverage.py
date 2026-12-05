"""独立双臂评分的时刻、来源身份、错并、拆分及缺失分母。"""
import json
from pathlib import Path
import tempfile
import unittest

from occluactisafe.evaluation.spd_dual_coverage import DETAILS, score_coverage


EP = 'site-0001'


def track(side, name):
    return f'spd:{side}:{EP}:track-{name}'


def reference(n, target, v=None, r=None):
    return dict(sequence_id='0001',target_id=target,frame_id=f'{100+n:06}',paired_roadside_frame=f'{200+n:06}',
        vehicle_capture_s=float(n),roadside_capture_s=n-.1,vehicle_track_id=track('vehicle-side',v) if v else None,
        roadside_track_id=track('infrastructure-side',r) if r else None)


def agent(uid, cutoff, *members):
    sources = []
    for side, name, obs in members:
        sensor = 'vehicle-side' if side=='vehicle' else 'infrastructure-side'
        sources.append(dict(key=[EP,side,EP,sensor,track(sensor,name)],observation_time=obs,last_seen_time=obs,
            source_available_time=obs+.01,state_time=cutoff,age_s=cutoff-obs))
    return dict(unified_id=uid, sources=sources)


def snap(n, cutoff, sides, vehicle=(), joint=()):
    keys = [f'spd_vehicle-side_0001_{100+n:06}' if s=='v' else f'spd_infrastructure-side_0001_{200+n:06}' for s in sides]
    return dict(episode=EP,sequence='0001',cutoff_s=cutoff,frame_keys=keys,arms=dict(vehicle=dict(agents=vehicle),joint=dict(agents=joint)))


def evaluate(directory, references, online):
    root = Path(directory)
    for filename,rows in [('refs',references),('online',online)]:
        (root/filename).write_text(''.join(json.dumps(row)+'\n' for row in rows),'utf8')
    return score_coverage(root/'online',root/'refs',root/'out')


class DualCoverageTests(unittest.TestCase):
    def test_common_cutoff_and_stale_track_resolve_to_original_observed_identity(self):
        refs = [reference(1,'A','a'),reference(1,'B',r='b'),
                reference(2,'A',r='x'),reference(2,'B','a'),reference(3,'A','c'),reference(3,'B',r='b')]
        old = ('vehicle','a',1.)
        rows = [snap(1,1.01,'r'),snap(1,1.1,'v',[agent('v1',1.1,old)],
                [agent('j1',1.1,old),agent('j2',1.1,('roadside','b',.9))]),
                snap(2,2.05,'v'),snap(2,2.1,'r',[agent('v2',2.1,old)],
                [agent('j1',2.1,old),agent('j3',2.1,('roadside','x',1.9)),
                 agent('unknown',2.1,('vehicle','unattributed',2.))]),
                snap(3,3.1,'vr',[],[agent('mix',3.1,('vehicle','c',3.),('roadside','b',2.9))])]
        with tempfile.TemporaryDirectory() as tmp:
            result = evaluate(tmp,refs,rows)
            detail = [json.loads(s) for s in (Path(tmp)/'out'/DETAILS).read_text('utf8').splitlines()]
        self.assertEqual((result['reference_frames'],result['physical_targets']),(6,2))
        self.assertEqual([r['cutoff_s'] for r in detail],[1.1,1.1,2.1,2.1,3.1,3.1])
        self.assertEqual(detail[2]['arms']['vehicle']['candidates'][0]['sources'][0]['physical_ids'],['A'])
        self.assertEqual(detail[3]['arms']['vehicle']['status'],'missed')
        v,j=result['arms']['vehicle'],result['arms']['joint']
        self.assertEqual((v['correct_frames'],v['identity_switches'],v['observed_to_missing_breaks'],v['comparable_consecutive_frames']),(2,1,1,4))
        self.assertEqual((j['split_frames'],j['wrong_merge_frames'],j['correct_frames'],j['source_group_audit']['unattributed_agents']),(1,2,2,1))
        self.assertEqual(result['paired'],dict(both_correct=1,vehicle_only=1,joint_only=1,both_missed=1,with_identity_issue=3,neither_correct=3))
        self.assertIsNone(result['actual_lead_s'])

    def test_ambiguous_or_partly_unattributed_group_never_counts_correct(self):
        refs = [reference(1,'A','shared','a'),reference(1,'B','shared')]
        rows = [snap(1,1.1,'vr',[agent('u',1.1,('vehicle','shared',1.))],
                     [agent('j',1.1,('roadside','a',.9),('vehicle','orphan',1.))])]
        with tempfile.TemporaryDirectory() as tmp:
            result = evaluate(tmp,refs,rows)
        self.assertEqual(result['arms']['vehicle']['ambiguous_frames'],2)
        self.assertEqual(result['arms']['vehicle']['wrong_merge_frames'],0)
        self.assertEqual(result['arms']['joint']['ambiguous_frames'],1)
        self.assertEqual(result['arms']['joint']['correct_frames'],0)

    def test_continuous_tracks_require_two_adjacent_correct_frames(self):
        refs=[reference(1,'A','a'),reference(2,'A','a'),reference(1,'B','b'),reference(3,'B','b')]
        rows=[]
        for n,names in ((1,'ab'),(2,'a'),(3,'b')):
            agents=[agent(name,n+.1,('vehicle',name,float(n))) for name in names]
            rows.append(snap(n,n+.1,'vr',agents,agents))
        with tempfile.TemporaryDirectory() as tmp:
            result=evaluate(tmp,refs,rows)
        self.assertEqual(result['arms']['vehicle']['covered_tracks'],2)
        self.assertEqual(result['arms']['vehicle']['continuous_tracks'],1)
        self.assertEqual(result['arms']['vehicle']['linked_consecutive_frames'],1)

    def test_incomplete_replay_future_source_and_remote_source_in_vehicle_are_rejected(self):
        cases=[([snap(1,1.1,'v')],'双侧共同截止'),
               ([snap(1,1.1,'vr',[agent('v',1.1,('vehicle','a',2.))])],'时钟'),
               ([snap(1,1.1,'vr',[agent('v',1.1,('roadside','a',.9))])],'来源命名空间')]
        for rows,reason in cases:
            with self.subTest(reason=reason), tempfile.TemporaryDirectory() as tmp:
                with self.assertRaisesRegex(ValueError,reason):evaluate(tmp,[reference(1,'A','a')],rows)


if __name__=='__main__':
    unittest.main()
