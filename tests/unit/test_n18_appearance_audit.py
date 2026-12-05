import json
from pathlib import Path
import tempfile
import unittest

from occluactisafe.evaluation.audit_appearance_retrieval import _cell, _neighbor_check, _score


class AppearanceAuditTests(unittest.TestCase):
    def test_neighbors_must_be_distinct_selection_tracks_from_other_sequences(self):
        anchors={('v',i):(str(i),'site','vehicle',f't{i}') for i in (1,2,3)}
        refs=[dict(seq=str(i),side='v',site='site',category='vehicle',array_index=i,distance=i/5) for i in (1,2,3)]
        query=dict(category='vehicle',neighbors=refs,appearance=dict(xy_m=[1,2],center_uv=[10,20],optical_depth_m=12.))
        self.assertEqual(_neighbor_check(query,'site','v','4',anchors),3)
        with self.assertRaisesRegex(ValueError,'隔离'):_neighbor_check(query,'site','v','2',anchors)
        refs[2]=dict(refs[1])
        with self.assertRaisesRegex(ValueError,'重复'):_neighbor_check(query,'site','v','4',anchors)
        refs.pop()
        with self.assertRaisesRegex(ValueError,'独立支持'):_neighbor_check(query,'site','v','4',anchors)

    def test_common_and_changed_coverage_use_their_own_denominators(self):
        measured=_cell([(1.,4.),(2.,None),(None,8.),(None,None)])
        self.assertEqual((measured['baseline_valid'],measured['appearance_valid'],measured['common_valid'],
                          measured['lost_valid'],measured['new_valid']),(2,2,1,1,1))
        self.assertEqual(measured['common_baseline_p95_m'],1.)
        self.assertAlmostEqual(measured['appearance_p95_m'],7.8)

    def test_shutter_without_ground_truth_preserves_unmatched_tokens_and_baseline_fallback(self):
        key='camera'
        frames={key:dict(sequence_id='01',side='v',group='fit_selection')}
        refs={key:{'a':dict(distance_band='0_20',track_id='t',ground_truth_xy_m=[1.,0.]),
                   'b':dict(distance_band='0_20',track_id=None,ground_truth_xy_m=[2.,0.])}}
        pred={key:{'t':((0.,0.),(0.,0.))}}
        rows=[]
        for kind in ('nominal','shutter'):
            targets=[]
            for token,r in refs[key].items():
                xy=None if token=='b' else [0.,0.]
                error=1. if kind=='nominal' and xy else None
                targets.append(dict(token=token,track_id=r['track_id'],band='0_20',
                    gt_xy_m=r['ground_truth_xy_m'] if kind=='nominal' else None,
                    baseline_xy_m=xy,appearance_xy_m=xy,baseline_error_m=error,appearance_error_m=error))
            rows.append(dict(key=key,seq='01',side='v',group='fit_selection',reference_kind=kind,
                             reference_available=kind=='nominal',targets=targets))
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'rows.jsonl'
            def write():path.write_text(''.join(json.dumps(r)+'\n' for r in rows),'utf8')
            write()
            table=_score(path,frames,refs,pred)['fit_selection']
            shutter=table['shutter']['0_20']
            self.assertEqual((shutter['references'],shutter['measurable_reference'],shutter['matched'],
                              shutter['appearance_valid']),(2,0,1,0))
            self.assertEqual(table['nominal']['0_20']['baseline_p95_m'],1.)
            rows[0]['targets'][0]['appearance_error_m']=.1
            write()
            with self.assertRaisesRegex(ValueError,'逐目标地图误差'):_score(path,frames,refs,pred)
            rows[0]['targets'][0]['appearance_error_m']=1.
            for row in rows:row['targets'].pop()
            write()
            with self.assertRaisesRegex(ValueError,'分母'):_score(path,frames,refs,pred)


if __name__=='__main__':
    unittest.main()
