from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"src"))
from occluactisafe.prediction.spd_window import Point,history,input_digest,local,world
from occluactisafe.evaluation.spd_forecast import coverage,future,scores


def points(count=100):
    return {i*100000:[Point(i*100000,i*100000,(float(i),.1*i),0,str(i))] for i in range(count)}


class ForecastTest(unittest.TestCase):
    def setUp(self):
        self.scaler={"mean":[0]*10,"scale":[1]*10}
        self.anchor=4_900_000
        self.pose=(450000.,4300000.,.14)

    def window(self,p,**kwargs):
        return history(p,self.anchor,self.anchor,self.pose,self.scaler,**kwargs)

    def test_two_targets_and_changed_future(self):
        import torch
        from occluactisafe.prediction.baselines.gru import MultiModalGRU
        torch.manual_seed(17)
        model=MultiModalGRU(future_steps=50,hidden_size=5).eval()
        data=points()
        (f,_),_=self.window(data)
        p={k:torch.as_tensor(v[None]) for k,v in f.items()}
        with torch.no_grad():
            before=model(**p)["pred"].clone()
        truth,_=future(data,self.anchor)
        self.assertEqual(len(truth),50)
        for t in list(data):
            if t>self.anchor:
                op=data[t][0]
                data[t]=[Point(t,t,(-999.,543.),0,op.frame)]
        (g,_),_=self.window(data)
        with torch.no_grad():
            after=model(**{k:torch.as_tensor(v[None]) for k,v in g.items()})["pred"]
        self.assertEqual(input_digest(f),input_digest(g))
        self.assertTrue(torch.equal(before,after))
        self.assertNotEqual(truth,future(data,self.anchor)[0])
        partial=points(50);partial.pop(500000)
        missing,why=self.window(partial)
        self.assertIsNone(missing)
        rows=[dict(role="fixture",side="vehicle",pixel_matched=True,metric_at_anchor=True,
                   rgb_history=idx,reference_history=0,future=[[1,2]],reasons=[]) for idx in (0,None)]
        rows[1]["reasons"]=[why]
        c=coverage(rows)["fixture"]
        self.assertEqual((c["all_anchor_targets"],c["common_scored"],c["rejection/incomplete_50_history"]),(2,1,1))

    def test_wrong_clock_missing_map_late_and_duplicate(self):
        p=points()
        self.assertEqual(self.window(p,map_required=True)[1],"missing_required_map")
        self.assertEqual(history(p,100,50,self.pose,self.scaler)[1],"invalid_decision_time")
        self.assertEqual(history(p,self.anchor,self.anchor,None,self.scaler)[1],"missing_legal_ego_pose")
        p[100000].append(p[100000][0])
        self.assertEqual(self.window(p)[1],"ambiguous_history_identity")
        p[100000]=[Point(100000,8_000_000,(9,9),0,"1")]
        self.assertEqual(self.window(p)[1],"incomplete_50_history")
        np.testing.assert_allclose(world(local([[450001.,4300010.]],self.pose),self.pose),[[450001.,4300010.]])
        self.assertTrue(scores(np.ones((6,50,2))*3,np.zeros(6),np.zeros((50,2)))["miss"])
