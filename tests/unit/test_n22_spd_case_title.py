import unittest

import numpy as np

from scripts.redraw_n22_spd_rc_cases import DEV, plt, text_bounds, trajectory_case


class SPDCaseTitles(unittest.TestCase):
    def setUp(self):
        plt.rcParams.update({"font.sans-serif":["Microsoft YaHei","SimHei","DejaVu Sans"],"axes.unicode_minus":False})
        self.meta=[{"history":[{"xy_m":[10.,5.]},{"xy_m":[10.,7.]}]}]
        self.case={"future":[[11.,9.],[12.,10.]],"gt_track_id":"003991","role":DEV,"key":"spd_infrastructure-side_0052_009629",
                   "rgb_history":None,"reference_history":0}
        self.xy=np.arange(6*2*2,dtype="float64").reshape(1,6,2,2)+10
        self.logits=np.array([[2.,1.,0.,-1.,-2.,.5]])

    def test_single_panel_complete_title_fits_and_every_coordinate_is_raw(self):
        fig,name=trajectory_case(self.case,self.meta,self.xy,self.logits,"reference_only")
        self.addCleanup(plt.close,fig)
        view=text_bounds(fig)
        self.assertEqual(name,"开发实际轨迹_仅标注臂可评")
        self.assertEqual(view["title"].splitlines(),["开发 · 仅标注臂可评 · 目标 003991 · 种子 17",self.case["key"]])
        self.assertGreaterEqual(fig.get_figwidth(),8.)
        lines=fig.axes[0].lines
        self.assertEqual(len(lines),8)
        np.testing.assert_array_equal(lines[1].get_xydata(),np.array(self.case["future"])-[10.,7.])
        for line,raw in zip(lines[2:],self.xy[0],strict=True):
            np.testing.assert_array_equal(line.get_xydata(),raw-[10.,7.])
        self.assertEqual(lines[2].get_label(),"模式1 56%")

    def test_common_case_keeps_two_original_axes_and_both_histories(self):
        case={**self.case,"rgb_history":0}
        fig,name=trajectory_case(case,self.meta,self.xy,self.logits,"common")
        self.addCleanup(plt.close,fig)
        self.assertEqual(name,"开发实际轨迹_共同可评")
        self.assertEqual([a.lines[0].get_label() for a in fig.axes],["感知历史","标注历史"])
        self.assertEqual(len(text_bounds(fig)["title"].splitlines()),1)


if __name__=="__main__":
    unittest.main()
