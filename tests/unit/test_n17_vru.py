"""N17 VRU补充输出的纯机制夹具，不读取任何数据集。"""
import copy
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch
from PIL import Image
from occluactisafe.experiments import detector_evaluation as core
from occluactisafe.perception.types import Detection, Detections
from occluactisafe.experiments.detector_vru import (
    PROTOCOL, VRU, StageAccumulator, count_frame, gates, map_predictions, report_counts,
    score_sealed_vru, timed_detector_call,
)


def det(cls="pedestrian",box=(0,0,10,10),p=.8):
    return dict(class_id=cls,xyxy=list(box),score=p)


def gt(cls="pedestrian",box=(0,0,10,10)):
    return dict(class_id=cls,xyxy=list(box))


def count(g,d):
    c,e=count_frame(g,map_predictions(d,"test"));return report_counts(c),e


def record(key,domain,ds):
    return dict(key=key,domain=domain,status="ok" if ds else "empty",detections=ds,error=None,detector_ms=10)


def row(key,domain,g):
    return dict(key=key,domain=domain,gt=g,width=200,height=200,camera_side="infrastructure-side",
                namespace=dict(episode_id="road-001"))


def observed_record(key,domain,ds,source):
    native=[SimpleNamespace(**item) for item in ds]
    _,observation,start,fine,coarse=timed_detector_call(lambda:(None,native,None),lambda:None)
    rec=record(key,domain,ds)
    rec.update(detector_ms=(fine-start)*1000, vru_end_to_end_ms=(coarse-start)*1000,
               vru_mapping_ms=(coarse-fine)*1000, detection_tracking_ms=(coarse-start)*1000+1,
               vru_observation={"source_id":source+"/"+key, **observation})
    return rec


class MappingTests(unittest.TestCase):
    def test_fine_tags_with_sources_and_stable_nms(self):
        raw=[det("cyclist",p=.75),det(p=.75),det("vehicle",p=.75),det("traffic_cone",p=.3),det(p=.2499)]
        keep=copy.deepcopy(raw);m=map_predictions(raw,"arm/frame")
        self.assertEqual(raw,keep)
        self.assertEqual([(d.class_id,d.original_class,d.raw_index) for d in m.kept],[("vehicle","vehicle",2),(VRU,"cyclist",0)])
        self.assertEqual(m.suppressed,((1,0),));self.assertEqual(len(m.raw),5)
        self.assertEqual([x.raw_index for x in m.extras],[3]);self.assertTrue(all(d.source_id=="arm/frame" for d in m.kept))

    def test_nms_strict_and_confidence_inclusive(self):
        ds=[det(box=(0,0,10,1),p=.25),det(box=(0,0,7,1),p=.25),det(box=(0,0,7.01,1),p=.25)]
        m=map_predictions(ds,"test")
        self.assertEqual([d.raw_index for d in m.kept],[0,1])
        self.assertEqual(m.suppressed,((2,0),))

    def test_fine_misclassification_and_double_counting(self):
        r,e=count([gt(),gt("cyclist")],[det("cyclist"),det("cyclist",p=.5)])
        self.assertEqual(r["broad"][VRU]["tp"],1);self.assertEqual(r["broad"][VRU]["fn"],1)
        self.assertEqual(sum(v["matched_other_fine"] for v in r["by_gt_fine"].values())+
                         sum(v["matched_same_fine"] for v in r["by_gt_fine"].values()),1)
        r,_=count([gt(),gt("cyclist",(30,30,45,45))],[det("cyclist")])
        self.assertEqual(r["by_gt_fine"]["pedestrian"]["matched_other_fine"],1)
        self.assertEqual(r["by_gt_fine"]["pedestrian"]["fine_fn_now_broad_tp"],1)
        self.assertEqual(r["by_gt_fine"]["cyclist"]["no_any_retained_geometry"],1)

    def test_wrong_category_low_only_and_zero_area(self):
        r,_=count([gt(),gt("cyclist",(60,60,70,70))],[det("vehicle"),det("cyclist",(60,60,70,70),.15),det("pedestrian",(30,30,30,30),.9)])
        self.assertEqual(r["by_gt_fine"]["pedestrian"]["only_other_broad_geometry_at_operating"],1)
        self.assertEqual(r["by_gt_fine"]["cyclist"]["low_only_geometry"],1)
        self.assertEqual(r["broad"][VRU]["fp"],1)
        self.assertIsNone(r["broad"]["vehicle"]["recall"])

    def test_nonfinite_or_inverted_pred_rejected_even_when_low(self):
        for item in (det(p=float("nan")),det(box=(20,0,10,4),p=.1),det("person"),det(p=1.1)):
            with self.assertRaises(ValueError):map_predictions([item],"test")


class GateTests(unittest.TestCase):
    def stage(self,live=False):
        a=StageAccumulator()
        good=[det("pedestrian"),det("cyclist",(20,20,30,30)),det("vehicle",(40,40,60,60))]
        targets=[gt(x["class_id"],x["xyxy"]) for x in good]
        for domain,n in (("SPD",1),("CARLA",300)):
            for i in range(n):
                key=domain+str(i);empty=domain=="CARLA" and i<60
                ds=([det("barrowlist")] if i<6 else []) if empty else good
                data=observed_record(key,domain,ds,"fixture") if live else record(key,domain,ds)
                a.add(row(key,domain,[] if empty else targets),data,"fixture")
        return a.finish({"SPD":1,"CARLA":300})

    def test_replay_has_no_measured_qualification(self):
        result=self.stage()
        self.assertEqual(result["negative_fp_broad"],0);self.assertEqual(result["negative_fp_extras"],6)
        self.assertIsNone(result["timing"]["SPD"]["same_run_e2e_p95_ms"])
        official=copy.deepcopy(result);official["scores"]["SPD"]["macro_f1"]=.9
        gate=gates(result,official);self.assertTrue(gate["score_and_empty_pass"]);self.assertFalse(gate["qualified"])

    def test_actual_call_provenance_rare_class_and_strict_baseline(self):
        score=self.stage(live=True);official=copy.deepcopy(score)
        self.assertFalse(gates(score,official)["qualified"])
        official["scores"]["SPD"]["macro_f1"]=.99
        self.assertTrue(gates(score,official)["qualified"])
        score["scores"]["SPD"]["by_gt_fine"]["pedestrian"]["detected_as_broad_recall"]=.49
        self.assertFalse(gates(score,official)["qualified"])
        with self.assertRaises(ValueError):
            StageAccumulator().add(row("f","SPD",[]),observed_record("f","SPD",[det()],"other"),"run")

    def test_no_duplicate_or_missing_frames(self):
        row0=row("f","SPD",[]);rec=record("f","SPD",[])
        acc=StageAccumulator();acc.add(row0,rec,"run")
        with self.assertRaises(ValueError):acc.add(row0,rec,"run")
        with self.assertRaises(ValueError):acc.finish({"SPD":1,"CARLA":300})


class NativeTimingTests(unittest.TestCase):
    def test_timer_one_forward_two_synchronizations_and_shared_start(self):
        clock=Mock(side_effect=[1.,1.03,1.04])
        sync=Mock()
        raw=[Detection((1,1,5,5),.8,"cyclist")]
        predict=Mock(return_value=("fine",raw,None))
        packet,mapped,t0,t1,t2=timed_detector_call(predict,sync,clock=clock)
        predict.assert_called_once_with()
        self.assertEqual(sync.call_count,2)
        self.assertIs(packet[1],raw)
        self.assertEqual(mapped["detections"][0]["class_id"],VRU)
        self.assertEqual((t0,t1,t2),(1.,1.03,1.04))

    def test_native_entry_uses_same_rgb_and_exports_both_latencies(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            img=root/"fixture.png"
            Image.new("RGB",(10,10)).save(img)
            weights=root/"fixture.pt"
            weights.write_bytes(b"fixture")
            rows=[]
            for d in ("SPD","CARLA"):
                r=row(d,d,[dict(gt(),track_id=None)] if d=="SPD" else [])
                r.update(role="model_val",frame_id=d,timestamp_s=0.,image=str(img),image_sha256=core.sha256(img),
                         width=10,height=10,namespace=dict(source_id=d,sensor_id="cam",episode_id="fixture"))
                rows.append(r)
            cfg=dict(output_root=str(root),_config_sha256="fixture",classes=["cyclist"],
                     gates={"minimum_recall_iou50":{"cyclist":.5}},evaluation=dict(imgsz=1280,confidence_keep=.01,
                     confidence_operating=.25,half=False,iou_nms=.7,max_det=300,warmup_frames=1,vru_observation=PROTOCOL))
            def forward(rgb,*,frame_id,timestamp_s,namespace):
                self.assertEqual(rgb.shape,(10,10,3))
                items=(Detection((0,0,10,10),.8,"cyclist"),)
                frame=Detections(frame_id,timestamp_s,10,10,namespace,items)
                return frame,items
            adapter=MagicMock()
            adapter.detect_for_scoring.side_effect=forward
            torch=MagicMock()
            torch.cuda.is_available.return_value=True
            torch.cuda.get_device_name.return_value="mechanism"
            torch.cuda.max_memory_allocated.return_value=0
            tracker=MagicMock()
            tracker.track.return_value=()
            audit=MagicMock()
            audit.report.return_value={}
            mods={"torch":torch,"ultralytics":SimpleNamespace(YOLO=MagicMock(),__version__="fixture"),
                  "ultralytics.utils.torch_utils":SimpleNamespace(get_flops=Mock())}
            with (patch.dict(sys.modules,mods),patch.object(core,"ByteTrack",return_value=tracker),
                  patch.object(core,"UltralyticsDetector",return_value=adapter),
                  patch.object(core,"source_info",return_value={"protected_files":{}}),
                  patch.object(core,"load_index",return_value=(rows,{"index_sha256":"fixture"})),
                  patch.object(core,"overlay"),patch("occluactisafe.experiments.visual_fonts.prepare_font_cache")):
                result=core.evaluate_one(cfg,dict(family="YOLOv8x",end2end=False),weights,"finetuned",17,root/"run",
                                         forward_audit=audit,retain_zero_area=True)
            self.assertEqual(adapter.detect_for_scoring.call_count,3)  # 一次预热、每域一帧
            self.assertEqual(audit.finish.call_count,3)
            records=[json.loads(l) for l in (root/"run/逐帧预测跟踪与计时.jsonl").read_text(encoding="utf8").splitlines()]
            for r in records:
                self.assertGreaterEqual(r["vru_end_to_end_ms"],r["detector_ms"])
                self.assertEqual(r["detections"][0]["class_id"],"cyclist")
                self.assertEqual(r["vru_observation"]["detections"][0]["class_id"],VRU)
                self.assertEqual(r["vru_observation"]["source_id"],result["weight_sha256"]+"/"+r["key"])
                self.assertEqual(result["domains"][r["domain"]]["latency"]["vru_end_to_end_ms"]["p95"],
                                 r["vru_end_to_end_ms"])

    def test_offline_verifier_requires_real_observer_receipts_and_all_frames(self):
        weight="a"*64;rows=[];records=[]
        for domain,n in (("SPD",1),("CARLA",300)):
            for i in range(n):
                key=domain+str(i);g=[] if domain=="CARLA" and i<60 else [gt()]
                rows.append(row(key,domain,g))
                records.append(observed_record(key,domain,[det("cyclist")] if g else [],weight))
        import numpy as np
        domains={}
        for d in ("SPD","CARLA"):
            times=[r["vru_end_to_end_ms"] for r in records if r["domain"]==d]
            domains[d]=dict(frames=len(times),latency={"vru_end_to_end_ms":dict(count=len(times),unit="ms",p95=float(np.percentile(times,95)))})
        metrics=dict(status="completed",errors=[],vru_protocol=PROTOCOL,weight_sha256=weight,
                     actual_frames=len(rows),expected_frames=len(rows),domains=domains,
                     family="YOLOv8x",stage="finetuned",seed=17,config_sha256="cfg",data_index_sha256="index")
        with TemporaryDirectory() as tmp:
            raw=Path(tmp)/"fixture.jsonl"
            def save():
                raw.write_text("".join(json.dumps(r)+"\n" for r in records),encoding="utf8")
            save()
            result=score_sealed_vru(rows,raw,metrics)
            self.assertEqual(result, score_sealed_vru(rows,raw,metrics))
            self.assertEqual(result["scores"]["SPD"]["by_gt_fine"]["pedestrian"]["matched_other_fine"],1)
            self.assertEqual(result["timing"]["CARLA"]["same_run_frames"],300)
            self.assertEqual(result["predictions_sha256"],core.sha256(raw))
            official=dict(result,stage="pretrained",seed=None)
            self.assertFalse(gates(result,official)["qualified"])
            with self.assertRaises(ValueError):gates(result,dict(official,model="unrelated"))
            records[0]["vru_observation"]["detections"][0]["original_class"]="pedestrian"
            save()
            with self.assertRaises(ValueError):score_sealed_vru(rows,raw,metrics)
            records[0].pop("vru_observation")
            save()
            with self.assertRaises(ValueError):score_sealed_vru(rows,raw,metrics)


if __name__=="__main__":unittest.main()
