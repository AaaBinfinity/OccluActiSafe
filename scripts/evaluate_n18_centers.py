"""在独立 N18 路段估计物理中心；默认自动使用完整独立开发批，支持 IDE 直接运行。"""
import argparse
import json
import os
from pathlib import Path
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from occluactisafe.evaluation.carla_capture_scoring import draw_capture, infer_capture, read, score_capture, write
from occluactisafe.evaluation.carla_center_study import class_priors, draw_centers, estimate_run, score_centers


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root",type=Path,default=Path(os.environ.get("OAS_DATASET_ROOT","H:/OccluActiSafeDataset")))
    parser.add_argument("--capture",type=Path)
    parser.add_argument("--output",type=Path)
    args = parser.parse_args()
    dataset = args.data_root.resolve()
    node = dataset/"artifacts/节点资料/N18_相机标定与视频融合/02_运行产物"
    capture = args.capture
    if capture is None:
        complete = [p.parent for p in node.glob("n18_carla_capture_*/采集前布局登记.json")
                    if (p.parent/"开发地图补采清单.json").exists() and
                    read(p.parent/"开发地图补采清单.json").get("status") == "completed"]
        if len(complete) != 1:
            raise ValueError("需要唯一的已完成独立开发批或显式给出 --capture")
        capture = complete[0]
    capture = capture.resolve()
    if not (capture/"采集前布局登记.json").is_file():
        raise ValueError("不能用初次误差诊断的采集批替代独立复核")
    output = args.output.resolve() if args.output else node/("n18_center_eval_"+uuid.uuid4().hex)
    output.mkdir(parents=True,exist_ok=False)
    try:
        prior_path = output/"训练折车辆物理尺寸先验.json"
        write(prior_path,class_priors(dataset))
        results = output/"逐帧复核"
        infer_capture(capture,results,dataset)
        estimate_run(capture,results,prior_path)
        score_capture(capture,results)
        report = score_centers(results)
        draw_capture(results)
        draw_centers(results)
        print(json.dumps(dict(result=str(results),single=report["single_view"],joint=report["two_view"]),
                         ensure_ascii=False))
    except Exception as exc:
        write(output/"中心估计复核中断.json", dict(error=repr(exc), capture=str(capture)))
        raise


if __name__ == "__main__":
    main()
