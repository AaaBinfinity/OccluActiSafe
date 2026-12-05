"""分析最近一次完整 N18 开发补采，可在 IDE 中直接运行。"""
import argparse
import json
import os
from pathlib import Path
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from occluactisafe.evaluation.carla_capture_scoring import draw_capture, infer_capture, read, score_capture, write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root",type=Path,default=Path(os.environ.get("OAS_DATASET_ROOT","H:/OccluActiSafeDataset")))
    parser.add_argument("--capture",type=Path)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--score-only",action="store_true",help="使用已封存的推理，只运行离线重评分")
    args = parser.parse_args()
    dataset = args.data_root.resolve()
    node = dataset/"artifacts/节点资料/N18_相机标定与视频融合/02_运行产物"
    capture = args.capture
    if capture is None:
        complete = [p for p in node.glob("n18_carla_capture_*/开发地图补采清单.json")
                    if read(p).get("status") == "completed"]
        if not complete:
            raise FileNotFoundError("没有完整的 N18 开发补采")
        capture = max(complete,key=lambda p:p.stat().st_mtime_ns).parent
    capture = capture.resolve()
    if args.score_only and args.output is None:
        raise ValueError("离线重评分需要原封存输出目录")
    output = args.output.resolve() if args.output else node/("n18_carla_localization_"+uuid.uuid4().hex)
    created = not output.exists()
    try:
        if not args.score_only:
            infer_capture(capture,output,dataset)
        summary = score_capture(capture,output)
        n = draw_capture(output)
        print(json.dumps(dict(output=str(output),capture=str(capture),figures=n,frames=summary["frames"],
                              bins=summary["bins"],gate_passed=summary["gate_passed"]),ensure_ascii=False))
    except Exception as exc:
        if created and output.is_dir():
            write(output/"补采评分中断.json",dict(error=repr(exc),capture=str(capture)))
        raise


if __name__ == "__main__":
    main()
