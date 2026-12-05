"""N17 已校准类别操作点的开发与一次性确认入口，默认仅显示配置。"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from occluactisafe.experiments.detector_calibrated_evaluation import main

if __name__ == '__main__':
    main()
