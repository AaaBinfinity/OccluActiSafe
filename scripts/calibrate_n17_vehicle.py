"""检查专项训练路口用于车辆操作点校准的输入；--run 执行真实 CUDA 校准。"""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from occluactisafe.experiments.detector_vehicle_calibration import main


if __name__ == '__main__':
    main()
