"""查看 N18 双侧车辆框、地面可能遮挡和未知占用。IDE 可直接运行。"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from occluactisafe.evaluation.spd_vehicle_occlusion import main


if __name__ == "__main__":
    main()
