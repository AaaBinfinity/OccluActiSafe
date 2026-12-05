"""N18 同截止车端及双侧 N09 离线回放。IDE 可直接运行。"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from occluactisafe.evaluation.spd_dual_study import main


if __name__ == "__main__":
    main()
