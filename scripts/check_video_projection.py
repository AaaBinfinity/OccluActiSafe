"""以 N17 冻结开发输出运行 N18 视频定位、配对和可视化评测。IDE 直接运行。"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from occluactisafe.evaluation.video_projection_study import main


if __name__ == "__main__":
    raise SystemExit(main())
