"""N22 统一矩阵。IDE 直接运行只做真实预检，正式任务见 --help。"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from occluactisafe.experiments.prediction_matrix import main


if __name__ == "__main__":
    main()
