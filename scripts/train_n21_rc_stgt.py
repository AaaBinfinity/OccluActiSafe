"""N21 轨迹训练。IDE 默认直接运行真实预检，训练与恢复可用 --action 选择。"""
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from occluactisafe.prediction.rc_train import main

    main()
