"""N20 正式 HiVT 的 IDE 入口。默认 check 只核验真实数据和模型。"""
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from occluactisafe.prediction.hivt_train import main

    main()
