"""N17双分辨率验证入口。IDE直接运行仅检查，指定--run执行同权重验证。"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from occluactisafe.experiments.resolution_trial import main

if __name__ == '__main__':
    main()
