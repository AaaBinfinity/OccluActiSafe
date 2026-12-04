"""N17 两种 x 型号的批量资源对照。IDE 默认只读检查，正式短测需显式 --run。"""
from pathlib import Path
import sys


if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
    from occluactisafe.experiments.detector_x_resource_trials import main
    main()
