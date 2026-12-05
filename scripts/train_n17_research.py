"""直接运行可检查 N17 专项训练输入；--action train 显式启动单个 seed。"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from occluactisafe.experiments.detector_research_training import main


if __name__ == '__main__':
    main()
