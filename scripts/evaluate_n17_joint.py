"""N17 同帧细类与大类开发比较及一次确认。无参数只显示计划。"""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from occluactisafe.experiments.detector_joint_evaluation import main

if __name__=='__main__':
    main()
