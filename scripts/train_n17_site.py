"""N17 既有路口独立片段专项，默认检查，显式 --action train 训练一个 seed。"""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from occluactisafe.experiments.detector_site_training import main

if __name__=='__main__':
    main()
