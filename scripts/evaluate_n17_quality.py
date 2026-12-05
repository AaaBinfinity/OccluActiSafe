"""N17 质量追加开发比较及一次确认；无参数只显示计划。"""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from occluactisafe.experiments.detector_quality_evaluation import main

if __name__=='__main__':
    main()
