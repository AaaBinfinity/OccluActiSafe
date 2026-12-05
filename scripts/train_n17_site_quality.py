"""N17 YOLOv8x 按开发综合质量选择权重；IDE 无参数执行只检查。"""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from occluactisafe.experiments.detector_site_quality_training import main

if __name__=='__main__':
    main()
