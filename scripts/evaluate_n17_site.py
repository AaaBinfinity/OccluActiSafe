"""N17 已知路口跨序列评测。IDE 直接运行只显示配置，正式阶段由 --phase 指定。"""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from occluactisafe.experiments.detector_site_evaluation import main

if __name__=='__main__':
    main()
