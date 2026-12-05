"""N17 路口留出研究评测入口，直接运行显示默认任务。"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from occluactisafe.experiments.detector_research_evaluation import main

if __name__ == '__main__':
    main()
