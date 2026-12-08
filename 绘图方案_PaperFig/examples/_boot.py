# -*- coding: utf-8 -*-
"""示例脚本公共引导：把仓库根目录加入 sys.path，并给出数据/输出路径。

所有示例均可独立运行：
    cd 绘图方案_PaperFig
    python -X utf8 examples/e1_heatmap_posterior.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]      # 仓库根目录
OUT = Path(__file__).resolve().parents[1] / "out"
DATA = ROOT / "outputs"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
