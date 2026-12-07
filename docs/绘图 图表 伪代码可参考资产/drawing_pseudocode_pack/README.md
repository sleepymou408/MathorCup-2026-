
## 目录

```
drawing_pseudocode_pack/
├─ 绘图与伪代码规范.md          规范正文（尺寸/字体/配色/线宽/结构/写法/检查清单）
├─ README.md                    本文件
├─ figures/
│  ├─ python/
│  │  ├─ figs_p1.py             图 2、附录图 A.2/A.3（可观测域、净空、三维视图）
│  │  ├─ figs_p2.py             图 3（V3 绕行、T2 站对、F 包络）
│  │  ├─ figs_p2_2.py           采用方案站位与时间轴
│  │  ├─ figs_p3.py             图 4（误差预算、达标概率、参数可行域）
│  │  └─ figs_p4.py             第四问的站位、扇区与逐车时间轴
│  └─ tikz/
│     ├─ fig1_framework.tex     图 1 技术路线（tikzpicture 源码）
│     ├─ fig5_p4flow.tex        图 5 重调度流程（tikzpicture 源码）
│     └─ tikz_styles.tex        两个流程图共用的节点/标题栏/箭头样式
└─ pseudocode/
   ├─ algorithm1_schedule.tex   算法 1（min–max 调度 + 定点时序）完整 LaTeX
   └─ algorithm_preamble.tex    编译所需宏包与 Input/Output 关键字设置
```

## 复现方法

### 结果图（Python）

需要 Python 3.13 + NumPy + SciPy + Matplotlib；脚本读取同目录的 `results_*.json`，输出 `figs/*.pdf` 与 300 dpi PNG：

```powershell
cd problem1; python figs_p1.py
cd problem2; python figs_p2.py; python figs_p2_2.py
cd problem3; python figs_p3.py
cd problem4; python figs_p4.py
```

（本次打包只含脚本；数据 JSON 在 `Solution_B/problem*/` 内，配套完整包见 `BSWBMCM2605195fj.zip`。）

### 流程图（TikZ）与伪代码（LaTeX）

在论文 `main.tex` 的导言区加入：

```latex
\usepackage{tikz}
\usetikzlibrary{arrows.meta,positioning,calc,fit,backgrounds,shapes.geometric}
\usepackage{algorithm,algpseudocode}
```

把 `tikz_styles.tex` 的内容粘贴进导言区（或 `\input`），再将 `fig1_framework.tex`、`fig5_p4flow.tex` 放进 `figure` 环境即可编译；伪代码用 `algorithm1_schedule.tex`。

## 一致性说明

- 图中所有数值均由 `results_*.json` 驱动，不手写；
- 图内文字全英文，Times New Roman + STIX 数学字体，白底黑字，深红为唯一强调色；
- 流程图黑框直角、虚线分区在背景层、标题栏与虚线框等宽且白字加粗；
- 伪代码使用 `\Require/\Ensure` → Input/Output 映射，行号连续，变量全部数学模式。

规范细节与提交前检查清单见 [绘图与伪代码规范.md](绘图与伪代码规范.md)。
