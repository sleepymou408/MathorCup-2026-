# 论文绘图方案 · PaperFig v1.0

一套**数据图 + 流程图共用同一排版基因**的论文级绘图方案：尺寸用 cm、字号用 pt、
配色只有一组合法值、导出固定 PDF + PNG 600 dpi + SVG，并且**样式可以机器自检**。

- 规范正文：**[`规范.md`](规范.md)**（版面 / 字体 / 配色 / 数据图 12 条 / 流程图语义 / 导出 / 自检）
- 代码：仓库根目录 [`paperfig/`](../../paperfig)（`style` / `charts` / `flow` 三个模块）
- 示例：`examples/`（7 张，全部基于本项目真实数据或真实口径）

---

## 一、为什么是"一套"而不是"一堆模板"

论文里所有图必须像同一个人画的：同一个 Times/宋体组合（层标题除外，用黑体白字）、同一套 7–9.5 pt 字号阶梯、
同一组鲜艳主色。但常见的做法是"柱状图用 A 脚本、流程图用 draw.io"，
最后图与图之间的字号差 1.5 pt、线宽差 0.3 pt，整篇看起来就"拼"起来了。

本方案把两类图放进**同一套 matplotlib 参数**，并且：

| 传统做法 | 本方案 |
|---|---|
| 图宽靠 `figsize=(8,6)` 猜 | `style.figure(16.0, 6.0)` = 物理 16 cm，与正文栏宽一致 |
| 字号靠 `fontsize=12` 猜 | 8.5 / 9.5 / 8.0 / 10 四档固定阶梯，下限 7 pt 机器断言 |
| 流程图手拖、毫米级不齐 | `Flow` 在 cm 坐标里按网格摆，箭头自动正交路由 |
| 灰度打印后发现 6 个颜色分不清 | 颜色 + 纹理 + 位置三重冗余，规范里写清"类别 > 4 必加冗余" |
| 交稿前人工盯字号 | `style.check()` 一次报出全部违规 |
| 流程图里彩色箭头、彩色标题字 | 线/字纯黑或纯白，颜色只上"面"（层标题带） |

---

## 二、快速开始

```powershell
# 1) 一次重绘全部 7 张示例（约 20 s）
cd 绘图方案_PaperFig
powershell -ExecutionPolicy Bypass -File .\build_all.ps1

# 2) 只重绘一张
powershell -ExecutionPolicy Bypass -File .\build_all.ps1 -Only e3

# 3) 提高位图精度（默认 600 dpi）
powershell -ExecutionPolicy Bypass -File .\build_all.ps1 -Dpi 900
```

> 若 `.\build_all.ps1` 报"未对文件进行数字签名"，用上面带 `-ExecutionPolicy Bypass` 的写法即可。
> 该脚本刻意写成**纯 ASCII**：Windows PowerShell 5.1 会把无 BOM 的 UTF-8 当 ANSI 读，中文注释会让解析失败。

单独跑一个示例：

```powershell
python -X utf8 examples\e1_heatmap_posterior.py
```

产物在 `out/`，每个脚本出 3 个文件（`*.pdf` / `*.png` / `*.svg`）。

---

## 三、最小用法

### 3.1 数据图

```python
import sys; sys.path.insert(0, r"<仓库根目录>")
from paperfig import style, charts

style.setup()
fig = style.figure(16.0, 6.0)                       # 16 cm × 6 cm
ax = style.panels(fig, left=1.55, right=0.35,
                  top=0.55, bottom=1.55)[0, 0]      # 页边距用 cm 指定

charts.grouped_bar(ax, groups=["0%", "30%"], series=["B0", "Full"],
                   values=[[0.53, 0.26], [0.57, 0.52]],
                   errors=[[0.06, 0.06], [0.06, 0.06]],
                   ylabel="风格 Top-1 准确率", ylim=(0, 0.68))

style.report(fig, "fig_demo")                        # 样式自检（必须 [OK]）
style.save(fig, "fig_demo", outdir="out")            # PDF + PNG + SVG
```

### 3.2 流程图

```python
from paperfig import flow

f = flow.Flow(16.0, 9.0)                                    # cm
a = f.box("a", "数据审计\n附件 1–8", x=4.0, y=2.2, w=3.6, h=1.1)
b = f.diamond("b", "通过？", x=4.0, y=4.4, w=3.2, h=1.6)
c = f.box("c", "建模", x=10.0, y=4.4, w=3.0, h=0.9)

f.arrow(a, b, label="n = 250")                              # 自动锚点 + 正交路由
f.arrow(b, c, label="是")
f.arrow(b, a, label="否", side=("left", "left"), bend=1.6)   # 回环走外侧

fig, issues, paths = f.finish("fig_flow", outdir="out")     # 自检 + 导出
```

---

## 四、十个示例

| # | 文件 | 图型 | 演示的规范条目 |
|---|---|---|---|
| e1 | `e1_heatmap_posterior.py` | 热力图 + 边缘棒棒糖 | 矩阵图标注、主图+边缘摘要、变体用分隔线不拆图 |
| e2 | `e2_grouped_bar_ablation.py` | 分组柱 + 误差棒 + 显著性 | 基线灰底斜线、误差棒口径、星号只标该比的那一对 |
| e3 | `e3_conformal_dashboard.py` | 折线 + 容差带 + 100% 堆叠 | 名义目标线、窄面板无图例、构成图直接标百分比 |
| e4 | `e4_four_panel_mix.py` | 2×2 四联（分布/排序/关系/矩阵） | 面板角标、共享图例、省掉冗余色标、口径注解单独成行 |
| e5 | `e5_roadmap.py` | 三层**技术路线**图 | 外框/层/组三级虚线套、圆角=输入、圆点=分支、虚线括号=共用前提 |
| e6 | `e6_loop_flow.py` | **判定 + 回环**流程 | 纯黑线字、关键量用 `**` 加粗、虚线"依据"箭头、回环有终止出口 |
| e7 | `e7_architecture.py` | **分层架构**（泳道 + 总线） | 虚线泳道、层内不画横向箭头、宽盒分发用总线 |
| e8 | `e8_data_pipeline.py` | **横向数据治理管线** | 横向主线、判定双出口、旁路汇入用圆点、点线收集留痕 |
| e9 | `e9_phase_lanes.py` | **三相位泳道**（训练/校准/评估） | 按相位切而非按层切、数据分区小格（实线=用到/虚线=不参与） |
| e10 | `e10_mediation.py` | **机制示意**（中介效应） | 变量框、a/b/c′ 系数、曲线虚线=未观测混杂 |

数据全部取自本仓库 `outputs/`（q1 后验表、q2 消融/共形/仪器缺失表），
所以这 7 张图同时也是**本项目 fig2–fig7 的可复用草稿**：把数据列换成正式结果即可。

---

## 五、迁移到 q1 / q2 的绘图脚本

现有脚本（如 `q2/plot_q2_figures.py`）只需三步接入：

```python
# 1) 顶部导入（仓库根目录已在 PYTHONPATH，或加 sys.path.insert）
from paperfig import style, charts

# 2) 建立画布（替换 plt.figure(figsize=(8, 5)) 之类的写法）
style.setup()
fig = style.figure(16.0, 6.0)
axes = style.panels(fig, 1, 2, left=1.55, right=0.35, top=0.55, bottom=1.55)

# 3) 存图（同时出 PDF / PNG 600dpi / SVG，并打印自检）
style.report(fig, "fig2")
style.save(fig, "fig2", outdir="outputs/q2")
```

与原 `contract_plot_style.py` 的关系：字体口径一致（Times New Roman + 宋体），
但**配色已改为鲜艳版**（`#14508C / #C1121F / #E87400 / #00857C / #5B3A8E / #EFB007`），
与旧的四色（`#243B53 / #17616B / #B45309 / #B91C1C`）不再逐字相同。
两者可以共存，但同一篇论文里请只用一套，否则字号阶梯与色板会打架。

---

## 六、目录

```text
绘图方案_PaperFig/
├── README.md                 # 本文件
├── 规范.md                    # 规范正文（10 章 + 返工清单）
├── build_all.ps1             # 一键重绘（纯 ASCII，兼容 PowerShell 5.1）
├── examples/                 # 7 个示例脚本 + _boot.py（路径引导）
└── out/                      # 21 个产物：pdf / png(600dpi) / svg

paperfig/                     # 仓库根目录：可 import 的实现
├── style.py                  # 尺寸、字体、配色、panels()、save()、check()
├── charts.py                 # grouped_bar / line_band / heatmap / stacked_bar
│                             # box_strip / roc / lollipop / fit_line / 标注工具
└── flow.py                   # Flow：box / diamond / pill / band / lane / badge
                              #       arrow（自动锚点 + 正交路由 + 线上标签）
```

---

## 七、边界（这套方案不做什么）

- **不做交互式画图**：不需要拖拽、不需要 GUI，一切靠代码与数字。
- **不做伪代码算法块**：`algorithm2e` / `algpseudocode` 属 LaTeX 范畴，
  见 `docs/绘图方案_两套整理与示例/`（TikZ 方案 A/B）。
- **不做三维图、雷达图、桑基图的默认样式**：这类图在论文里误用率最高，
  真要用请在 `charts.py` 里显式加，并先过一遍 §6.1 的图型表。
- **不保证非 Windows 字体**：宋体/黑体/Times 是 Windows 自带；换平台请改
  `style.FONT_CJK`（如 `Source Han Serif SC`）与 `style.FONT_CJK_BOLD` 并重跑自检。







