# 论文图表与伪代码 · Q1 / Q2 交付包

本目录把 **Q1（低/无醇瓶颈诊断）** 与 **Q2（三模态融合与共形预警）** 的结果，
按仓库内的两份规范一次性重绘成可直接插稿的成品：

| 规范 | 位置 | 管什么 |
|---|---|---|
| **PaperFig v1.0** | [`../绘图方案_PaperFig/规范.md`](../绘图方案_PaperFig/规范.md) | 数据图 + 流程图：cm 版面、pt 字号、配色白名单、12 条数据图规则、流程图语义、机器自检 |
| **伪代码规范** | [`../docs/绘图 图表 伪代码可参考资产/绘图与伪代码_代码与规范/01_规范/03_伪代码规范.md`](../docs/绘图%20图表%20伪代码可参考资产/绘图与伪代码_代码与规范/01_规范/03_伪代码规范.md) | algorithm2e 版式、中文关键字、行文语体、编号烘进图片、`\tcp*` 位置陷阱 |

> **图里不写说明**：所有样本量、误差棒口径、检验方法、读图提示已全部移出图面，
> 统一写在 **[`图注与说明.md`](图注与说明.md)**（每图给出可直接粘贴的三句式图注 + 面板速查 + 口径 + 常见误读）。
> 本 README 只讲"有什么、怎么重跑、怎么验收"。

PaperFig 明确不产伪代码（`README` 第七节），所以伪代码走第二套规范：15.6 cm 内容宽的
algorithm2e 块，XeLaTeX 编译成独立图片后插入 Word。

---

## 一、一键构建

```powershell
# 全部重绘（7 张图 + 4 个算法块，约 90 s）
powershell -NoProfile -ExecutionPolicy Bypass -File .\build_all.ps1

# 只重绘一张 / 一个算法块（子串匹配）
powershell -NoProfile -ExecutionPolicy Bypass -File .\build_all.ps1 -Only fig3
powershell -NoProfile -ExecutionPolicy Bypass -File .\build_all.ps1 -Only algo2
```

产物统一落在 **`../outputs/figures/`**：每个条目三种格式
`*.pdf`（矢量，投稿/LaTeX）、`*.png`（600 dpi，Word/PPT）、`*.svg`（文字转路径，便于再编辑）。

单张图也可以直接跑：

```powershell
$env:PYTHONPATH="."; python -X utf8 .\q1\fig3_q1_shift_volcano.py
```

> 脚本用 Python 3.13 + matplotlib 3.10；伪代码用 TeX Live 2026 的 `xelatex`。
> `build_algo.ps1` 会自动在 `%TEMP%` 下开一个**纯 ASCII 沙箱**再编译——本机 xelatex 打不开中文路径。

---

## 二、七张图

| 图 | 文件 | 尺寸（cm） | 一句话结论 | 图注 |
|---|---|---|---|---|
| 图 2 | [fig2_q1_style_matching](q1/fig2_q1_style_matching.py) | 16.00 × 8.90 | 8 款低/无醇硬归位全部落在 C1；去乙醇后三法一致率 62.5% → 75% | [§图2](图注与说明.md#图-2低无醇样酒的双路风格原型匹配) |
| 图 3 | [fig3_q1_shift_volcano](q1/fig3_q1_shift_volcano.py) | 16.00 × 8.80 | 235 项中 81 项显著偏移（降 74 / 升 7），C3 酯/硫社区主导（中位 −2.57） | [§图3](图注与说明.md#图-3化合物系统性偏移与社区富集) |
| 图 4 | [fig4_q1_shap_mediation](q1/fig4_q1_shap_mediation.py) | 16.00 × 10.10 | C3 占核心维度失分 44.9%–55.8%；仅「醇-甘油 → body」中介 CI 不含 0 | [§图4](图注与说明.md#图-4社区层-shapley-账本与中介分解) |
| 图 5 | [fig5_q1_counterfactual_recipe](q1/fig5_q1_counterfactual_recipe.py) | 16.00 × 11.70 | 每款 ≤ 8 个杠杆把 overall 落差缩小 26.0 / 9.1 / 18.5%，不朝标杆复刻 | [§图5](图注与说明.md#图-5约束反事实配方) |
| 图 6（竖） | [fig6_q2_architecture](q2/fig6_q2_architecture.py) | 16.00 × 11.65 | 三通道 → 融合 → 覆盖判定 → 三色分诊；不达标带"扩大 α"重校准（≤ 3 轮） | [§图6](图注与说明.md#图-6三模态融合与共形预警架构) |
| 图 6（横） | [fig6b_q2_architecture_h](q2/fig6b_q2_architecture_h.py) | 16.00 × 7.35 | 同上，五阶段自左向右；宽版式/幻灯片用 | 同上 |
| 图 7 | [fig7_q2_pdr_ablation](q2/fig7_q2_pdr_ablation.py) | 16.00 × 11.00 | 70% 缺失下 Full 相对退化 8.4 / 1.5 / 6.6 / 1.3%，B0 为 50.4 / 12.9 / 63.3 / 5.8% | [§图7](图注与说明.md#图-7缺失压力下的多任务表现与消融) |
| 图 8 | [fig8_q2_conformal_triage](q2/fig8_q2_conformal_triage.py) | 16.00 × 10.80 | 覆盖率稳在 90.5%–91.1%，绿区 FNR ≤ 3.1%，黄区承担 70%–73% 复检 | [§图8](图注与说明.md#图-8共形校准三色分诊与批次补测) |

八张图（图 6 有竖/横两版）全部通过 `style.check()` 的 6 项机器自检：字号 ≥ 7 pt、线宽 ≥ 0.4 pt、
宽度 7–17 cm、**无图内标题**、仅调色板内颜色、无未裁剪数据点。

**图 6 的流程画法**（本轮重画）：五条泳道 + 1 个判定菱形 + 1 条有界回环（≤ 3 轮）
+ 1 个失败终止符（✗ 报未校准）+ 1 条跨批回填回路 + 1 条总线分发 + 分叉圆点。
形状语义严格按 PaperFig §7.1：实线矩形 = 会执行的一步，菱形 = 唯一判定，
虚线框 = 容器，实线箭头 = 必经的数据流或控制流（回环与跨批回填都属于必经，故用实线）。

**横版**（`fig6b_q2_architecture_h.py`，16.00 × 7.35 cm）把"层"横过来：五个阶段列自左向右，
三条通道变成三行，融合层是跨三行的宽盒，判定菱形在其右侧，竖总线分发到三个交付件；
回环走下方外侧、跨批回填走最下方外侧。语义与竖版一致，只换阅读方向——竖版按"层"读、
横版按"阶段"读，适合宽版式与答辩幻灯片。横版每列只有 2.1–2.6 cm，节点文字压到 2–3 行短句。

---

## 三、四个伪代码块

| 文件 | 标题 | 对应图 | 成品尺寸 | 行数 |
|---|---|---|---|---|
| `algo1_q1_style_matching` | 低/无醇样酒的双路风格原型匹配与三法表决 | 图 2 | 15.74 × 6.43 cm | 8 |
| `algo2_q1_shap_mediation` | 社区层闭式 Shapley 失分账本与四路径乘积系数中介 | 图 4 | 15.74 × 9.87 cm | 13 |
| `algo3_q1_recipe_optimize` | 四重护栏下的稀疏杠杆反事实配方优选 | 图 5 | 15.74 × 9.19 cm | 11 |
| `algo4_q2_conformal_triage` | 缺失自适应共形区间与三色分诊 | 图 8 | 15.74 × 7.56 cm | 10 |

版式要点（全部按 `03_伪代码规范.md`）：

- `standalone` + `border=2pt`，`minipage` 内容宽 **15.6 cm**（成品 15.74 cm）；
- `algorithm2e[ruled,linesnumbered,vlined]`，行号 `1:` `2:`，缩进用竖线 + 折角；
- 关键字中文化由 `mmalgo.tex` 的 `SetKwFor` / `SetKwIF` 定义，不出现英文 `for ... do`；
- 编号用 `\setcounter{algocf}{N-1}` **烘进图片**，Word 端按 15.74 cm 原宽插入、不再缩放；
- 一行只做一件事，公式整式写出，嵌套 ≤ 2 层；
- `\tcp*{}` 最多 2 条，且**必须写在语句分号之前**——否则分号会被甩到下一行行首（见 §六.4）。

`mmstyle.tex` / `mmalgo.tex` 原样复制自参考包（与既有素材同一套字体与关键字），
算法 `.tex` 用 `\input{../mmstyle.tex}` 引用，因此**必须保持现有层级**，不能把单个 `.tex` 拷出去单独编译。

---

## 四、与既有交付命名的对照

| 协议/旧名 | 本包文件 | 说明 |
|---|---|---|
| `fig2_q1_matching_volcano` | `fig2_q1_style_matching` + `fig3_q1_shift_volcano` | 一图一结论：匹配与火山拆成两张 |
| `fig3_q1_shap_mediation_kaggle` | `fig4_q1_shap_mediation` | Kaggle 外部验证按团队决定跳过，故不并入 |
| `fig4_q1_counterfactual_radar` | `fig5_q1_counterfactual_recipe` | **不画雷达图**（PaperFig 明确不做雷达/三维图），改为热力图 + dumbbell + 构成条 |
| `fig5_q2_architecture` | `fig6_q2_architecture` | 内容同一，改为五层泳道 + 判定回环版式 |
| `fig6_q2_pdr_ablation` | `fig7_q2_pdr_ablation` | 去掉图内大标题、统一字号阶梯 |
| `fig7_q2_conformal_dashboard` | `fig8_q2_conformal_triage` | 原图 (d) 的补测表改为区间图 |

旧图仍在 `outputs/q2/`（300 dpi，带图内标题），本包不改动它们，可对照取用。

---

## 五、目录

```text
paper_figs/
├── README.md                 # 本文件（清单 + 复现 + 验收）
├── 图注与说明.md              # ★ 每张图的图注、面板速查、口径、常见误读
├── build_all.ps1             # 一键重绘（7 图 + 4 算法块）
├── build_algo.ps1            # 单个算法块编译（ASCII 沙箱 + xelatex + pdftocairo/pdftoppm）
├── fig_common.py             # 路径、读表、cm 版式（gspec）、误差线、导出
├── mmstyle.tex / mmalgo.tex  # 伪代码共享版式（复制自参考包，勿改）
├── q1/
│   ├── fig2_q1_style_matching.py
│   ├── fig3_q1_shift_volcano.py
│   ├── fig4_q1_shap_mediation.py
│   └── fig5_q1_counterfactual_recipe.py
├── q2/
│   ├── fig6_q2_architecture.py      # 竖版
│   ├── fig6b_q2_architecture_h.py   # 横版
│   ├── fig7_q2_pdr_ablation.py
│   └── fig8_q2_conformal_triage.py
└── pseudocode/
    ├── algo1_q1_style_matching.tex
    ├── algo2_q1_shap_mediation.tex
    ├── algo3_q1_recipe_optimize.tex
    └── algo4_q2_conformal_triage.tex
```

数据全部来自 `outputs/q1/*.csv` 与 `outputs/q2/*.csv|json`，脚本只读取、不写回；
图上每个数字都可回溯到对应交付表（口径与列名见 `图注与说明.md` 每节末尾的"数据来源"）。

---

## 六、几条踩过的坑（改图时先看这里）

1. **图内不写统计口径**：n、误差棒含义、检验方法一律进 `图注与说明.md`；
   `fig.text()` 那种底部注记在本轮已全部移除，版面按"只有坐标轴标题"重新排版。
2. **中文里不要塞 `$...$`**：`"后验最大值 max$_k$ P（…）"` 会让 mathtext 把整串当数学式，
   中文字形退化成方框。要公式就整段用数学模式，或改用 Unicode（α、ρ、≤）。
3. **PowerShell 不要用来改 UTF-8 源码**：`Get-Content -Raw` 把无 BOM 的 UTF-8 当 ANSI 读，
   回写后整份脚本变乱码。改文件用编辑器/补丁，别用 `Set-Content` 回环。
4. **`\tcp*` 注释必须放在分号之前**：写成 `…；\tcp*{…}`；写成 `\tcp*{…}\;` 会让 `;` 单独占一行，
   写成 `\tcp*{…}；` 会让全角分号被甩到下一行行首。
5. **泳道标题竖排会顶到边**：层高必须 ≥ 0.6 cm × 字数（7 pt 中文约 0.25 cm/字），
   6 个字的层名至少要 1.7 cm 高，否则首尾字被裁。
6. **色标只在 `style.PALETTE` 里取**：`check()` 会拦住任何越界色值；需要浅色用 `flow.tint()` 的透明度方案。
7. **宽度别超过 16.00 cm**：这是正文栏宽；插入 Word 时按原宽放置，缩放会把 7 pt 字放大成 8.4 pt。
