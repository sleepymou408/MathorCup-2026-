# 绘图与伪代码 · 两套方案整理包

把 `绘图 图表 伪代码可参考资产/` 里的两套体系各自整理成**可独立复用**的方案，
每套配 4 个可直接编译的示例，并修掉了原资产里 7 处会实际出错的地方（见第五节）。

---

## 一、这包能给你什么

1. **两套完整规范**（不是原 asset 的摘抄，是重新合并、核对、修正过的）：画布 / 字号 / 线宽 / 配色 / 布局语法 / 伪代码 / 验收清单。
2. **两套可直接 `\input` 的样式文件**：改一行颜色或字号，整套风格跟着变。
3. **8 个可编译的例子**（2 张流程图 + 1 张机制图 + 1 个算法块，×2 套），PDF/PNG/SVG 三种产物。
4. **一个零参数构建脚本**：`.\build_all.ps1` 一次编完，并打印每张成品的物理尺寸。

两套用的是**同一个示例题目和同一套数字**，所以可以直接对比观感。

---

## 二、目录

```
绘图方案_两套整理与示例/
├── README.md                          ← 本文件
├── 00_两套方案对照与选用指南.md         ← 先看这个：选型 + 逐项参数对照 + 混用规则
├── build_all.ps1                      ← 零参数构建（xelatex + poppler + python）
│
├── 方案A_中文语义色详细版/               ← 整块上色：圆角 + 7 语义色 + 徽章 + 分区带
│   ├── 规范.md
│   ├── style/  mmstyle.tex  mmpalette.tex  mmv3.tex  mmalgo.tex
│   ├── examples/  A1_roadmap  A2_pipeline  A3_mechanism  A4_algorithm
│   └── out/       pdf / png(600dpi) / svg
│
└── 方案B_中文单色学术版/                 ← 标题栏着色：直角 + 白底 + 虚线分区 + 深红
    ├── 规范.md
    ├── style/  bpstyle.tex  bpalgo.tex
    ├── examples/  B1_roadmap  B2_flow  B3_result.py  B4_algorithm
    └── out/       pdf / png / svg
```

---

## 三、环境与复现

本机已装：TeX Live 2026（`xelatex` / `pdftocairo` / `pdftoppm`）、Python 3.13 + matplotlib 3.10、系统字体 SimSun/SimHei/KaiTi。

```powershell
cd '绘图方案_两套整理与示例'
.\build_all.ps1              # 全部编译
.\build_all.ps1 -Only B2     # 只编名字含 B2 的
.\build_all.ps1 -Dpi 900     # 提高位图精度（默认 600）
```

### 本机实际踩到的 4 个坑（脚本已自动绕过，手工编译时要自己注意）

| # | 坑 | 现象 | 绕过方式 |
|---|---|---|---|
| 1 | **中文文件名**编译不了 | `! Undefined control sequence`，报在 `<*>` 那一行 | 源文件名一律用 ASCII（`A1_roadmap.tex`），**中文目录名没问题** |
| 2 | **poppler 打不开中文路径** | `pdftocairo: Error opening output file …` | 先渲染到盘根的 ASCII 临时目录（`build_all.ps1` 用 `_dsh_fig_scratch`），再 `Copy-Item` 回来 |
| 3 | **PS 5.1 参数含中文 → `AmbiguousParameterSet`** | 脚本连 `param` 都进不去 | 脚本零参数启动、自己 `Get-ChildItem` 找目标；另外 PS 5.1 的 `Split-Path -LiteralPath … -Parent` 本身就有这个 bug，脚本改用 `[IO.Path]::GetDirectoryName` |
| 4 | **standalone + float 包冲突** | `! Extra }, or forgotten \endgroup`（`article` 类下却完全正常） | 方案B 的伪代码不用 `algorithm` 浮动体，改用无浮动的 `bpalgo` 环境 |

> 关于第 1 条要澄清一下：原资产包 `04_编译与工具链.md` 说"不能在含中文的路径下编译"，需要 ASCII 沙箱。
> 在 TeX Live 2026 上实测，**中文目录名是可以的**，只有中文**文件名**和 poppler 的**输出路径**仍不行。
> 所以本包没有沿用"整包拷进沙箱"的重量级做法。

---

## 四、8 个例子一览

| # | 文件 | 成品尺寸 | 演示什么 |
|---|---|---|---|
| A1 | `A1_roadmap.tex` | 16.00 × 7.86 cm | 三层结构 + 三问并列 + 跨问高亮路径 + 表头"一次描边" |
| A2 | `A2_pipeline.tex` | 16.00 × 9.14 cm | 双面板（架构 / 流程）+ 编号徽章 + 三分量扇出汇聚 |
| A3 | `A3_mechanism.tex` | 16.00 × 4.45 cm | 图形版：分区带 + 矩阵与交叉连线 + 条形编码 + 式号挂箭头 |
| A4 | `A4_algorithm.tex` | 15.75 × 8.50 cm | algorithm2e 中文伪代码（`\tcp*` 注释） |
| B1 | `B1_roadmap.tex` | 16.00 × 9.65 cm | 标题栏着色 + 虚线分区框 + 深红结论框 |
| B2 | `B2_flow.tex` | 16.00 × 9.26 cm | 判定菱形 + 双回环 + 深红"否"分支 |
| B3 | `B3_result.py` | 16.00 × 6.15 cm | matplotlib：白底黑字 + 单一深红 + 斜线填充对照 |
| B4 | `B4_algorithm.tex` | 15.75 × 8.42 cm | algpseudocode 中文伪代码（「结束 对于」缩进） |

图内数值全部是**示意值**，只用于演示版式。

---

## 五、相对原资产改了什么（7 处修正）

| # | 修正 | 所在方案 | 原因 |
|---|---|---|---|
| 1 | `\xeCJKDeclareCharClass{CJK}{"2460 -> "24FF}` 写进共享样式 | A（B 也带了） | 原包只在图1 单独写；其余图用 ①②③ 会**静默丢字**，只报 `Missing character`，不中断编译 |
| 2 | 更正 `\tcp*` 的分号规则 | A | 原文档说"分号必须在 `\tcp*` 之前"，但它自己的 `算法4` 写成 `…\tcp*{…}；` → 双分号。真因是 `\SetKwComment` 结束符为空时 **`\tcp*` 自己补 `;`** |
| 3 | 明确"每个方框必须显式写 `text width`" | A | 只给 `minimum height` 时 TikZ 按文字撑宽，会把整张图顶出画布 |
| 4 | 补"派生样式必须把宽度参数传下去" | B | `bpTint/.style={bpBox, …}` 漏了 `=#1`，宽度悄悄退回默认 4.6 cm，框被撑成窄条（示例里踩过一次） |
| 5 | 判定菱形 `yellow!45` → 白底 + 0.9 pt 黑边 | B | 原包正文说"深红是唯一强调色"，色板表又给黄色菱形，自相矛盾；按单色纪律统一 |
| 6 | 伪代码不用 `algorithm` 浮动体 | B | standalone 与 `float` 包的 `\@endfloatbox` 冲突（`article` 下正常），改用无浮动环境 |
| 7 | **全英文 → 全中文** | B | 用途是中文竞赛论文；原包"图内不得出现中文"一条整条作废 |
| 8 | 标题栏白字改用**微软雅黑加粗** | B | 白字压深底会显细，宋体压不住；雅黑字面满、笔画等粗 |

另外两处"补全"：`font.family` 字体列表在 matplotlib 3.10 **不会**逐字形回退（中文变方框），
只能用一个同时含中英文的字体（宋体）；`tight_layout()` 遇 annotation 会告警，改显式 `subplots_adjust`。

---

## 六、下一步怎么改造成自己的图

1. 复制对应 `examples/*.tex` 到新文件（**ASCII 文件名**）；
2. 只改三处：`\useasboundingbox` 的高度 → 各节点的文字与公式 → 三列 `cx/sc/fc` 的配色归属；
3. 跑 `.\build_all.ps1 -Only 你的文件名`，看打印的尺寸是否仍是 `16.00 × H`；
4. 按 `规范.md` 第 8 节（A）/ 第 8 节（B）的清单逐条打勾。

需要换整套配色：方案A 只改 `mmpalette.tex` 里 14 行 `\definecolor`；
方案B 只改 `bpstyle.tex` 顶部 8 行色板。
