# 2026年 MathorCup 大数据挑战赛·赛道A复赛完备研究方案（初赛传承 × 复赛跃升版）

> **赛题**：啤酒酿造化合物分析与啤酒风味预测（复赛）  
> **数据溯源**：Schreurs, M., Verstrepen, K. J., et al. (*Nature Communications*, 2024, 15:2368, DOI: `10.1038/s41467-024-46346-0`; 团队已核验 Zenodo 数据集 `10.5281/zenodo.10653704`)  
> **方法延续**：本方案深度整合团队初赛工作区（`Mathorcup/TA`）中已核验沉淀的数据台账、多输出预测底座、共表达网络、化学证据规则库与严格口径审阅纪律，并针对复赛两大新命题完成从**“预测+筛选+单点迁移”**到**“机制诊断+反事实调控+三模态极端缺失共形预警”**的全面跃升。

---

## 一、初赛核心资产盘点与复赛传承升级路线

团队在初赛阶段已经打下了极其扎实的研究基础。复赛不应推倒重来，而应**直接复用高可信底层资产、吸取初赛审稿反馈、定向攻克复赛新增难点**：

| 维度 | 初赛已沉淀核心资产（来源 `Mathorcup/TA`） | 初赛审稿暴露的边界与防线 | 复赛定向升级策略 |
| :--- | :--- | :--- | :--- |
| **1. 数据与尺度台账** | `field_transform_ledger.csv`、`target_metadata.csv`、`source_status_audit.csv`：精确核定 250 样×231 特征、73 显式 NA、37 列 `log10`、33 列 `identity`（原值）、161 列无定标参照、`barnyard` 卡面 `AG76→AG90` 勘误、`1.csv↔2.csv` 按位一致（误差 `6.66e-16`）、19 处希腊字母乱码 | 严禁把 70 列的尺度结论过度推广到未定标的 161 列；严禁将 `beer_id` 科学计数法作为合并键；严禁把 `3.xlsx` 全 0 模板当监督真值 | **全盘继承并新增左删失（LOD）审计**：显式识别并编码 `1.csv` 中 **6,807 处 `-1.81781854` 等仪器检出限地板值**，构建“显式缺失 $M$ + 左删失 $C$”双掩码；33 列线性重尾特征做保序对数压缩用于建模 |
| **2. 高精度感官预测底座** | 初赛 Q1 定版 **`diverse_crossoutput_groups_100`**（$\hat{\mathbf{y}} = 0.50B + 0.25L + 0.25C$）：融合核回归 $K_{\text{proj}}$、分组 ExtraTrees、**TabPFN**、**TabICLv2**、5 维潜在感官 PCA 分量 $L$ 及分组折外残差岭校正 $C$，全 50 维 $R^2=0.2953$（显著优于原论文 `0.21–0.22`），30% 遮挡下表现稳健 | 需补齐干净目录的端到端训练/复现入口，明确公开预训练模型版本与缓存获取方式，避免结果仅依赖历史冻结文件；区分同源参考对比与独立泛化 | **升级为问题二“引擎 A”核心底座**：在 `B+L+C` 前接入基于 `2.csv` 的 **Gaussian Copula 条件图重构器**，在 `C` 中显式嵌入 `3.xlsx` **父子门控与感官语义块正则**，并加入 **0%/30%/50%/70% 缺失率增强训练** |
| **3. 化学共表达网络** | 初赛 Q2 构建的 `2.csv` 231 节点正相关网络（$\rho \ge 0.40$，1,569 边，加权 Louvain 得到 **9 个非孤立社区 + 15 个孤立节点**，模块度 $Q=0.5246$，32 种子 ARI 中位数 `0.8947`）及分组置换重要性（Group PFI）框架 | 孤立节点必须单独成组参与竞争，不能因无强相关邻居被剔除；外折与 Bootstrap 必须折内重算网络防泄露；不把统计负相关妄称为“化学拮抗” | **双题同步赋能**：① **问题一**复用 9 大共表达社区，执行**社区级 + 单体级双层系统性偏移诊断**，破解 $n_{\text{LN}}=8 \ll p=231$ 共线困境；② **问题二**升级为**带符号（正+负）无孤立点 Top-$k$ 图**用于 70% 极端缺失下高保真信息扩散 |
| **4. 化学证据与缺陷约束** | 初赛 Q2 的 **`chemical_rules.json`**（含 S1–S9, H1–H22, V2S1–V2S2 三级证据：`single_intervention` / `olfactometry_or_combination` / `observational_or_description`，其中 **S9、H1、V2S2 直接含无醇啤酒加标/重组实验证据**！）与 Q3 的五项缺陷分层协议（3 项化学中位/均值阈值 + 壬烯醛替代 + 陈旧酒花弱代理 + 缺测酒 `Beer #28/#119` 单列） | 严禁把文献其他基酒加标或统计关联夸大为本题因果结论；严禁虚构 `trans-2-nonenal` 或 `Stale hops` 的化学阈值；弱代理须诚实披露 MAE 边界 | ① **问题一**直接用三级化学证据库为每条酿造调控建议标注**证据等级与工艺边界**；② **问题二**承接 Q3 分层思想，清晰区隔“感官五维高风险并集主标签”与“化学 OAV 物理溯源辅模块”，并单列原表缺测样本 |
| **5. 竞赛规范与排版纪律** | `00_队长提交说明.md` 与 `审核报告.md` 沉淀的交付标准：逐文件哈希清单、干净目录一键复现脚本、公式/单位/口径全局统一、AI 使用透明记录 | 初赛正文曾超 30 页（至第 33 页），复赛需前置规划篇幅；不同情景/版本结果绝不混写 | 严格控制正文 **24–28 页**（严守 $\le 30$ 页红线）；采用单一版本号（如 `Semifinal-v1`）贯穿全部表格、图表与代码输出 |

---

## 二、复赛全量数据审计与“十大关键口径/陷阱”定案

在初赛审计基础上，针对复赛新题干（尤其是问题一的 `Low/No alcohol` 粗类匹配、问题二的 40 维感官与五项缺陷阈值）补充核查，形成十项必须写入论文第一章的明确口径：

| 编号 | 核查维度 | 题目/说明文本 | 实测底层数据真相（已验证） | 本研究正式采用口径 |
| :--- | :--- | :--- | :--- | :--- |
| **D1** | **样本规模与主键** | 背景称“226 种啤酒” | 实测 `1.csv`/`4.csv`/`7.csv`/`8.xlsx` 均为 **250 款啤酒 × 231 化学列（226 基础+5 派生）**；`4.csv`/`7.csv` 的 `beer_id` 被 Excel 截断为科学计数法 | 全流程以整数 `beer`（1–250）为唯一主键，保留全部 250 样本 |
| **D2** | **变换底数与尺度证据分级** | 要求核实 `log10`/`ln` 并称 `ethanol/color/bitterness/pH/CO2` 保留原量纲 | 逐列比对 `8.xlsx[Calibrated]` 证实：**37 列（含 `pH`, `color.EBC.`, `bitterness`, `ethanol..v.v.`, `CO2.PSI.`, `glycerol`, `GFS` 等全部理化项）为精确 $\log_{10}$ 变换**（误差 `<5e-10`，负值对应原始值 `<1`）；**33 列 GC-MS 定标项（如双乙酰 `X2.3.butanedione`、反式-2-壬烯醛 `X.E..2.nonenal`、`linalool`）为原始线性浓度（`identity`）**；其余 **161 列无定标参照**（含 157 半定量峰面积 + 4 汇总） | 沿袭初赛“**已确认 `log10` (37) / 已确认 `identity` (33) / 未定标保留表 1 尺度 (161)**”三态台账，绝不笼统宣称全 231 列均已还原物理浓度；建模空间对 33 列重尾原值做保序 $\log_{10}(x+\epsilon_j)$ 压缩 |
| **D3** | **显式缺失与海量左删失（LOD）** | 仅提“存在真实缺失值与异常值” | `1.csv` 显式 `NA` 共 **73 个**（占 `0.1264%`，分布于 9 列，其中 `amyl.acetate` 27、`aroma_hops_sum` 13、`methylpyrazine` 12、`X2.3.butanedione` 9 等）；同时存在 **6,807 处精确平台值 `-1.81781854`**（覆盖 142 列）及 `CS2=-2.146292`(209)、`X4VG=-2.013157`(168) 等**仪器检出限左删失值** | 严格区分三类状态：① 观测值；② **左删失（$< \text{LOD}$）**（生成指示矩阵 $C$）；③ **真缺失（原始 NA 或模拟遮挡）**（生成缺失掩码 $M$）。严禁把左删失平台值当作缺失插补或异常值剔除 |
| **D4** | **`2.csv` 口径与编码错位** | PDF 称 Pearson；`数据说明.txt` 称 Spearman | `1.csv` 231 列按原顺序计算 Spearman 与 `2.csv` 最大差 **`6.66e-16`**（与 Pearson 最大差 `1.1234`）；`8.xlsx` 化学名存在 **19 处希腊字母 UTF-8 乱码**（`Î±`/`Î²`） | 确证 `2.csv` 为 Spearman 矩阵；**代码按位置索引 1:1 严格对齐**，仅在图表展示层做可逆字符修复 |
| **D5** | **`3.xlsx` 真实本体价值** | 称“10 个 sheet，对应 Beer#1~10” | 实为 `beer_1`–`beer_12` + `summary` 共 **13 个全 0 空白模板**，内嵌精确门控公式（6 父维度 0–6 等级，24 子维度 `=IF(ISBLANK(C_child),0,Q_parent)`）、6 大语义块、2 项乙醛缺标签位置（R44）及 `barnyard` 单元格误引 `AG76`（应为 `AG90`） | 解析为结构化**感官本体规范 $\mathcal{T}_{\text{rubric}}$**（父子拓扑、语义块图、离散/连续类型标识）直接融入问题二架构与正则项；2 项乙醛缺标签联动 `1.csv`+`7.csv` 解释 |
| **D6** | **问题 1 粗标签“空集陷阱”与样本构成** | 称 `Low/No alcohol` 是“最大类之一”，要求按 `tasting_category` 粗标签内匹配比较 | ① `Low/No alcohol` 仅 **8 个样本**：6 款严格无/低醇（`Beer #10, #86, #2, #83, #40, #223`, ABV `0.00%–1.10%`）+ 2 款低度佐餐啤（`Beer #155, #141`, ABV `3.30%–3.80%`）；② `8.xlsx[Beer Prices]` 中 `tasting_category` 与 `tasting_category_fine` 是 **22 对 22 完全一一映射**，8 款样本独占 `low_no alcohol`，直接等键匹配非 Low/No 对照为 **0 样本** | 显式揭示 1:1 映射结构限制，建立**去乙醇风格原型映射（归入 6 大酿造粗类）+ 严格低/无醇子集（$\le 1.1\%, n=6$）+ 1:3 基底近邻配对**三层对照体系 |
| **D7** | **问题 1“乙醛青苹果味”实证反转** | 题干举例“Acetaldehyde 青苹果味突出” | 实测低/无醇组**绝对乙醛浓度显著低于全醇**（$\log_{10}$ 均值 `-0.368` vs Pils/Blond `+0.499`），消费者评论 `aroma_acetaldehyde` 亦未整体升高；真正剧烈偏移的是**总酯塌陷**（`ethyl_acetate` 低 >13 倍，在 `8.xlsx` 原文 SHAP 中负贡献 `-0.577` 居首，超乙醇 `-0.214` 的 2.7 倍）、**`GFS` 残糖暴增 18.4 倍**及论坛**纸板(`+3.66σ`)、玉米(`+1.55σ`)、生谷物(`+1.44σ`)**异味 | 用数据严谨证伪“绝对乙醛普遍偏高”的表面直觉，提出并验证**“风味掩蔽崩塌与相对比值失衡假说”**（个体样如 `Beer #2` 乙醛 `3.24 mg/L` 在酯/乙醇缺失下致乙醛/总酯比值飙升），并以 0% ABV 高分标杆 `Beer #223` (`overall=-0.141`) 正向印证 |
| **D8** | **问题 2“40 维 vs 50 维”口径对齐** | 要求输出“40 维感官评分” | `4.csv` 有 **50 维**（初赛已划分：`AF30` [6 父+24 子] + `Other_20` [3 基础味+4 口感+3 香料+3 兰比克+6 缺陷+1 Overall]）；`7.csv` 750 个 NA 恰好是 `palate_acetaldehyde/acetate/dentist` **3 列全空** | 主模型沿袭初赛统一预测全部 **50 维**，评测报告清晰并列三大口径：**Core-40**（`AF30` + 3 基础味 + 4 口感 + 3 香料 = 40 维，剔除 6 缺陷 + 3 极稀疏兰比克 + 1 全局分）、**Full-50** 与 **AF30**（直接对接初赛基准） |
| **D9** | **问题 2“五项缺陷超阈”双层定义与风格混淆** | 要求预测 `DMS/Diacetyl/4VG/trans-2-nonenal/Stale hops` 任一超阈值概率 | ① 若套用 `8.xlsx` 化学阈值，`DMS`(168/250) 与 `Diacetyl`(112/250) 并集阳性近 80%，且 `trans-2-nonenal` 阈值为空、`Stale hops` 无化学列、另有 `Beer #28/#119` 等 9 款双乙酰原表缺失；② 在 `4.csv` 感官空间，统一阈 $\tau=1.0$ 与分列 95% 分位并集阳性率均恰为 **56/250 (22.4%)**；③ `4VG` 在小麦/修道院风格属特征香气而非必然缺陷 | 采用**双层预警体系**：**主口径（感官实测缺陷风险）**——`4.csv` 五维缺陷任一超过高风险阈（主设 $\tau=1.0$，并做 $\tau\in\{0.8, 1.0, 1.2, 1.5\}$、分列 95% 分位及 **`4VG` 风格残差校正**敏感性对照）；**辅助模块（化学分层核查）**——承接初赛 Q3 口径，输出前 3 项化学中位/均值阈值 OAV、壬烯醛分位风险与缺测标记 |
| **D10** | **严格防数据泄露边界** | `8.xlsx` 含原文 SHAP/MDI；`2.csv`/`5.csv`/`6.csv` 基于全量 250 样计算 | 全样本相关性矩阵与原文 SHAP 均隐含测试折统计量 | ① **绝对禁止** `8.xlsx` 的 SHAP/MDI 进入任何训练流程（仅作问题 1 外部文献对照）；② 问题 2 必做 **A3 零泄露折内图对照**（严格在训练折内重算 Spearman 图与 Copula 协方差），与使用附件给定 `2.csv` 同口径对比披露 |

---

## 三、问题一完备研究方案：低/无醇啤酒（Low/No alcohol）化合物–风味瓶颈诊断与酿造调控

### 3.1 四阶段诊断与调控闭环设计

```mermaid
flowchart TD
    P1["阶段1：去乙醇风格原型匹配与三层对照体系\n(6大酿造粗类 + 严苛无醇n=6 + 1:3基底配对)"] --> P2["阶段2：双层(社区级+单体级)系统性偏移诊断\n(复赛融合初赛9大Louvain社区 + 分层置换/FDR + 比值掩蔽指标)"]
    P2 --> P3["阶段3：双源感官归因与因果中介路径分解\n(4.csv品评 + 7.csv消费论坛 + TreeSHAP + Bootstrap多中介分解)"]
    P3 --> P4["阶段4：无醇红线约束反事实配方优化与工艺落地\n(结合初赛chemical_rules.json三级证据 + Beer#223标杆对照)"]
```

### 3.2 阶段一：显式 6 大粗类构建与去乙醇风格原型匹配

1. **构建标准 6 大酿造粗类 `tasting_category_coarse`**（将 242 款全醇对照样本归入 6 个发酵与原料语义清晰的粗类）：
   - **C1 淡爽拉格/金艾（Pale/Crisp, $n=73$）**：`Blond`(31), `Hoppy`(17), `Pils/Lager`(11), `Saison`(10), `Brut`(4)
   - **C2 小麦/香料（Wheat/Spiced, $n=12$）**：`Wheat`(12)
   - **C3 琥珀/深色麦芽（Amber/Dark Malt, $n=61$）**：`Stout/Porter`(13), `Amber`(12), `Brown`(12), `Dubbel`(10), `Christmas`(9), `Scotch`(5)
   - **C4 烈性修道院（Strong Abbey, $n=46$）**：`Tripel`(28), `Strong ale`(18)
   - **C5 酸啤/野菌（Sour/Wild, $n=42$）**：`Lambic`(11), `Kriek`(10), `West Flanders ale`(7), `Brett/cofermented`(6), `Flanders old brown`(5), `Faro`(3)
   - **C6 果味啤酒（Fruitbeer, $n=8$）**：`Fruitbeer`(8)
2. **去乙醇风格原型映射（Ethanol-Removed Archetype Matching）**：
   - 剔除乙醇及发酵程度强共变特征，仅使用反映原料与基底工艺的稳定特征集 $\mathcal{F}_{\text{base}}$（色度 `color.EBC.`、苦度 `bitterness`、香料标记 `orange/coriander/clove` 与萜烯、焦糖/烘烤标记 `A/F_malt_cara/burn`、野菌酸标记 `lactic/acetic/barnyard`），采用 Ledoit-Wolf 收缩协方差计算马氏距离与余弦相似度，将 8 款 `Low/No alcohol` 样本客观映射至真实粗类：
     - `Beer #10`（0.00% ABV, 强烈橙皮/丁香香料感）$\to$ **C2 小麦/香料**；
     - `Beer #86`（0.25% ABV, 22.35 EBC 琥珀焦糖烘烤感）$\to$ **C3 琥珀/深色麦芽**；
     - `Beer #2, #83, #40, #155, #141, #223`（6.0–12.0 EBC 淡色清爽基底）$\to$ **C1 淡爽拉格/金艾（核心对标 `Pils/Lager` + `Blond`）**。
3. **三层稳健对照设计**：
   - **主口径（$n=8$ 粗类内分层对比）**：完整覆盖全部 8 款 `Low/No alcohol` 样本；
   - **敏感性口径 B（严格低/无醇子集，$n=6$）**：排除 `Beer #155`(3.30% ABV) 与 `Beer #141`(3.80% ABV) 两款低度佐餐啤，检验核心偏移在 $\text{ABV} \le 1.1\%$ 严格无醇样中是否更为剧烈；
   - **敏感性口径 C（1:3 基底近邻配对对照）**：为每款低/无醇酒匹配 3 款同粗类最近邻全醇酒，执行配对检验（Paired Permutation / Wilcoxon Signed-Rank），消除粗类内部子风格混杂。

### 3.3 阶段二：双层（社区级 + 单体级）化合物系统性偏移与掩蔽比值诊断

1. **单体级分层均值差与小样本无偏统计推断**：
   - 在每个匹配粗类 $c$ 内计算差值 $\Delta_{c,j} = \bar{x}_{c,\text{LN},j} - \bar{x}_{c,\text{Full},j}$、小样本校正效应量 Hedges' $g_{c,j}$，并用逆方差加权汇总跨粗类效应量 $g_{\text{pooled},j}$；对于已确认 `log10` 的 37 列，同步报告几何倍数变化 $\text{FC}_j = 10^{\Delta_{\text{pooled},j}}$。
   - 执行 **粗类内分层精确置换检验（$B=10{,}000$ 次）+ Mann-Whitney U 检验 + Benjamini-Hochberg FDR 校正（$q < 0.05$）**，完全不依赖高斯假设且对 `-1.8178` 左删失免疫。
2. **社区级（Cluster-Level）偏移诊断（直接承接初赛第二问核心优势）**：
   - 直接复用初赛 `2.csv`（$\rho \ge 0.40$）得到的 **9 大共表达社区（M1–M9）+ 15 个孤立节点**，结合 `8.xlsx[origin_paper]`（`Yeast` 78 / `Hops` 77 / `Spices` 23 / `Malt` 21 / `Wild flora` 6 / `Others` 21），计算社区第一主成分得分（Community Eigen-Metabolite）与通路富集得分（GSEA / Fisher 检验），彻底避免高共线性下“只见树木不见森林”的误判。
3. **“绝对浓度 vs 风味掩蔽比值”双重视角深度检验**：
   - 专门构造并检验 5 项酿造平衡衍生比值（严格限于已确认 `log10` 或同量纲列）：
     - **生青掩蔽比**：$\log_{10}(\text{Acetaldehyde}) - \text{esters\_sum}$（检验乙醛相对果香酯掩蔽层的突出度）；
     - **麦汁醛掩蔽比**：`X3.methylbutanal`、`furfural`、`phenylacetaldehyde` 相对 `esters_sum` 秩差；
     - **甜酸失衡比**：`GFS` $-\ \text{acids\_sum}$ 及 `GFS` $-\ \text{lactic\_acid}$；
     - **苦甜平衡比（BU:GU 代理）**：`bitterness` $-\ \text{GFS}$；
     - **酯醇比**：`esters_sum` 相对 `isoamyl_alcohol`/`isobutanol`（区分“限制发酵全线偏低”与“物理热脱醇选择性吹脱挥发酯”两种工艺指纹！）。

### 3.4 阶段三：化合物偏移 $\to$ 双源感官缺陷机理归因与因果中介分解

1. **双源感官痛点联合建模**：
   - 专业品评端（`4.csv`）：核心缺陷维 `body`（`-0.94σ`）、`aftertaste`（`-1.26σ`）、`alcohol`（`-1.66σ`）、`bitternes`（`-1.11σ`）、`overall`（`-0.91σ`）、`A_esters_all`（`-0.63σ`）、`A_hops_all`（`-0.59σ`）、`sweetness`（`+0.44σ`）、`A_malt_grain`（`+0.29σ`）；
   - 消费者论坛端（`7.csv`，剔除 3 个全空列）：真实痛点 `aroma/taste_cardboard`（`+3.66σ`）、`aroma/taste_corn`（`+1.55σ`）、`aroma/taste_grainy`（`+1.44σ`）、`aroma/taste_cereal`（`+1.06σ`）、`aroma/taste_acetaldehyde`。
2. **双模型可解释归因 + 外部对照**：
   - 联合采用初赛已验证的**分组置换重要性（Group PFI）**、**正则化 GBDT + TreeSHAP** 与 **稀疏偏最小二乘（sPLS-R）**，建立“共表达社区 $\to$ 单体化合物 $\to$ 具体感官缺陷”的定量归因链；
   - 归因完成后，与 `8.xlsx[GBM SHAP Values]` 做外部独立文献一致性校验（交叉确认 `ethyl_acetate` `-0.577`、`ethyl.phenylacetate` `-0.219`、`ethanol` `-0.214`、`ethyl_octanoate` `-0.196`、`lactic_acid` `-0.163` 的排位），同时恪守初赛审稿原则：**严明统计归因属于观测关联线索，不将预测重要性直接宣称为单体因果效应**。
3. **并行多中介路径分析（Parallel Multiple Mediation Analysis）**：
   - 设处理变量 $T = \mathbb{I}(\text{Low/No})$（辅以连续变量 $-\text{ethanol}$ 敏感性分析），控制基底粗类协变量 $C$，以 4 个正交/低共线可调控代谢簇得分 $M_1$（酯类簇）、$M_2$（高级醇与甘油簇）、$M_3$（糖酸平衡 `GFS/lactic/pH`）、$M_4$（麦芽/氧化醛与酒花萜烯簇）为中介变量，对 `body`、`aftertaste`、`overall` 执行 **5,000 次非参数 Bootstrap 中介分解**：
     $$M_k = \alpha_{0,k} + a_k T + \gamma_k^\top C + \varepsilon_k, \qquad Y = \beta_0 + c' T + \sum_{k=1}^{4} b_k M_k + \delta^\top C + \eta$$
   - 精确量化**乙醇直接效应（$\text{ADE}=c'$）**与**可弥补代谢间接效应（$\text{ACME}_k = a_k b_k$）**占比，从数学上论证“不加酒精也能大幅修复低/无醇啤酒感官瓶颈”的可行空间（并显式声明：基于观测横截面数据的中介分解受潜在未观测混杂限制，作为工艺调控靶点优先级依据而非湿实验因果证明）。

### 3.5 阶段四：无醇约束反事实优化、标杆对照与三级证据酿造调控矩阵

1. **承接初赛 Q3 的约束反事实配方优化（锁定无醇红线）**：
   - 使用复用自初赛 Q1 的冻结高质量感官代理 $\hat{f}(\mathbf{x})$（及问题二融合模型交叉检验，确保“选候选代理”与“终评价代理”分离，吸取初赛 Q3 `R03` 审稿经验！），对典型缺陷低/无醇样（`Beer #2`, `Beer #40`, `Beer #86`）求解：
     $$\max_{\Delta\mathbf{x}} \; w_1 \hat{f}_{\text{overall}}(\mathbf{x}_0+\Delta\mathbf{x}) + w_2 \hat{f}_{\text{body}}(\mathbf{x}_0+\Delta\mathbf{x}) + w_3 \hat{f}_{\text{aftertaste}}(\mathbf{x}_0+\Delta\mathbf{x}) - \lambda_1 \hat{P}_{\text{defect}}(\mathbf{x}_0+\Delta\mathbf{x}) - \lambda_2 \|\mathbf{w}_{\text{cost}}\odot \Delta\mathbf{x}\|_1$$
   - **五项硬约束（吸取初赛 Q3 审稿 `R02`/`R04`/`R05` 教训）**：
     1. **无醇红线**：$\Delta x_{\text{ethanol}} = 0$；
     2. **明确可调集与尺度合法性**：仅在已确认物理尺度（37 `log10` + 33 `identity`）且工艺可干预的代谢物子集中搜索，同步用初赛 `Q3-AGG-LOCAL-v1` 恢复关系更新派生汇总列（`esters_sum`, `aroma_hops_sum`, `acids_sum`, `sulfur_sum`, `kcalperc`）；
     3. **经验可行域**：保持在同类商用啤酒 $[Q_{0.05}, Q_{0.95}]$ 内并做近邻密度校验；
     4. **缺陷不恶化硬约束**：遵循初赛 Q3 严格公式 $e_j(C_{\text{new}}) \le e_j(C_{\text{source}})$（$e_j(C)=\max(C-T_j,0)$，控制 `DMS`, `Diacetyl`, `4VG`）+ 壬烯醛浓度不升 + 陈旧酒花代理不升；
     5. **稀疏预算敏感性**：测试干预靶点数 $K \in \{3, 5, 8\}$ 的 Pareto 收益前沿，避免单一自定预算导致的局限结论。
2. **组内天然正向标杆印证（`Beer #223` 案例解剖）**：
   - 将反事实优化靶点与数据集中 **0.00% ABV 却取得 `overall = -0.141`（近乎追平全醇 Pils/Blond `-0.025`）的 `Beer #223`** 逐项比对（`ethyl_acetate = 4.27 mg/L`, `glycerol = 1.63 g/L`, `pH = 4.125`, `bitterness = 20.02 IBU`, 适量 `coriander`/`hops` 支撑），实现“数学反事实优化 × 商业现实标杆”双向闭环。
3. **带三级化学证据等级的可操作酿造调控表（复用初赛 `chemical_rules.json`）**：
   每条调控建议均显式标注**靶点化合物、目标调整区间、对应酿造工艺动作、初赛化学证据等级（S9/H1/V2S2 等编号）与适用边界**：
   - **L1 强证据（已有无醇基酒单体干预实证）**：
     - 增补酒花萜醇与支链果香酯（`linalool`, `geraniol`, `ethyl_2.methyl_butyrate`, `ethyl_isovalerate`, `ethyl.isobutyrate` — 来源 **S9 无醇基酒单体剂量实验**）$\to$ 低温干投芳香酒花或膜脱醇后香气回添，直接重建果香/柑橘层并掩蔽麦汁味；
     - 增补 $\beta$-葡聚糖（`betaglucan.mg.L.` — 来源 **V2S2 无醇啤酒加标实验**）与调控甘油/糊精 $\to$ 采用 **$76\text{--}78^\circ\text{C}$ 高温糖化**钝化 $\beta$-淀粉酶，压低可发酵残糖 `GFS` 同时保留黏稠糊精与 $\beta$-葡聚糖，直接修复 `Body` 单薄；
     - 适度乳酸酸化（`lactic_acid.mg.L.` — 来源 **S6 酸味干预实验**）$\to$ 生物酸化将 pH 从 `4.3–4.55` 回调至 `4.1–4.2`，平衡高残糖甜腻感并拉长清爽 `Aftertaste`。
   - **L2 中证据（GC-O / 无醇麦汁重组与缺失实验）**：
     - 抑制麦汁 Strecker 醛（`X3.methylbutanal`, `phenylacetaldehyde`, `X.E..beta.damascenone` — 来源 **H1 无醇啤酒麦汁味重组/缺失实验**）与纸板味（`X.E..2.nonenal` — 来源 **H9 单体阈值实验**）$\to$ 采用冷接触发酵（$0\text{--}2^\circ\text{C}$ 酵母生物还原麦汁醛）、剧烈煮沸（蒸发率 $\ge 8\%$ 驱除 SMM/DMS 前体）与全流程低溶氧控制（DO `<50 ppb`）。
   - **L3 统计与文献综合建议（产酯主轴修复）**：
     - 提升 `ethyl_acetate`（至 `4–12 mg/L`）、`isopentyl_acetate`、`ethyl_octanoate`/`ethyl_hexanoate` 与 `glycerol`（至 `1.5–2.5 g/L`）$\to$ 选用产酯产甘油型麦芽糖阴性非酿酒酵母（*S. ludwigii*, *P. kluyveri*, *T. delbrueckii*）替代简单低温停滞发酵，从源头避免酯/甘油塌陷与生青失衡。

---

## 四、问题二完备研究方案：多源异构融合的批次级质量预警系统（TriModal-BrewGuard v2）

### 4.1 架构设计核心思想：初赛 SOTA 底座 × 复赛三模态真融合

面对 $N=250$ 小样本、高达 **70% 特征缺失率** 以及 **四项联合输出**，单纯堆砌重型深度学习会严重过拟合，而单纯套用普通树模型又会在 50%/70% 缺失下急剧退化。**TriModal-BrewGuard v2** 的核心突破在于：
1. **将模态 2（`2.csv` 相关结构）转化为高缺失下的“解析信息恢复引擎”**：利用 Nonparanormal / Gaussian Copula 图条件期望闭式重构缺失化合物并给出逐特征条件方差 $\hat{\sigma}_{\text{imp},j}$，辅以轻量带符号 Masked Feature-GAT 编码跨社区拓扑；
2. **将初赛证明 SOTA 的多输出表格引擎（`B+L+C`：核回归 + 分组树 + TabPFN + TabICLv2 + 潜空间）无缝升级为引擎 A**，与轻量三模态图网络（引擎 B）通过**缺失率自适应门控**融合；
3. **将模态 3（`3.xlsx` 评分规范）以硬拓扑（6→24 父子门控解码 + 6 语义块标签图拉普拉斯正则 + 离散/连续损失分化）注入多任务输出头**，在输入极度残缺时依靠输出端结构先验稳住预测方差；
4. **用 Mask-Conditional CV+ / CQR & APS & Mondrian 共形校准器**统一包裹三大任务，确保在 0%/30%/50%/70% 全档位实现**条件覆盖稳定达标（$90\%\pm 2\%$）**且不确定度可驱动工业级“绿/黄/红”放行决策。

```mermaid
flowchart TB
    subgraph Modalities["三源异构模态"]
        M1["模态1: 1.csv 批次化学观测\n(四分区变换 + 缺失掩码 m + 左删失掩码 c)"]
        M2["模态2: 2.csv 化学相关图谱\n(带符号稀疏图 Top-10 ∪ |ρ|≥0.35 + 9大Louvain社区)"]
        M3["模态3: 3.xlsx 感官本体规范\n(6语义块 + 6→24父子门控树 + numeric/categorical类型)"]
    end

    M1 --> Copula["阶段一：模态2驱动的图条件重构器\nNonparanormal Gaussian Copula (收缩协方差)\n输出: 重构谱 x_hat + 逐特征条件方差 σ_imp + 社区观测覆盖率"]
    M2 --> Copula

    Copula --> EngA["引擎 A：升级版初赛 SOTA 表格底座\n(K_proj核回归 + 分组ET + TabPFN + TabICLv2 + 潜空间L)\n输入含 x_hat + m + c + σ_imp + 9社区聚合统计"]
    Copula --> EngB["引擎 B：三模态轻量图融合网络\n2层带符号 Masked Feature-GAT (基于2.csv)\n+ Rubric Query Cross-Attention (基于3.xlsx)"]
    M2 --> EngB
    M3 --> EngB

    EngA --> Gate["阶段二：缺失率自适应门控集成\nα(r_miss) 动态平衡引擎A(低缺失极精)与引擎B(高缺失抗退化)"]
    EngB --> Gate

    Gate --> Out1["输出①：层次化风格判定头\n(6粗类 → 22细类条件概率 + Focal + 温度缩放)"]
    Gate --> Out2["输出②：感官本体门控多任务头\n(父子门控解码 + 语义块拉普拉斯正则 → Full-50 / Core-40 / AF30)"]
    Gate --> Out3["输出③：Noisy-OR 缺陷风险预警头\n(5单项概率 → 联合缺陷概率 + 化学OAV物理溯源)"]
    M3 --> Out2

    Out1 --> CP["阶段三：Mask-Conditional 共形预测校准层\n(CV+/CQR局部加权区间 + APS风格集 + Mondrian三色预警)"]
    Out2 --> CP
    Out3 --> CP
```

### 4.2 三大模态的精确数学融合设计

#### 1. 模态 2（`2.csv`）——无孤立点带符号图与 Gaussian Copula 闭式条件重构
- **图密度实证依据**：实测 `2.csv` 当 $|\rho|\ge 0.6$ 时孤立节点达 101 个；当采用**带符号混合稀疏图 $\mathcal{E} = \{(u,v): |\rho_{uv}|\ge 0.35\} \cup \text{Top-}10\text{-kNN}(|\rho|)$** 时，实现 **0 孤立节点**，平均度 $\sim 23$，即便随机缺失 70%，每个缺失节点平均仍有 $\sim 7$ 个强相关观测邻居支撑恢复！
- **Gaussian Copula 条件期望与条件方差（零过拟合闭式解）**：
  由非正态半参数图理论（Liu et al., *JMLR* 2009），将 Spearman 秩相关矩阵 $\mathbf{R}_S$ 映射为高斯潜在相关矩阵：
  $$[\mathbf{R}_G]_{uv} = 2\sin\!\left(\frac{\pi}{6}[\mathbf{R}_S]_{uv}\right)$$
  结合训练集折内各特征边际标准差与 Ledoit-Wolf 收缩正则保证严格正定：$\mathbf{\Sigma}_\lambda = (1-\lambda)\mathbf{D}_\sigma \mathbf{R}_G \mathbf{D}_\sigma + \lambda \mathbf{D}_\sigma^2$（默认折内优选 $\lambda \in [0.05, 0.25]$）。对任意测试批次，记观测集 $O=\{j: m_j=0\}$、缺失集 $U=\{j: m_j=1\}$，得条件重构均值与协方差：
  $$\hat{\mathbf{x}}_U = \boldsymbol{\mu}_U + \mathbf{\Sigma}_{UO}\mathbf{\Sigma}_{OO}^{-1}(\mathbf{x}_O - \boldsymbol{\mu}_O), \qquad \hat{\mathbf{\Sigma}}_{U|O} = \mathbf{\Sigma}_{UU} - \mathbf{\Sigma}_{UO}\mathbf{\Sigma}_{OO}^{-1}\mathbf{\Sigma}_{OU}$$
  *(工程亮点：当 $r=0\%$ 时 $\hat{\mathbf{x}}$ 严格等于原始观测，无额外插补失真；当 $r=70\%$ 时，利用全部 30% 观测特征一次性联动整个 231×231 相关性网络完成全局最优最小均方重构，并天然输出逐维条件标准差 $\hat{\sigma}_{\text{imp},j} = \sqrt{[\hat{\mathbf{\Sigma}}_{U|O}]_{jj}}$！)*
- **社区级抗缺失增强特征**：承接初赛 9 大 Louvain 社区，为每个社区额外计算“观测加权特征均值”与“社区有效观测占比”，使下游模型显式感知哪些代谢模块信息完整、哪些模块高度缺失。

#### 2. 模态 3（`3.xlsx`）——感官评分规范本体建模
将 `3.xlsx` 的评分规则形式化为三项可落地机制：
1. **6→24 父子残差门控结构**：针对 `A/F_malt/hops/esters` 6 组父子关系，借鉴 `=IF(ISBLANK(C_child),0,Q_parent)` 门控逻辑，子维度预测显式受父维度预测门控调制：
   $$\hat{y}_c = \sigma(\mathbf{w}_c^\top \mathbf{z} + \beta_c \hat{y}_p)\cdot (\gamma_c \hat{y}_p + b_c) + \delta_c(\mathbf{z})$$
   同时在跨输出残差校正分量 $C$（承接初赛公式 5）中，按 `3.xlsx` 6 大语义块（Aroma-Malt/Hops/Esters、Flavour-Malt/Hops/Esters、Palate/Basic、Faults、Spiced、Lambic）构建块内+父子跨输出岭校正矩阵。
2. **语义块标签图拉普拉斯正则**：基于 `3.xlsx` 语义块同属关系与训练折内感官相关矩阵构建 50×50 标签图拉普拉斯 $\mathbf{L}_{\text{sens}}$，对多任务回归投影权重 $\mathbf{W}_{\text{sens}}$ 施加平滑约束 $\eta_1\operatorname{Tr}(\mathbf{W}_{\text{sens}}^\top \mathbf{L}_{\text{sens}} \mathbf{W}_{\text{sens}})$，防止高缺失下稀疏子维度剧烈抖动。
3. **分类型差异化损失**：严格按 `8.xlsx[Sensory names]` 区分 26 个 `numeric` 维度（Huber Loss）与 24 个 `categorical` 门控稀疏维度（Pinball 分位数 + Huber 混合损失），同时输出分位数 $[\hat{q}_{0.05}, \hat{q}_{0.50}, \hat{q}_{0.95}]$ 直接驱动 CQR 共形预测。

#### 3. 四任务联合输出头设计
- **任务① 层次化风格判定头**：6 大粗类概率 $P(C_g|\mathbf{z})$ $\times$ 粗类内细类条件概率 $P(F_l|C_g, \mathbf{z})$，结合类平衡 Focal Loss 与折内温度缩放（Temperature Scaling），解决 `Faro`(3 例)/`Brut`(4 例) 长尾极度不平衡，同步输出 22 细类与 6 粗类指标。
- **任务② 40/50 维感官评分头**：由上述引擎 A（升级版 `B+L+C`）与引擎 B（Masked Feature-GAT + Rubric Cross-Attention）经缺失率自适应门控 $\alpha(r) = \sigma(a_0 + a_1 r)$ 融合输出，统一报告 **Core-40**（主对齐题面）、**Full-50**（全覆盖 `4.csv`）与 **AF30**（直接对接初赛指标）三组口径的 MAE、RMSE、$R^2$、Pearson $r$、Spearman $\rho$。
- **任务③ 缺陷风险概率与溯源头**：
  - **主口径（感官五维高风险并集）**：直接学习 5 项单缺陷校准概率 $\hat{p}_k = P(y_k > \tau_k | \mathbf{x}^{\text{obs}}, \mathbf{m})$（主设 $\tau_k=1.0$，阳性率 `22.4%`），再经广义 Noisy-OR 合成批次总缺陷风险概率：
    $$\hat{P}_{\text{defect}} = 1 - \prod_{k=1}^{5}(1 - \hat{p}_k)^{\gamma_k}$$
    联合优化单缺陷 BCE + 总缺陷 BCE/Brier，既保证高 ROC-AUC/PR-AUC，又天然输出每项缺陷的边际风险贡献占比；
  - **敏感性与风格校正**：完整对比 $\tau \in \{0.8, 1.0, 1.2, 1.5\}$、分列 95% 分位（阳性率同为 `22.4%`）以及 `4VG` 风格残差校正口径（剔除比利时小麦/修道院风格基线，避免把正常丁香酚特征误报为缺陷）；
  - **辅助模块（化学 OAV 物理溯源）**：对 `DMS`、`Diacetyl`、`4VG` 基于重构化学浓度输出中位/均值阈值双情景 OAV 超标概率（单列原表缺测样本 `Beer #28/#119` 等，承接初赛 Q3 严谨边界）。

#### 4. 任务④ 缺失感知共形预测（Mask-Conditional CV+ / CQR & APS & Mondrian）
针对 $N=250$ 小样本和跨缺失率（0%–70%）异方差特性，避免普通 Split-CP 的样本浪费与 70% 缺失条件欠覆盖问题：
- **连续感官区间（Mask-Conditional Locally-Weighted CV+ / CQR）**：
  利用 5 折交叉验证全部折外残差作为校准池，构造融合分位数半宽与 Copula 重构不确定度的局部加权非一致性分数：
  $$S_{i,d}(\mathbf{m}_i) = \frac{|y_{i,d} - \hat{y}_{i,d}|}{\frac{1}{2}(\hat{q}_{0.95,i,d} - \hat{q}_{0.05,i,d}) + \kappa_d \sqrt{\mathbf{w}_d^\top \hat{\boldsymbol{\sigma}}_{\text{imp},i}^2} + \epsilon}$$
  对每个缺失率档位 $r \in \{0\%, 30\%, 50\%, 70\%\}$ 分桶计算有限样本修正分位数 $Q_{1-\alpha,d}^{(r)}$（名义覆盖率 $1-\alpha=90\%$，辅以 $80\%/95\%$ 校验），同时基于最大归一化残差 $S_i^{\text{joint}} = \max_{d\in\mathcal{D}_{40}} S_{i,d}$ 输出 40 维联合覆盖带。
- **风格判定预测集（APS / RAPS）**：输出满足 $P(Y_{\text{style}} \in \mathcal{C}(X,M)) \ge 1-\alpha$ 的风格候选集，检验 0%→70% 缺失下覆盖率稳居 $\ge 90\%$ 且平均集合大小平缓合理增长。
- **缺陷风险 Mondrian 共形校准与三色工业预警**：对阴/阳两类分别校准 Mondrian 共形 $p$-value，输出**绿灯放行 / 黄灯高不确定度复检（自动推荐定向补测 3–5 项信息增益最高的缺失化合物）/ 红灯缺陷拦截**可执行工业决策。

---

### 4.3 严苛验证协议、性能退化率与 7 组消融矩阵

1. **验证协议（无缝衔接初赛）**：采用 **3 次重复 5 折分层交叉验证（按 `tasting_category_fine` 分层，与初赛一致，每折 200 训练 / 50 测试）**；所有标准化、Copula 矩阵、图构建、模型参数与共形分位数严格折内拟合。
2. **双模式缺失压力测试**：
   - **主评测（MCAR 四档）**：对测试折施加 `0% / 30% / 50% / 70%` 随机特征缺失，每档执行 **10 次独立蒙特卡洛缺失掩码抽样**报告均值 ± 标准差；
   - **进阶工业测试（Block-MAR 仪器块缺失）**：模拟产线整台 GC-MS 挥发物检测仪离线（仅保留基础理化/常规指标），检验工业真实缺失下的稳健性。
3. **性能退化率（PDR）官方标准量化**：
   $$\text{PDR}_{\uparrow}(r) = \frac{M(0\%) - M(r)}{|M(0\%)|}\times 100\%, \qquad \text{PDR}_{\downarrow}(r) = \frac{E(r) - E(0\%)}{E(0\%)}\times 100\%$$
   覆盖风格 Macro-F1 / Top-1、Core-40 平均 $r$ / $R^2$ / MAE、缺陷 ROC-AUC / Brier Score 及共形覆盖偏差 $\max_r |\text{Cov}(r)-0.90|$。
4. **7 组递进对照与消融实验矩阵**：

| 实验编号 | 模态与方法配置 | 核心对比目的 |
| :--- | :--- | :--- |
| **B0（单模态中位数基线）** | 仅 `1.csv` + 折内中位数插补 + LightGBM/Ridge | 衡量常规方法在 30%/50%/70% 缺失下的剧烈退化基准 |
| **B1（通用统计插补基线）** | 仅 `1.csv` + IterativeImputer (MICE/KNN) + CatBoost | 验证通用插补 vs 基于 `2.csv` 领域图重构的差异 |
| **B2（初赛底座直迁基线）** | 初赛 Q1 定版 `B+L+C`（无图重构、无缺失增强训练） | 量化“固定预测器阶段遮挡”（初赛范式）到“缺失感知三模态融合”（复赛范式）的代际提升 |
| **A1（+模态 2 消融）** | `1.csv` + `2.csv`（Copula 图重构 + Masked Feature-GAT） | 独立分离**模态 2 相关图谱**对高缺失退化率（PDR）的压降贡献 |
| **A2（+模态 3 消融）** | `1.csv` + `3.xlsx`（父子门控 + 感官语义块拉普拉斯正则） | 独立分离**模态 3 评分规范本体**对 40/50 维感官精度与稳定性的贡献 |
| **A3（零泄露折内图对照）** | 三模态完整架构，但用**训练折内重算 Spearman** 替代附件 `2.csv` | 严格自证性能非来自 `2.csv` 全量样本信息泄露（呼应初赛高标准审稿纪律） |
| **Full（TriModal-BrewGuard v2）** | 完整三模态双引擎融合 + 缺失增强 + Mask-Conditional CV+/APS | 最终交付主模型，全面验证精度、低 PDR 退化率与 90% 稳定条件覆盖 |

---

## 五、论文精炼版式规划（严控 ≤30 页红线）与十图视觉蓝图

吸取初赛提交包正文延至 33 页需要压缩的经验，复赛论文建议**前置锁定 26–28 页精炼结构**，所有超长明细表、完整 231 字段台账与逐酒检验表放入支撑材料 CSV/附录：

| 章节 | 建议页数 | 核心内容与交付物 |
| :--- | :---: | :--- |
| **摘要与关键词** | 1 页 | 精炼给出 10 项数据审计核心结论、问题一“四塌陷一暴增+掩蔽崩塌”定量结论与酿造靶点、问题二 0%→70% 四任务核心精度/退化率/90% 共形覆盖 |
| **一、问题重述与数据深度审计** | 3 页 | 附件 1–8 全量核验表、37 `log10`/33 `identity`/161 未定标三态台账、6,807 处左删失审视、`2.csv` 精准验证与 `3.xlsx` 公式本体解析（含 `AG76→AG90` 勘误） |
| **二、问题一：低/无醇啤酒瓶颈诊断与酿造调控** | 8 页 | 6 大粗类与去乙醇原型匹配 $\to$ 社区+单体双层偏移与比值掩蔽反转 $\to$ `4.csv`+`7.csv` 双源归因与多中介分解 $\to$ 无醇约束反事实优化、`Beer #223` 对照与三级证据工艺调控表 |
| **三、问题二：TriModal-BrewGuard 批次级质量预警** | 10 页 | 三模态数学架构（Copula 图重构 + 升级版初赛 `B+L+C` + Masked GAT + `3.xlsx` 父子门控）$\to$ 四输出头与 Noisy-OR 缺陷融合 $\to$ Mask-Conditional 共形预测 $\to$ 0%–70% MCAR/Block-MAR 退化率、7 组消融、零泄露对照与 3 类批次预警实例 |
| **四、敏感性分析、模型局限与工业价值** | 2.5 页 | 小样本 $n_{\text{LN}}=8$ 边界、$4\text{VG}$ 风格校正阈值、非湿实验因果边界声明、“黄灯主动定向补测”为啤酒厂节省 50%–70% 检测成本的降本测算 |
| **参考文献与支撑材料索引** | 1.5 页 | 规范学术引用 + 干净目录一键端到端复现清单（不含原始数据、附 SHA-256 校验） |

**全套 10 张出版级核心配图（统一配色、300 DPI）**：
1. **图 1**：化学三态尺度核查散点图 + 6,807 处左删失/73 处 NA 分布全景热图；
2. **图 2**：`2.csv` 9 大 Louvain 共表达社区网络图 + `3.xlsx` 6→24 父子门控本体拓扑图；
3. **图 3**：低/无醇啤酒去乙醇风格原型 UMAP 投影与马氏距离匹配连线图；
4. **图 4**：化合物系统性偏移火山图（单体+社区富集）与“乙醛绝对值下降 vs 乙醛/总酯比值飙升”特写对照图；
5. **图 5**：化学偏移 $\to$ 双源感官缺陷（`4.csv`+`7.csv`）并行多中介路径占比分解图；
6. **图 6**：无醇约束反事实优化前/后感官剖面与 `Beer #223` 标杆雷达图 + 靶点定量调整图；
7. **图 7**：TriModal-BrewGuard v2 三模态融合与共形预警系统架构流程图；
8. **图 8**：0%/30%/50%/70% 缺失率四任务性能与相对退化率（PDR）曲线（含 B0/B2/A1/A2/A3/Full 消融对比）；
9. **图 9**：Mask-Conditional CV+/APS 共形预测校准图（对比普通 Split-CP 在 70% 缺失下的覆盖塌陷 vs 本方案稳守 90% 覆盖线及区间自适应扩张）；
10. **图 10**：批次级质量预警决策仪表板（绿灯正常批 / 黄灯高缺失定向补测批 / 红灯缺陷拦截批，含风格集、40 维感官区间与 Noisy-OR 缺陷根因分解）。

---

## 六、复赛复用初赛成果的论文合规说明与表述规范

在数学建模竞赛（含 MathorCup 复赛）中，**同赛题、同数据集下合理延续并升级本队初赛方法与底层核查成果是完全合规且常见的科研实践**，但评审专家极度反感两类问题：**① 文本大段照搬初赛论文（触发查重或缺乏增量工作质疑）；② 复赛论文无法自洽（让评委“去翻初赛论文才能看懂”）或支撑材料缺失复现链路**。因此须严格遵守以下“四原则 + 三类规范表述范式”：

### 6.1 四大合规底线原则
1. **逻辑完全自洽（Self-Contained）**：复赛评委通常**独立盲审复赛论文，不会调阅初赛稿件**。任何在复赛中引用的数据审计结论、共表达社区定义、感官预测底座或化学证据库，必须在复赛正文中以精炼篇幅完整交待核心定义、公式与参数，严禁出现“详见我队初赛论文”之类的外部悬空引用。
2. **明确区分“直接沿用”与“复赛重算/升级”**：
   - **静态客观台账（可直接复用并复核）**：如字段尺度核查表、19 处希腊字母修复字典、`3.xlsx` 公式勘误（`AG76→AG90`）及人工核读的文献化学证据规则库（`chemical_rules.json`），属于客观数据资产，可直接沿用并在附录列出清单；
   - **统计与模型结果（必须按复赛新协议重跑并独立成表）**：例如初赛 Q1 的 `B+L+C` 模型在复赛中作为**问题二消融基线 B2 与引擎 A 底座**、或作为**问题一反事实优化代理**时，**必须在复赛统一划分（3×5 折）与复赛任务口径（0%/30%/50%/70% 缺失、Core-40/Full-50、5 项缺陷）下重新端到端运行并输出完整结果**，绝不直接拷贝初赛旧表格数值冒充复赛实验。
3. **文风与结构彻底重写（防文本重复与审稿疲劳）**：严禁整段复制初赛文字；将初赛内容浓缩为复赛第一章/相关方法小节中的 **1–2 页紧凑“前期基础与方法承接”**，把 85% 以上篇幅留给复赛两大全新任务（低/无醇因果瓶颈与反事实调控、三模态高缺失融合与共形预警）。
4. **支撑材料独立闭环可复现**：复赛提交的支撑材料 ZIP 必须**自带所有复用的代码模块、字段字典、化学规则 JSON 及单入口运行脚本**，能在干净目录中独立从附件 1–8 跑通全部复赛结果，不依赖指向初赛目录的外部路径。

### 6.2 论文中可直接套用的规范表述范式
- **范式 A（数据审计与证据库承接，用于第一章）**：
  > “在对附件 1–8 的全量一致性核验基础上，本文沿用并扩展了本队在同源数据集前期阶段建立的字段尺度三态台账（37 项 `log10`、33 项原值、161 项未定标）与分级化学文献证据库，并针对复赛任务进一步补充了 6,807 处仪器检出限左删失（LOD）审计及低/无醇子群粗标签匹配核查。”
- **范式 B（问题一复用共表达社区与感官代理，用于第二章）**：
  > “为克服低/无醇样本量小（$n=8$）与 231 项化合物强共线难题，本文引入基于附件 2 Spearman 正相关网络（$\rho\ge 0.40$，加权 Louvain 模块度 $Q=0.5246$）划分的 9 个共表达社区与 15 个孤立节点，开展‘社区级—单体级’双层偏移诊断；在反事实配方优化阶段，以经同源数据验证的多输出感官预测器作为代理目标，并按复赛统一划分重新校准评估，确保选优与终评口径一致。”
- **范式 C（问题二复用 `B+L+C` 预测底座作为基线与引擎 A，用于第三章）**：
  > “在三模态融合框架中，本文将已验证在 250 样本小数据上具备高精度的多输出表格融合器（记为基线 B2，融合核回归、分组 ExtraTrees、TabPFN、TabICLv2、潜在感官分量与跨输出残差校正）作为引擎 A 底座，但**所有预处理、折内图重构、缺失增强训练与共形校准均在复赛统一 3×5 折交叉验证及 0%/30%/50%/70% 缺失协议下完整重训**；消融实验明确量化了引入模态 2（Copula 图重构 + Masked Feature-GAT）与模态 3（`3.xlsx` 父子门控本体）相较于纯底座 B2 在高缺失退化率与区间覆盖率上的净增益。”

---

## 七、核心参考文献与领域证据依据

1. **Schreurs, M., Piampiano, F., et al. & Verstrepen, K. J.** (2024). *Predicting and improving complex beer flavor through machine learning*. **Nature Communications**, 15, 2368.
2. **Bellut, K., & Arendt, E. K.** (2019). *Chance and challenge: Non-Saccharomyces yeasts in nonalcoholic and low alcohol beer brewing—A review*. **J. Am. Soc. Brew. Chem.**, 77(2), 77–91.
3. **Rettberg, N., Thörner, S., Labus, A. B., & Garbe, L. A.** (2022). *Status of non-alcoholic beer production and flavor stability*. **BrewingScience** / ASBC.
4. **Liu, H., Lafferty, J., & Wasserman, L.** (2009). *The Nonparanormal: Semiparametric Estimation of High Dimensional Undirected Graphs*. **JMLR**, 10, 2295–2328.
5. **Hollmann, N., et al.** (2025). *Accurate predictions on small data with a tabular foundation model (TabPFN v2)*. **Nature**, 637, 319–326; **Qu, J., et al.** (2025). *TabICL: A Tabular Foundation Model for In-Context Learning on Large Data*. (初赛已验证有效的小样本表格基础模型底座)
6. **Barber, R. F., Candès, E. J., Ramdas, A., & Tibshirani, R. J.** (2021). *Predictive inference with the jackknife+*. **Annals of Statistics**, 49(1), 486–507.
7. **Zaffran, M., Dieuleveut, A., Josse, J., & Romano, Y.** (2023). *Conformal prediction with missing values*. **ICML 2023** (PMLR 202:40578–40604).
8. **Romano, Y., Patterson, E., & Candès, E.** (2019). *Conformalized Quantile Regression*. **NeurIPS 2019**; **Romano, Y., Sesia, M., & Candès, E.** (2020). *Classification with Valid and Adaptive Coverage (APS)*. **NeurIPS 2020**.
9. **团队初赛结构化化学证据库**（`Mathorcup/TA/.../chemical_rules.json` 中经原文核读的 S1–S9、H1–H22、V2S1–V2S2，尤其无醇基酒单体干预 S9、麦汁味重组 H1、$\beta$-葡聚糖无醇酒体实验 V2S2 与纸板味单体阈值 H9）。
