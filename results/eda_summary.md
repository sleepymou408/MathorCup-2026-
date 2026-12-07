# 2026 MathorCup 大数据挑战赛（赛道 A 复赛）附件 1–8 量化 EDA 与跨表映射备查台账

- **证据状态**：已核验（Python 逐表只读实算与跨表交叉验证，2026-12-07）
- **原始数据路径**：`赛题/附件/`（全程只读，严禁修改）

---

## 1. 附件 1–8 全局基础画像总表

| 附件 | Sheet / 结构 | 精确维度（数据行×列） | 唯一可靠主键 | 时间跨度字段 | 缺失格数（总体缺失率） | 核心内容与字段归类 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`1.csv`** | 单表 UTF-8 | `250 × 234` | `beer` (`1..250`)；`beer_id` (`250` 唯一) | 无（横截面） | `73 / 58,500` (`0.125%`)，仅 9 列含 NA | 3 元数据 (`beer`, `beer_id`, `tasting_category_fine`) + 226 实测化学/理化指标 + 5 计算汇总属性 (`kcalperc`, `esters_sum`, `aroma_hops_sum`, `acids_sum`, `sulfur_sum`) |
| **`2.csv`** | 单表 UTF-8 | `231 × 232` | 第 0 列 `chemical_name` (`231` 唯一) | 无 | `0` (`0.00%`) | 231 个化学特征之间的成对完整观测 **Spearman 秩相关方阵**（实算复现最大误差 `6.66e-16`；PDF 写 Pearson 系笔误） |
| **`3.xlsx`** | 13 Sheets (`beer_1..12` + `summary`) | 单卡 `101×33`；`summary` `12×52` | 无样本主键（空白盲品卡模板） | `Date` 字段为空 | 模板得分缓存全为 `0` | 专业品评小组空白电子评分卡：揭示 **26 个 `0–6` 独立离散刻度项 + 24 个父节点门控复选框子项**（`=IF(ISBLANK(checkbox), 0, Parent_Score)`） |
| **`4.csv`** | 单表 UTF-8 | `250 × 53` | `beer` (`1..250`)；**禁选 `beer_id`**（截断仅 96 唯一） | 无（横截面） | `0` (`0.00%`) | 3 元数据 + **50 维专业品评小组感官评分**（品评员个体 Z-score 标准化后跨员取均值，各列均值 `[-0.049, +0.063]`，标准差 `[0.370, 0.859]`） |
| **`5.csv`** | 单表 UTF-8 | `50 × 51` | 第 0 列感官名 (`50` 唯一) | 无 | `0` (`0.00%`) | `4.csv` 50 个专家感官属性间的 **Spearman 秩相关方阵**（最大误差 `5.55e-16`；注意第 46–48 项 `co2/aftertaste/body` 与 `4.csv` 列顺序不同） |
| **`6.csv`** | 单表 UTF-8 | **`44 × 51`**（非 PDF 写的 46×50） | 第 0 列化学名 (`44` 唯一) | 无 | `0` (`0.00%`) | 44 个核心校准化学/理化指标（行）× 50 个专家感官属性（列）的交叉 **Spearman 秩相关矩阵**（最大误差 `5.55e-16`；表头含内嵌 `\r\n` 占 2 物理行） |
| **`7.csv`** | 单表 UTF-8 | `250 × 189`（非 PDF 写的 187 感官列） | `beer` (`1..250`)；**禁选 `beer_id`**（截断仅 96 唯一） | 无（横截面） | `750 / 47,250` (`1.587%`)，仅 3 列 100% 全 NA | 3 元数据 + **186 维 RateBeer 论坛评论感官词频 Z-score**（`aroma_`/`palate_`/`taste_` × 62 词根；`palate_acetaldehyde`, `palate_acetate`, `palate_dentist` 全 NA，其余 183 列 0 缺失） |
| **`8.xlsx`** | 7 Sheets（含空白 `Sheet2`） | 见下节明细 | `beer` / `field_name_R` / `R_name` | 无（工作簿创建于 `2024-01-02`） | 按 Sheet 异构 | 综合参考主数据：感官阈值/来源字典、感官字段映射、70 列未取对数校准化学浓度、啤酒粗分类/ABV/渠道价格、官方基准 GBM MDI 与 SHAP 值 |

### `8.xlsx` 各 Sheet 明细
1. **`Sensory thresholds` (`261 × 11`)**：主键 `field_name_R`（涵盖 `1.csv` 全部 231 列 + 30 个内标/未入模物质），提供 `chemical_name`、`origin_paper`（`Hops` 90, `Yeast` 82, `Spices` 28, `Malt` 24, `Others` 22, `Wild flora` 6, `Internal standard solution` 5）、物理 `unit`（77 项）、`aging`（26 项）、`threshold_mean` 与 `threshold_median`（43 项核心风味物质嗅觉/味觉阈值）。
2. **`Sensory names` (`101 × 8`)**：`Trained panel` 50 行（映射 `4.csv` 的 `R_name` 到 `5.csv/6.csv` 的 `CleanName_PanelFeedback`，划分 `DataType`: `numeric` 26 / `categorical` 24，`Category_Paper`: `Aroma` 15, `Taste` 30, `Palate` 4, `Overall` 1）+ `Ratebeer` 51 行（含 44 项 `7.csv` 论坛属性与专家属性的跨模态语义对应）。
3. **`Calibrated chemical dataset` (`250 × 73`)**：主键 `beer` (`1..250`)，70 列已定量校准化合物与常规理化指标的**原始线性物理量纲数据**（缺失 69 格 = `0.38%`）。
4. **`Beer Prices` (`250 × 11`)**：主键 `beer`（按 `1..250` **升序排列**，与 `1.csv` 首行 `beer=10` 顺序不同！），含 `beer_id`、`tasting_category`（22 类粗标签，0 缺失）、标称 `ABV`（`0.0%~12.0%`，0 缺失）及 7 家零售渠道价格（缺失 `36.55%`）。
5. **`GBM importance MDI` (`231 × 2`) & `GBM SHAP Values` (`500 × 236`)**：原数据集作者针对消费者总体评分训练的参考 GBM 模型特征重要性（Top 5: `ethyl_acetate` 0.222, `ethanol..v.v.` 0.067, `ethyl_octanoate` 0.054, `ethyl.phenylacetate` 0.046, `lactic_acid.mg.L.` 0.044）与 250 款样本的 231 维 SHAP 值（后 250 行 `concentration` 与 `1.csv` 恒等）。

---

## 2. 六大关键实证发现与防踩坑红线

### 2.1 “226 vs 250”口径澄清
- 全数据集所有样本表严格包含 **250 款唯一商用啤酒**（`beer ∈ {1..250}`，0 重复行）。
- `1.csv` 共 231 列化学指标 = **226 个单独测量的化学/理化特性** + **5 个计算汇总属性**（PDF 第 1 页“226 种不同啤酒的化学特性”系英文 *"226 chemical properties of 250 beers"* 翻译错位）。

### 2.2 `1.csv` 三大尺度区块分裂与 LOD 检测下限填充规则（核心预处理依据）
经与 `8.xlsx [Calibrated chemical dataset]` 逐格数学比对（误差 $< 2.92 \times 10^{-9}$），对数变换底数 **100% 确证为 $\log_{10}$**，但 231 列实际分裂为三大机制：
1. **机制 I（41 列 = 前 36 列靶向校准化学/理化 `[3..38]` + 第 `[39]` 列 `kcalperc` + 最后 4 列 `*_sum` `[230..233]`）**：
   - **全部处于 $\log_{10}$ 尺度**——**包括 PDF 声称“保留原始量纲”的 `ethanol..v.v.`、`color.EBC.`、`bitterness`、`pH`、`CO2.PSI.` 实际也全部取了 $\log_{10}$**！
   - 未检出零值（`Calibrated` 中 `x=0`）严格按**列特异半最小正检出值**填补：$y_{\text{LOD},j} = \log_{10}(\min_{i:x_{ij}>0} x_{ij} / 2) = y_{(2),j} - \log_{10}(2)$。
2. **机制 II（33 列 GC×GC-MS 校准化合物，位于 `[40..229]` 内）**：
   - **在 `1.csv` 中未做对数变换，保留原始线性浓度（`mg/L`）**，跨度 $5.5 \times 10^{-9} \sim 12596.43$，极端右偏！
   - **33 列完整名单**：`['X2.3.butanedione', 'X3.methylbutanal', 'ethyl.isobutyrate', 'X2.methyltetrahydrofuran.3.one', 'ethyl.butyrate', 'methylpyrazine', 'furfural', 'X3Z.hexenol', 'n.hexanol', 'styrene', 'amyl.acetate', 'benzaldehyde', 'X5.methylfurfural', 'hexyl.acetate', 'benzyl.alcohol', 'phenylacetaldehyde', 'X.E..beta.ocimene', 'linalool', 'X.E..2.nonenal', 'diethyl.succinate', 'X1.alpha.terpineol', 'ethyl.nicotinate', 'citronellol', 'geraniol', 'X.E.E..2.4.decadienal', 'eugenol', 'gamma.nonalactone', 'X.E..beta.damascenone', 'E.caryophyllene', 'alpha.humulene', 'Z.nerolidol', 'ethyl.pentanoate', 'X2.ethyl.3.methylpyrazine']`。
   - **清洗规则**：建模前必须将这 33 列统一执行 $\log_{10}$ 变换（若有零值按同口径 $\log_{10}(\min_{x>0} x / 2)$ 处理），消除 4 个数量级的尺度扭曲。
3. **机制 III（157 列未校准半定量 GC×GC-MS 峰面积列，位于 `[40..229]` 其余列）**：
   - **处于 $\log_{10}(\text{相对峰面积})$ 尺度**（检出值 `3.38 ~ 10.6`），未检出零值（共 142 列 `6,807` 格，占 `17.34%`）统一填补全局常数 **`-1.81781854`**，呈零膨胀双峰分布。

### 2.3 五个汇总属性的物理重构公式（已实算验证 $R^2 > 0.9986$）
- `aroma_hops_sum`, `esters_sum`, `acids_sum`, `sulfur_sum` 均为对应类别校准化合物**气味活度值之和的对数** $\log_{10}(\sum_k C_k / \text{Threshold}_{\text{median},k})$（$R^2 \in [0.999985, 1.000000]$）。
- `kcalperc` 为标准啤酒 Atwater 热量公式对数：$\log_{10}(5.50 \cdot C_{\text{ethanol}} + 0.40 \cdot (C_{\text{unfermentables}} + C_{\text{GFS}} + C_{\text{protein}}))$（$R^2 = 0.99864$）。

### 2.4 `1.csv` 缺失值明细（仅 9 列共 73 格）
- `amyl.acetate` (27), `aroma_hops_sum` (13), `methylpyrazine` (12), `X2.3.butanedione` (9), `X3.methylbutanal` (7), `ethyl.nicotinate` (2), `ethyl.isobutyrate` (1), `furfural` (1), `phenylacetaldehyde` (1)。

### 2.5 跨表关联与编码修复红线
1. **样本合并唯一主键**：强制使用整型列 `beer` (`1..250`) 显式 `merge`（严禁用 `4.csv/7.csv` 科学计数法截断的 `beer_id`，严禁对 `8.xlsx [Beer Prices]` 按行号硬拼）。
2. **化学特征名跨表对齐（`1.csv` $\leftrightarrow$ `2.csv` / `6.csv`）**：通过 `8.xlsx [Sensory thresholds]` 的 `field_name_R <-> chemical_name` 映射，并对 `chemical_name` 中 19 个 CP1252 误读的希腊字母（`Î±/Î²`）执行 `.encode('cp1252').decode('utf-8')` 修复后，231/231 与 44/44 精确 100% 匹配。
3. **感官特征名跨表对齐（`4.csv` $\leftrightarrow$ `5.csv` / `6.csv` / `3.xlsx`）**：通过 `8.xlsx [Sensory names]` 的 `R_name <-> CleanName_PanelFeedback`（统一 `\r\n` 换行符）映射，50/50 精确匹配；严禁在 `4.csv` 与 `5.csv/6.csv` 之间按列位置硬对齐（倒数第 2–4 列顺序不同）。

### 2.6 问题 1 与问题 2 关键标签结构核实
- **问题 1 `tasting_category` 双射退化**：`8.xlsx [Beer Prices]` 的 `tasting_category`（22 类）与 `tasting_category_fine`（22 类）是 **100% 一一双射**。`Low/No alcohol` 仅 **8 款**（`beer ∈ {2, 10, 40, 83, 86, 141, 155, 223}`，其中 6 款无醇/微醇标称 ABV `0.00%~1.10%`、2 款低醇标称 ABV `3.30%, 3.80%`），其 `tasting_category` 取值本身即为 `'low_no alcohol'`，在其余 21 个粗类中均为 0 款。
- **问题 1 乙醛字段跨表分布**：`4.csv` 无乙醛感官列（`3.xlsx` 单表第 45 行 `Acetaldehyde` 未接入 `summary`），须联动 `1.csv['acetaldehyde']` 与 `7.csv`（`aroma_acetaldehyde`, `taste_acetaldehyde`, `aroma_apple`, `taste_apple`）。
- **问题 2 感官维度与 5 项缺陷**：`4.csv` 共 50 维；`8.xlsx [Sensory names]` 中 `Aroma (15) + Taste (30) = 45` 维扣除第③问单独预测的 **5 项缺陷（`dms, diacetyl, X4vg, t2n, stale_hops`）恰好为 40 维**（另含 `Palate` 4 维 + `Overall` 1 维）。`Stale hops` 无单一化合物列，`trans-2-nonenal` (`X.E..2.nonenal`) 无文献化学阈值，故第③问缺陷超阈值主标签应建立在 `4.csv` 5 项专家感官缺陷列上，并辅以 `DMS`、`X2.3.butanedione`、`X4VG` 的化学 OAV 交叉验证。
