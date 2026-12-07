# Q1 协议合规对照（Semifinal-Contract-v1.0）

> 依据：`团队并行开发_全局口径与接口锁定协议.md`
> 校验结论：协议 §3 全部常量与本数据**逐项吻合**（见 §0），无需修订协议。

---

## 0 协议常量校验（全部通过）

| 常量 | 协议值 | 实测 | 结论 |
|---|---|---|---|
| `LOG10_37` | 37 列 | 37 列，全在 231 字段内 | ✓ |
| `IDENTITY_33` | 33 列 | 33 列，全在 231 字段内 | ✓ |
| 两表交集 | 应为空 | 空集 | ✓ |
| 其余 161 列 | 161（含 5 派生） | 161 | ✓ |
| `LOD_GLOBAL_FLOOR` | −1.81781854，约 6807 处 | **恰好 6807 处** | ✓ |
| 缺陷并集 τ=1.0 | 56/250（22.4%） | **56/250** | ✓ |
| `LOW_NO_ALL_8` | 10,86,2,83,40,155,141,223 | 完全一致 | ✓ |
| `LOW_NO_BENCHMARK_BEER` | 223，overall=−0.141 | −0.141 | ✓ |
| 7.csv 全空列 | 3 列，750 NA | `palate_acetaldehyde / palate_acetate / palate_dentist`，750 | ✓ |
| 主键 `beer` | 1–250 | 严格 1–250 连续 | ✓ |

> 已固化为 `shared/contract_config.py`（逐字摘录）与 `shared/data_loader.py`（五条铁律落地）。

**一处需团队知悉的口径差**：协议称 155/141 为 3.3%/3.8% ABV，来源是 `8.xlsx/Beer Prices`；而 `1.csv` 的 `ethanol..v.v.` 还原为 **3.67%/4.07%**。二者差 0.3–0.4 个百分点。本实现以 `1.csv` 为准（可复算），报告中如引用 3.3/3.8 需注明来源。

---

## 1 与我此前自建版本的冲突与处置

| # | 项 | 协议口径 | 自建版本 | 状态 |
|---|---|---|---|---|
| 1 | 粗类内比较 | `C1_Pale_Crisp`（73 款，含 Blond/Hoppy/Pils/Lager/Saison/Brut） | 自建 {Blond, Pils/Lager}=42 | **已改** |
| 2 | 尺度台账 | 37 log10 原样 / 33 identity 做 `log10(max(x,0)+eps_j)`（折内 eps）/ 161 原表 | identity 全正才取 log10，其余原值 | **已改** |
| 3 | 感官维度 | Core-40 主报、Full-50 兼报、AF-30 对接初赛 | 全 50 维混报 | **已改**（shifts 用 231 化学维度，感官评测待改） |
| 4 | 缺陷口径 | 4.csv 感官 τ=1.0，并集 56/250 | 化学阈值（DMS 19 等） | **待改** |
| 5 | 随机种子 | `GLOBAL_SEED=2026` | 20261207 | **已改** |
| 6 | LOD 左删失 | 双掩码 M/C，C 覆盖 6807 处 | 未处理 | **已改**（loader 提供 M/C） |
| 7 | 9 大社区 | `louvain_communities_231.json` | 仅有初赛 24 组网络 | **已补**（从初赛 network_nodes 重建并落盘） |
| 8 | 交付文件命名 | 5 个指定 CSV + fig2/3/4 | 自定义命名 | **部分完成**（2/5） |
| 9 | 图规范 | 300 DPI PNG+**PDF**，配色 `#243B53/#17616B/#B45309/#B91C1C` | PNG+SVG，初赛调色板 | **待改** |
| 10 | SHAP 账本 | 必须交 `q1_shap_mediation.csv` | 曾判定 SHAP 不可靠而未做 | **待办**（见 §3） |
| 11 | Kaggle 外部验证 | 必须交 | 数据缺失 | **阻塞**（见 §4） |

---

## 2 已交付

### `outputs/q1/q1_chemical_shifts.csv`（交付件 2/5）

口径：Low/No 8 款 vs `C1_Pale_Crisp` 全醇 **73 款**（粗类共 81 款）。

| 指标 | 结果 |
|---|---|
| 显著偏移（\|g\|≥0.8 且 BH q<0.05） | **81 项**（降 74 / 升 7） |
| 置换检验 | 2000 次，种子 2026 |
| 强效应 | ethanol g=−5.07、ethyl_acetate −4.45、ethyl_octanoate −4.32、isoamyl_alcohol −3.80 |
| 9 社区 | **M4 g 中位 −2.57**（酯/硫），M9 −1.04，M6 −0.77；M3 仅 −0.15 |
| n=6 严苛灵敏度 | 全部主项方向不变，幅度普遍更大（ethanol −9.67、ethyl_acetate −6.67） |

**4 项掩蔽比值**：

| 比值 | g | 几何倍数 | BH q | 判读 |
|---|---|---|---|---|
| 高级醇/酯类（醇酯比） | **+2.84** | **3.99×** | **0.0011** | 失衡：酯损失 > 高级醇损失 |
| 残糖/乙醇 | +3.51 | 356× | 3.2e-6 | 残糖相对严重过剩 |
| 乙醛/乙酸酯类 | +0.53 | 1.70× | 0.171 | 不显著 |
| 乙醛/总酯 | −1.13 | 0.42× | 0.417 | 不显著 |

→ 乙醛相关的两个比值再次不显著，与既往结论一致：**"青苹果突出"缺乏比率证据，只能作待验证假说**。

### `outputs/q1/q1_style_matching.csv`（交付件 1/5）

8 款低/无醇的双路判别（`x_base_226` 与 `x_base_no_ethanol` 两版）：

| 版本 | 三法一致率 | 硬归位分布 |
|---|---|---|
| x_base_226 | 62% | C1_Pale_Crisp **8/8** |
| x_base_no_ethanol | **75%** | C1_Pale_Crisp 8/8 |

- 三项方法（多项 Logistic 后验、马氏距离、Top-5 近邻投票）在硬归位上**全部指向 C1_Pale_Crisp**，支持协议 §3 把 Low/No 归入该基底粗类的决定；
- 不一致集中在 Beer #10（最近 C2_Wheat）、#86（C6_Fruitbeer）、#223（C3_Amber_Dark）；
- **剔除乙醇后一致率由 62% 升到 75%**，是"乙醇污染相似度度量"的直接证据。

### `shared/louvain_communities_231.json`

从初赛 Q2 `network_nodes.csv` 重建：**9 个非孤立社区 + 15 个孤立节点**，231 字段全覆盖，供 Q2 直接复用。

---

## 3 已交付：`q1_shap_mediation.csv`（交付件 3/5）

协议要求"逐化合物/逐社区 SHAP 失分账本 + 3-路径 Bootstrap 直接/间接效应"。

**方法调整（相对常见做法）**：不使用 LightGBM/XGBoost。树模型分段常数，无法外推到低/无醇所在的乙醇区间（两组 0/8 重叠），且 SHAP 工作在个体层而个体层秩相关仅 0.14。改用**线性代理的闭式 Shapley 值**：

```
φ_j = w_j · (x_j − E[x_j])        # 精确、无采样误差
```

模型只在 `C1_Pale_Crisp` 全醇对照 **73 款**上拟合（`model_scope=C1_Pale_Crisp_full_alcohol_only`），对 8 款低/无醇计算 SHAP，按 9 大社区汇总。

### 3.1 覆盖目标

| 来源 | 目标数 | 维度 |
|---|---|---|
| `4.csv` | 10 | faults_6（dms/diacetyl/X4vg/t2n/stale_hops/metallic）+ body + aftertaste + overall + A_esters_all |
| `7.csv` | 12 | palate: diacetyl / stale / estery / aftertaste / alcohol / metallic；aroma: diacetyl / stale / estery / solvent / cardboard / cabbage |

### 3.2 关键诚实性标志：`model_agreement`

表内每行都带 `model_agreement`（模型预测落差方向是否与实测一致）与 `gap_abs_error`。

> **22 个目标中只有 11 个方向一致（50%）** —— 这是线性代理外推到无重叠区必然的结果，必须原样披露。

**方向一致、可用的 11 个**：`body`(−0.913 vs −1.103)、`aftertaste`(−0.985 vs −1.615)、`overall`(−0.768 vs −0.961)、`A_esters_all`、`X4vg`、`t2n`、`aroma_estery`、`aroma_cardboard`、`aroma_cabbage`、`aroma_stale`、`palate_metallic`。

**方向相反、不可解读的 11 个**：`dms`、`diacetyl`、`metallic`、`stale_hops`、`palate_diacetyl`、`palate_stale`、`palate_estery`、`palate_aftertaste`、`palate_alcohol`、`aroma_diacetyl`、`aroma_solvent`。

→ 论文报告 SHAP 账本时必须只引用方向一致的子集，其余仅作"模型未能复现"的记录。

### 3.3 乙醇口径

乙醇是分组定义变量，其 SHAP 贡献属同义反复。表内同时给出：

- `rank`：含乙醇的排序
- `rank_ex_ethanol` + `shap_share_pct_ex_ethanol`：**剔除乙醇后**的排序与占比

剔除乙醇后各维度首位转变为例：

| 目标 | 含乙醇首位 | 去乙醇首位 |
|---|---|---|
| body | ethanol | **isoamyl_alcohol** |
| aftertaste | ethanol | **isoamyl_alcohol** |
| overall | ethanol | **ethyl_acetate** |
| A_esters_all | ethanol | ester\<s\>_sum |
| palate_alcohol | ethanol | ethyl_acetate |
| metallic | ethanol | isoamyl_alcohol |

去乙醇后首位集中于**酯类与高级醇**，与协议要求的"酯类路径"一致。

### 3.4 社区层贡献（方向一致的 4 个核心维度）

| 目标 | 首位社区 | 占比 | pred_gap | obs_gap |
|---|---|---|---|---|
| body | M4 | 55.8% | −0.913 | −1.103 |
| aftertaste | M4 | 48.7% | −0.985 | −1.615 |
| overall | M4 | 44.9% | −0.768 | −0.961 |
| A_esters_all | M4 | 49.5% | −0.826 | −0.667 |

**M4（酯/硫社区）在全部核心维度上占主导（45–56%）**，与 `q1_chemical_shifts.csv` 中 M4 的 g 中位 −2.57 相互印证。

### 3.5 3 路径 Bootstrap 中介（product-of-coefficients，2000 次）

| 路径 | 中介变量 M | 结果 Y | a | b | 间接 | 直接 | 总 | 中介比例 [95% CI] |
|---|---|---|---|---|---|---|---|---|
| 酯类 | Σ酯类浓度 | aftertaste | −7.13 | +0.030 | −0.215 | −1.400 | −1.615 | 13.3% [−3.1%, 39.5%] |
| **醇-甘油** | Σ高级醇+甘油 | **body** | −0.537 | +0.955 | −0.512 | −0.591 | −1.103 | **46.4% [20.9%, 105.2%]** |
| 糖酸（糖） | 残糖 GFS | sweetness | +1.306 | +0.120 | +0.156 | +0.352 | +0.509 | 30.8% [−35.2%, 115.1%] |
| 糖酸（酸） | 总酸 | acidity | −0.340 | +0.492 | −0.167 | −0.127 | −0.294 | 56.9% [−14.9%, 142.4%] |

**唯一 CI 不含 0 的是"醇-甘油 → body"（46.4%）**。

> **方法学注意**：本设计的暴露变量（低/无醇）在化学空间与对照近乎完全可分，导致中介分解不稳定——醇-甘油路径的 CI 上界达到 105%，超过 100% 即为此症状。因此中介结果只能作**方向性证据**，不能作精确比例。

---

## 3bis 待办：`q1_kaggle_external_validation.csv`（交付件 4/5）

**团队决定：跳过 Kaggle 直取**（匿名下载 404，需账号 token）。

已查证该数据集性质：`beer_data_set.csv` 是 RateBeer 评论聚合，**不含任何化合物测量**，只有 11 个词频化口感维度 + 风格/ABV/评分。因此它**无法**用于化合物层验证或模型验证，只能在独立数据侧做"低醇啤酒是否系统性口感偏低"的**方向性印证**。

若后续需要补齐，需提供 Kaggle API key，或接受"内部 Top-25%/Bottom-25% 外部式验证"替代方案并在论文声明。

---
## 5 待办：`q1_counterfactual_recipes.csv`（交付件 5/5）

协议点名 `Beer #2 / #40 / #86`，与 `Beer #223` 标杆对比，附 **L1/L2/L3 证据等级** 与 **五大工序调控表**。

现有 `q1_diag/outputs/stage3_recipe.csv` 只做了 Beer #2 且未含证据等级与工序分类。改造点：

| 项 | 现状 | 需补 |
|---|---|---|
| 样本数 | 1 款（Beer 2） | 3 款（#2/#40/#86） |
| 标杆对比 | 无 | vs Beer #223（0.00% ABV，overall −0.141） |
| 证据等级 | 无 | L1（单因素干预）/L2（嗅辨或组合）/L3（观测描述） |
| 工序归类 | 按通路 | 五大工序：原料、糖化、发酵、后处理、包装 |

工作量约半天。

---

## 6 待办：图（fig2/fig3/fig4）

| 项 | 协议要求 | 现状 |
|---|---|---|
| 命名 | `fig2_q1_matching_volcano`、`fig3_q1_shap_mediation_kaggle`、`fig4_q1_counterfactual_radar` | 现有 fig1–fig8 自定义命名 |
| 格式 | 300 DPI **PNG + PDF** | PNG + SVG（LaTeX 版部分未编译成功） |
| 配色 | `#243B53` / `#17616B` / `#B45309` / `#B91C1C` | 初赛调色板 |
| 类型 | 火山图 / SHAP-中介+Kaggle / 反事实雷达图 | 森林图 / 散点 / 堆叠条 |

图需等交付件 3–5 定稿后再出，否则内容会变。LaTeX 编译链已打通（fig1/2/5/6/7 通过），剩余 3 张的 groupplot 问题已知原因，可一并解决。

---

## 7 结论

- 协议常量 **100% 校验通过**，共享层已落地（`shared/`）。
- 5 个交付件中 **2 个已完成**（shifts、style_matching），3 个待办/阻塞。
- 已修正 6 处实质口径冲突（粗类、尺度、感官集、种子、LOD、社区）。
- 剩余工作量估计：SHAP 账本 0.5 天 + 反事实配方 0.5 天 + 图 0.5 天；Kaggle 依联网决定。
