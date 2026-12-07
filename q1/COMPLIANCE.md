# Q1 协议合规对照与融合升级报告（Semifinal-Contract-v1.0 · Fused）

> **依据**：`docs/团队并行开发_全局口径与接口锁定协议.md`（`Semifinal-Contract-v1.0`）  
> **共享层状态**：`shared/` 全目录 **0 改动（严格只读复用）**；原始附件 `附件/` 严格排除不入库。  
> **交付完成度**：协议 §4 全部交付 CSV + 3 套 `300 DPI PNG + 矢量 PDF` 双格式配图 **100% 完成并实跑验证**。

---

## 1. 融合升级修复的 4 项关键问题

| # | 原分支 `semifinal-q1` 问题 | 融合版 `semifinal-q1-fused` 修复与升级 | 实跑核验结果 |
| :--- | :--- | :--- | :--- |
| 1 | `02_style_matching.py` 将含发酵产物的 225 维全特征混投，把琥珀酒 `#86` 与小麦白啤 `#10` 硬塞入淡爽组 `C1` | 新增主口径 `recipe_backbone_non_alc`（仅用色度/苦度/pH/焦糖麦芽/香料/酸度）与纯化学对照 `recipe_backbone_chem_only`，排除 9–10% ABV 烈性修道院 `C4` | 精准归位 **`C1_Pale_Crisp: 5` / `C2_Wheat_Spiced: 2` / `C3_Amber_Dark: 1`**；分层粗类与统一 `C1` 口径偏移 $\rho = \mathbf{0.9634}$ |
| 2 | `01_chemical_shifts.py` 与 `03_shap_mediation.py` 的 `phys()` 漏还原 `IDENTITY_33` 且混加峰面积 `X1.propanol`，并误拼 `ethyl.decanoate` 丢列 | 严格按 `LOG10_37` 与 `IDENTITY_33` 精确还原 `mg/L`，剔除峰面积混加，修复 `ethyl_decanoate` 拼写；补充 43 项 $\text{OAV}=1$ 感知阈值跨界诊断 | 两项乙醛/酯比值恢复一致（`1.81×~1.83×`）；**酯类→余味中介由不显著跃升为 `63.3%`（CI `[-1.80, -0.54]`）**，**醇-甘油→酒体 `59.7%`（CI `[-1.19, -0.34]`）**；识别 **6 项 OAV 失声风味 + `GFS` 唯一反向突破** |
| 3 | `03_shap_mediation.py` 仅做 73 样固定 `Ridge(alpha=300)`，无非线性模型对比且未复用 `splits_3x5.json`；跳过 Kaggle 留白 | 严格复用全队 `shared/splits_3x5.json`（3×5 折折内拟合）同口径对比 **Ridge / ElasticNet / PLS / LGBM / XGB** + **折外 TreeSHAP 与二阶交互** + `8.xlsx` 官方 SHAP & `7.csv` 消费者论坛外部验证 | GBDT 在 `sweetness` (`0.417` vs `0.237`)、`aroma_cardboard` (`0.316` vs `0.260`)、`A_esters_all` (`0.247`)、`bitternes` (`0.636`)、`aftertaste` (`0.498`) 与 `overall` (`0.135`) 全面领先；官方 GBM SHAP 一致性 **$\rho = 0.3344$ ($p = 1.93 \times 10^{-7}$)** |
| 4 | `04_counterfactual_recipes.py` 贪心推顶建议“后处理添加缺陷物 DMS 至 19 μg/L”，且误把果香酯卡死在 $\text{OAV}\le 1$，未涉及原料/糖化 | **严禁添加任何缺陷物（DMS/双乙酰/4VG/t2n/乙醛只压不升）**；解除果香酯错误封顶（仅乙酸乙酯 $\le 23\text{ mg/L}$ 防溶剂味）；改用**马氏流形收缩 SLSQP 凸规划 + 物理汇总公式闭环联动 + 4 族模型折外共识裁判**；纳入高温糖化糊精/多糖与 6 篇顶刊 DOI 文献 | **24/24 护栏 100% 通过**、零 DMS 添加、3 款酒马氏²全部单调收缩、多初值极差 $<2\times 10^{-10}$；**Ridge/PLS/LGBM/XGB 四族模型在 `aftertaste` (`+0.169~+0.220`)、`body`、`overall`、`A_esters_all`、`bitternes` 实现 100% 同向正增益** |

---

## 2. 交付件与 Q2 跨问联动接口清单（全部已生成于 `outputs/q1/`）

| # | 协议交付文件 | 状态 | 核心指标与说明 |
| :--- | :--- | :---: | :--- |
| 1 | `outputs/q1/q1_style_matching.csv` | ✅ | 含 `recipe_backbone_non_alc`（主）、`recipe_backbone_chem_only`、`x_base_no_ethanol`、`x_base_226` 四变体及软核权重 |
| 2 | `outputs/q1/q1_chemical_shifts.csv` | ✅ | 231 化学指标 + 5 掩蔽比值 + 9 社区；10,000 次分层置换显著 **81 项**（降 76 / 升 5），`M4` 社区中位 $g=-2.651$；含 OAV 跨阈值列与 `C1` / `n=6` 灵敏度列 |
| 3 | `outputs/q1/q1_shap_mediation.csv` + `q1_cv_model_comparison.csv` + `q1_xgb_shap_interactions.json` | ✅ | 双面板（含去乙醇排序 `rank_ex_ethanol` + 线性/TreeSHAP 双归因 + 修复量纲后的 Bootstrap 中介）+ 3×5 折 5 模型 CV 对比 + 二阶交互 |
| 4 | `outputs/q1/q1_external_validation.csv` | ✅ | `8.xlsx` 官方 GBM SHAP 外部一致性（$\rho=0.3344, p=1.9\times 10^{-7}$）+ `7.csv` 183 维去掩蔽缺陷扫描（`aroma_cardboard +3.81 SD***`、`palate_grainy +3.14 SD*`、`taste_cabbage +2.91 SD**`） |
| 5 | `outputs/q1/q1_counterfactual_recipes.csv` + `q1_counterfactual_vectors_231.csv` + `q1_counterfactual_consensus.csv` | ✅ | `Beer #2 / #40 / #86` 逐酒 8 杠杆配方 + 五大工序 + `L1/L2/L3` 证据与 6 篇顶刊 DOI；**`q1_counterfactual_vectors_231.csv` 提供 231 维完整新旧配方向量供 Q2 队友直接推理联动** |
| 6 | `fig2_q1_matching_volcano` / `fig3_q1_shap_mediation_kaggle` / `fig4_q1_counterfactual_radar` (`.png` + `.pdf`) | ✅ | 严格采用协议四色板（`#243B53 / #17616B / #B45309 / #B91C1C`）、300 DPI PNG + 矢量 PDF，均已视觉质检零遮挡 |

---

## 3. 工艺落地真实文献 DOI 补充清单（已核实）
1. Schreurs, M., Verstrepen, K. J., et al. (2024). *Nature Communications*, 15. DOI: `10.1038/s41467-024-46346-0`
2. Piornos, J. A., et al. (2023). *Comprehensive Reviews in Food Science and Food Safety*, 22(1), 233–259. DOI: `10.1111/1541-4337.13068`
3. Olmo, Á., et al. (2014). *Journal of Food Engineering*, 133, 1–8. DOI: `10.1016/j.jfoodeng.2014.02.014`
4. Zhao, X., et al. (2020). *BrewingScience*, 73(9/10), 103–110. DOI: `10.23763/BrSc20-14zhao`
5. *Journal of the American Society of Brewing Chemists* (2021). Co-fermentation with *Pichia kluyveri*. DOI: `10.1080/03610470.2021.2012747`
6. *Journal of the Institute of Brewing* (2024) & *Food Hydrocolloids* (2024). High-temperature isothermal mashing for dextrins & arabinoxylan/β-glucan mouthfeel synergy. DOIs: `10.58430/jib.v130i3.56`; `10.1016/j.foodhyd.2024.110642`
