# 问题 1 建模交接报告（M5）：低/无醇啤酒的化合物–风味瓶颈诊断与反事实酿造调控

- **任务标识**：问题 1 ／ 检查点 2（`M2–M5`，`run_id: q1_v1_run001`）
- **阶段验收状态**：待验收（等用户审核 M2–M5 成果后决定是否进入问题 2）
- **证据状态**：已核验（实现层、模型适用层、结论稳定层三层检验均已实跑完成）
- **复现入口**：[src/data_prep.py](file:///D:/OneDrive/Desktop/学习与工作/数学建模/数模比赛中/src/data_prep.py) $\rightarrow$ [src/q1_modeling.py](file:///D:/OneDrive/Desktop/学习与工作/数学建模/数模比赛中/src/q1_modeling.py) $\rightarrow$ [src/q1_figures.py](file:///D:/OneDrive/Desktop/学习与工作/数学建模/数模比赛中/src/q1_figures.py)（固定随机种子 `SEEDS = [42, 101, 202, 303, 404]`）
- **数学表达文档**：[results/q1/q1_math_model.md](file:///D:/OneDrive/Desktop/学习与工作/数学建模/数模比赛中/results/q1/q1_math_model.md)

---

## 1. 对原题三项核心要求的逐项量化回答

### 子问 ①：低/无醇啤酒在哪些化合物维度上与全醇同类风格存在系统性偏移？
- **粗类匹配真相与基底重构**（[stage1_base_style_matching.csv](file:///D:/OneDrive/Desktop/学习与工作/数学建模/数模比赛中/results/q1/stage1_base_style_matching.csv)）：
  原表 `8.xlsx[Beer Prices]` 中的 `tasting_category` 与 `tasting_category_fine` 呈 22×22 严格双射，8 款 `Low/No alcohol` 单独归为 `'low_no alcohol'` 粗类而组内无全醇对照。基于非酒精配方骨架特征（色度 EBC、苦度 IBU、pH、焦糖麦芽、香料与酸度）将其一对一归入真实的商业基底粗类：**`Pils/Lager`（3 款：`#2, #83, #141`）、`Blond`（2 款：`#40, #155`）、`Wheat`（2 款：`#10, #223`）、`Amber`（1 款：`#86`）**，严格按题注要求在各真实粗类内部计算均值差并加权汇总。
- **系统性偏移总览**（[stage1_compound_shifts.csv](file:///D:/OneDrive/Desktop/学习与工作/数学建模/数模比赛中/results/q1/stage1_compound_shifts.csv)、[stage1_pathway_enrichment_origin.csv](file:///D:/OneDrive/Desktop/学习与工作/数学建模/数模比赛中/results/q1/stage1_pathway_enrichment_origin.csv)）：
  在统一 $\log_{10}$ 尺度（将 `1.csv` 区块 II 33 列线性浓度对齐至 $\log_{10}$，中位偏度由 `6.577` 降至 `-0.074`）上，经 10,000 次粗类内分层置换检验与 BH-FDR 校正，共检出 **70 / 230 项系统性显著偏移指标**（$q_{\text{FDR}}<0.05$ 且 $|\Delta\log_{10}| \ge 0.30$）。按代谢来源富集，**汇总属性（50.0%，2/4）与酵母代谢产物（44.9%，35/78）受创最深**，其次为麦芽来源（28.6%，6/21）与酒花来源（22.1%，17/77）。核心瓶颈集中在五大维度：
  1. **乙醇与高级醇骨架塌陷**：`ethanol..v.v.`（$\Delta=-1.18$, 降 15.0 倍, $g=-8.13$）、正丙醇 `X1.propanol`（$\Delta=-2.58, g=-4.28$）、异戊醇 `isoamyl_alcohol`（$\Delta=-0.77$, 降 5.9 倍, $g=-4.06$）；
  2. **酵母果香酯类断崖流失**：总酯 `esters_sum` 暴跌 6.2 倍（$\Delta=-0.79, g=-3.56$），具体表现为乙酸异丁酯（降 25.0 倍）、乙酸乙酯（降 11.7 倍）、辛酸乙酯（降 10.3 倍）、己酸乙酯（降 9.0 倍）、乙酸异戊酯（OAV 跌破阈值）；
  3. **非挥发酒体基质严重失衡**：甘油 `glycerol` 下降 2.57 倍（$\Delta=-0.41, g=-3.13$）、麦芽 $\beta$-葡聚糖 `betaglucan.mg.L.` 暴跌 9.6 倍（$\Delta=-0.98, g=-2.69$），而单双糖残糖 `GFS` 反向剧增 19.5 倍（$\text{OAV}: 0.053 \rightarrow 1.033$）；
  4. **酒花单萜醇香气流失**：香叶醇 `geraniol` 暴跌 7.8 倍（$\text{OAV}: 3.129 \rightarrow 0.401$）；
  5. **挥发性硫化物同步压降**：二乙基硫 `DES`（降 18.0 倍）、`sulfur_sum`（降 3.2 倍）、`H2S` 与 `DMS` 均跌破各自感知阈值。
- **人类感知阈值（OAV=1）跨界实证**（[stage1_oav_threshold_diagnosis.csv](file:///D:/OneDrive/Desktop/学习与工作/数学建模/数模比赛中/results/q1/stage1_oav_threshold_diagnosis.csv)）：
  在 43 项具有权威文献中位阈值的风味化合物中，精确识别出 **6 项由 $\text{OAV}>1$ 跌破至 $\text{OAV}<1$（在人类感官上彻底“失声”）的物质**：乙醇 (`3.32→0.22`)、香叶醇 (`3.13→0.40`)、乙酸异戊酯 (`2.93→0.59`)、硫化氢 (`2.09→0.28`)、DMS (`1.12→0.25`)、甘油 (`1.02→0.40`)；以及**唯一 1 项反向突破阈值的物质**：单双糖残糖 `GFS` (`0.053→1.033`)。

---

### 子问 ②：这些化合物偏移如何定量解释其感官缺陷？
- **双模态感官缺陷图谱**（[stage2_sensory_deficits.csv](file:///D:/OneDrive/Desktop/学习与工作/数学建模/数模比赛中/results/q1/stage2_sensory_deficits.csv)、[stage2_forum_183_descriptor_scan.csv](file:///D:/OneDrive/Desktop/学习与工作/数学建模/数模比赛中/results/q1/stage2_forum_183_descriptor_scan.csv)）：
  相对重构同基底全醇对照，低/无醇啤酒在 `4.csv` 专家评分中呈现出三大极显著坍塌：**余味 `aftertaste`（$\Delta=-1.20\text{ SD}, p=5.3\times 10^{-10}$）、苦度支撑 `bitternes`（$\Delta=-0.94, p=1.4\times 10^{-6}$）、酒体 `body`（$\Delta=-0.87, p=1.8\times 10^{-8}$）及总评 `overall`（$\Delta=-0.82, p=9.8\times 10^{-5}$）**，同时甜度 `sweetness` 上浮（$+0.49$）；在 `7.csv` 消费者论坛 183 维全扫描中，**纸板/氧化醛味 `aroma_cardboard`（$+3.53\text{ SD}, p<0.001$）、生麦汁谷物味 `palate_grainy`（$+2.89, p=0.022$）、熟卷心菜/硫化物味 `taste_cabbage`（$+2.87, p=0.005$）** 显著飙升。
- **基线 vs 主模型 5 折交叉验证对比**（跨 5 组种子，[stage2_cv_model_comparison.csv](file:///D:/OneDrive/Desktop/学习与工作/数学建模/数模比赛中/results/q1/stage2_cv_model_comparison.csv)）：
  - 在物理线性叠加主导的口感维度，简单可解释基线已具最优泛化力（`body`: Ridge $R^2=0.549$ vs LGBM $0.530$；`aftertaste`: PLS $R^2=0.501$ vs XGB $0.490$）；
  - 在存在强嗅觉阈值饱和及酸甜苦/酯醛交互的风味维度，强正则浅层 GBDT 显著胜过线性基线：**`sweetness`（XGB $0.397$ vs Ridge $0.233$，$+0.164$）、`aroma_apple`（LGBM $0.291$ vs Ridge $0.211$，$+0.079$）、`A_esters_all`（XGB $0.241$ vs Ridge $0.171$，$+0.070$）、`bitternes`（LGBM $0.636$ vs Ridge $0.589$）**。
- **机理归因拆解（Oaxaca-Blinder + TreeSHAP + 二阶交互互证）**（[stage2_oaxaca_blinder.csv](file:///D:/OneDrive/Desktop/学习与工作/数学建模/数模比赛中/results/q1/stage2_oaxaca_blinder.csv)、[stage2_treeshap_attribution.csv](file:///D:/OneDrive/Desktop/学习与工作/数学建模/数模比赛中/results/q1/stage2_treeshap_attribution.csv)、[stage2_xgb_shap_interactions.json](file:///D:/OneDrive/Desktop/学习与工作/数学建模/数模比赛中/results/q1/stage2_xgb_shap_interactions.json)）：
  1. **`Body`（酒体薄）归因**：乙醇缺失（TreeSHAP `-0.118` / Oaxaca `-0.100`）与干浸出物热量 `kcalperc`（`-0.048` / `-0.096`）、甘油（`-0.024` / `-0.077`）、己酸乙酯（`-0.047` / `-0.075`）、辛酸乙酯（`-0.022` / `-0.073`）和异丁醇（`-0.038`）缺失共同拉低酒体；XGBoost 二阶交互证实乙醇通过与**蛋白质、干浸出物 `kcalperc` 和总酯 `esters_sum` 的协同交互**放大醇厚感，单纯残糖 `GFS` 暴涨只会制造单薄甜腻而无法替代酒体。
  2. **`Aftertaste`（余味短）归因**：由乙醇（`-0.094`）、**辛酸乙酯（`-0.067`）与癸酸乙酯（`-0.044`）两类长链滞留酯**、热量干浸出物（`-0.064`）、**苦度 IBU（`-0.049`）**及甘油（`-0.034`）塌陷主导；二阶交互揭示余味持久度强依赖于**“苦度 × 酯类”与“长链乙酯 × 甘油”协同效应**。
  3. **`Acetaldehyde` 青苹果味与生麦汁/纸板缺陷的跨表实证修正**：`4.csv` 未汇总乙醛列，而 `7.csv` 中的 `taste_apple` 实测均值反较全醇偏低（$-0.373, p=1.6\times 10^{-4}$），因消费者评论中的“apple”混杂了随己酸乙酯暴跌 9 倍而消失的正面青苹果果香；真正引发低/无醇酒刺鼻生青、纸板与熟蔬菜缺陷的机理是**“去掩蔽效应（Unmasking Effect）”**——在总酯 OAV 暴跌 6.2 倍、香叶醇跌破阈值后，即便绝对浓度中等的乙醛（如个案 `#2, #223, #83` 仍维持高位）、氧化醛（`pH × trans-2-nonenal` 居 `overall` 交互首位）及残留 DMS/麦汁醛缺乏果香与乙醇屏障掩蔽，直接在消费者端引爆 `aroma_cardboard (+3.53 SD)`、`palate_grainy (+2.89 SD)` 与 `taste_cabbage (+2.87 SD)`！

---

### 子问 ③：可操作的酿造调控建议（数学靶标 + 跨模型共识 + 权威文献工艺落地）

在严格锁定酒精不增加（$\Delta\log_{10}(\text{ethanol})=0.000000$）、满足同基底 `[P10, P90]` 边界、全醇马氏流形单调收缩（`72.59 → 69.27`）、全库 95% 置信椭球（`15.07 ≤ 19.68`）及负向异味 OAV 护栏的前提下，四道防线凸规划（$\lambda=0.004$，[stage3_brewing_intervention_targets.csv](file:///D:/OneDrive/Desktop/学习与工作/数学建模/数模比赛中/results/q1/stage3_brewing_intervention_targets.csv)、[stage3_cross_model_consensus.csv](file:///D:/OneDrive/Desktop/学习与工作/数学建模/数模比赛中/results/q1/stage3_cross_model_consensus.csv)）给出以下**经 Ridge / PLS / LightGBM / XGBoost 四族异构模型 100% 同向正增益共识验证**的调控方案（预期非酒精感官挽回幅度：`aftertaste +0.095~+0.140 SD`、`body +0.034~+0.216 SD`、`overall +0.058~+0.099 SD`、`A_esters_all +0.048~+0.084 SD`、`bitternes +0.060~+0.207 SD`）：

| 优先调控抓手 | 靶标化合物与物理浓度调整区间（当前均值 $\rightarrow$ 推荐靶标） | 预期 OAV 与机理作用 | 权威酿造科学文献支撑的具体工艺执行路径 |
| :--- | :--- | :--- | :--- |
| **抓手一：中长链果香酯簇回补**（第一优先级，直接修复余味、总评并重构掩蔽屏障） | • 癸酸乙酯：`0.013 → 0.074 mg/L` ($\times 5.86$)<br>• 辛酸乙酯：`0.030 → 0.116 mg/L` ($\times 3.84$)<br>• 己酸乙酯：`0.019 → 0.042 mg/L` ($\times 2.25$)<br>• 乙酸乙酯：`1.48 → 2.36 mg/L` ($\times 1.59$，远低于 $23\text{ mg/L}$ 溶剂味阈值)<br>• 乙酸异戊酯：全库正面标杆 `#223` 达 `1.2 mg/L`（建议回补至 $\text{OAV}>1$ 即 $\ge 0.60\text{ mg/L}$） | 填补总酯 OAV 6.2 倍缺口，重建果香掩蔽屏障以压制纸板/麦汁醛异味；显著拉升 `aftertaste` 与 `overall` | ① **生物途径**：采用麦芽糖阴性高产酯非酿酒酵母（如 *Pichia kluyveri* var. *kluyveri* 纯培养或与酿酒酵母顺序共发酵），在几乎不发酵麦芽糖产乙醇的前提下高效转化前体合成乙酸异戊酯、己酸/辛酸乙酯与乙酸苯乙酯（Zhao et al., *BrewingScience*, 2020, DOI: `10.23763/BrSc20-14zhao`；*J. Am. Soc. Brew. Chem.*, 2021, DOI: `10.1080/03610470.2021.2012747`）；<br>② **物理途径**：在真空/热脱醇前串联**渗透汽化膜或汽提冷凝芳香回收单元（Pervaporation Aroma Recovery）**，捕获高价值挥发酯馏分并回填至脱醇基酒（Olmo et al., *Journal of Food Engineering*, 2014, DOI: `10.1016/j.jfoodeng.2014.02.014`）；Schreurs et al. (*Nature Communications*, 2024, DOI: `10.1038/s41467-024-46346-0`) 已通过盲品实验证实靶向回补机器学习识别的核心风味酯可显著提升商用无醇啤酒感官评分。 |
| **抓手二：酒花单萜醇与苦度协同**（修复余味短板并掩蔽生麦汁/纸板味） | • 苦度 IBU：`11.2 → 20.3 IBU` ($\times 1.82$，对齐 `Blond/Pils` 同类 20 IBU 基准)<br>• 香叶醇 `geraniol`：`0.009 mg/L`（$\text{OAV}=0.40$ 失声）$\rightarrow$ 同基底全醇中位 `0.072 mg/L`（$\text{OAV}=3.13$）至干投高香型上限 `0.80 mg/L` | 借助“苦度 × 酯类”二阶交互拉长余味；使香叶醇重新跨过感知阈值形成柑橘/花香前调，掩蔽氧化纸板与生麦汁味 | ① 适度提高热端酒花异$\alpha$-酸浸出率将苦度精准校准至 `18–22 IBU` 以中和残糖甜腻并支撑收口余味；<br>② 发酵末期/熟成期实施**低温冷端酒花干投（Cold Dry Hopping）**，选用富含香叶醇/芳樟醇的高香酒花（并借助酵母 $\beta$-葡萄糖苷酶释放结合态单萜醇），避免热煮沸导致单萜醇挥发损失（Piornos et al., *Comprehensive Reviews in Food Science and Food Safety*, 2023, DOI: `10.1111/1541-4337.13068`）。 |
| **抓手三：非挥发酒体基质重构**（解决水感薄、替代单纯高残糖 `GFS`） | • 甘油：`0.80 → 1.32 g/L` ($\times 1.66$，逼近/跨过 `2.0 g/L` 阈值协同增稠)<br>• 不可发酵糊精：`36.1 → 41.9 g/L` ($\times 1.16$)<br>• 协同补足阶段 I 暴跌 9.6 倍的 $\beta$-葡聚糖（现状 `9.1 mg/L` $\rightarrow$ 全醇中位 `~88 mg/L`），同时抑制单双糖 `GFS` 过量残留（维持 $<3\text{ g/L}$） | 通过提升不可发酵大分子干浸出物（`kcalperc`）与多元醇黏度弥补无醇水感，避免单双糖甜腻 | ① **高温等温糖化（High-Temperature Isothermal Mashing，如 $75\sim 78^\circ\text{C}$ 配合耐热 $\alpha$-淀粉酶与低料水比）**：钝化 $\beta$-淀粉酶以减少单双糖 `GFS` 生成，同时最大化不可发酵糊精（可达 $45\sim 60\text{ g/L}$）（*Journal of the Institute of Brewing*, 2024, DOI: `10.58430/jib.v130i3.56`）；<br>② **多糖协同增稠**：适量引入燕麦/小麦麦芽提升高分子量阿拉伯木聚糖与可控水平 $\beta$-葡聚糖，与糊精协同模拟全醇啤酒的真实黏度与顺滑口感（*Food Hydrocolloids*, 2024, DOI: `10.1016/j.foodhyd.2024.110642`）；<br>③ 选用高产甘油菌株或冷接触渗透压调控提升内源甘油。 |
| **抓手四：热负荷与还原期控醛控硫**（消除纸板味、生麦汁味与熟卷心菜味） | • 严控乙醛 $\le 5\text{ mg/L}$（阈值一半），降低氧化醛（`trans-2-nonenal`）与麦汁 Strecker 醛（`3-methylbutanal`）前体，严守 DMS $\le 19\text{ }\mu\text{g/L}$ | 从源头阻断非酶氧化与热降解异味前体，防止去掩蔽效应放大异味 | 降低麦汁煮沸与糖化热负荷减少 Strecker 醛和 SMM（DMS 前体）生成；冷接触发酵中适当延长低温酵母接触还原期，利用酵母乙醇脱氢酶（ADH）将游离乙醛与麦汁醛生物还原为醇类，并严格隔氧灌装抑制 `trans-2-nonenal` 纸板味生成（Piornos et al., 2023, DOI: `10.1111/1541-4337.13068`）。 |

---

## 2. 三层验证证据与稳健性清单

1. **第一层（实现正确性）**：
   - `data_prep.py` 断言核验：250 款唯一主键 `beer` 无损对齐，区块 II 33 列线性转 $\log_{10}$ 后中位偏度 `6.577 → -0.074`，零 `inf`，73 格原始 `NA` 全部保留供训练折内插补；
   - 阶段 III 凸规划校验：5 组随机初值 SLSQP 目标值极差 `4.44e-10`（全局唯一最优）、最大约束违反量 `0.00e+00`、酒精变化量 `0.000000`；单化合物调整严格通过已验证（$R^2\ge 0.999985$）的物理汇总公式同步更新 `esters_sum`、`aroma_hops_sum`、`kcalperc` 及机理比值。
2. **第二层（模型适用性）**：
   - 阶段 II 严格折内拟合 5 折分层 CV（跨 5 组随机种子）：清晰区分近线性叠加维度（`body` $R^2=0.549$, `aftertaste` $R^2=0.501$）与强非线性维度（`sweetness` $0.397$, `bitternes` $0.636$, `aroma_apple` $0.291$, `A_esters_all` $0.241$）；
   - 外部独立交叉验证：我方 `overall` 折外 $\Delta\text{SHAP}$ 与 `8.xlsx[GBM SHAP Values]` 官方消费者喜好度基准模型的 $\Delta\text{SHAP}$ 呈显著正相关（$\rho = 0.3476$），Top 负贡献高度一致指向 `ethyl_acetate`、`ethyl_octanoate`、`ethanol`；
   - 阶段 III 跨模型共识核验：由 Ridge/PLS 凸响应面求得的调控方案代回独立训练的 5 折 LightGBM 与 XGBoost 裁判模型，在 5 项核心感官指标上全部录得 **100% 同向正增益**，无对抗伪解。
3. **第三层（结论稳定性，M4 敏感性检验）**：
   - **8 组阶段 I 敏感性扰动全部高度一致**（[run_summary.json](file:///D:/OneDrive/Desktop/学习与工作/数学建模/数模比赛中/results/q1/run_summary.json)）：纯化学零感官基底匹配 $\rho=0.9030$；淡色全归 `Pils/Lager` $\rho=0.9787$；淡色全归 `Blond` $\rho=0.9541$；直接对照 `Blond(31)` $\rho=0.8845$；直接对照 `Pils/Lager(11)` $\rho=0.8460$；留出 2 款 `3.3%~3.8%` 边缘低醇（仅 6 款 $\le 1.1\%$ 无醇）$\rho=0.9296$；区块 III LOD 常数下移 0.5 数量级 $\rho=0.9996$（Top 20 重叠 `20/20`）。

---

## 3. 局限性、未满足边界与供问题 2 复用的输出

- **明确边界与局限**：
  1. `Low/No alcohol` 实测仅 $n_1=8$ 款，虽然通过分层置换检验与 8 组敏感性核验确认了一阶瓶颈排序高度稳健，但对极低频微量挥发物的精细定量估计仍受小样本方差制约；
  2. 专家总评 `overall` 含较高个体偏好噪声，折外 $R^2 \approx 0.11\sim 0.13$，因此调控建议以高信噪比的 `body`（$R^2=0.549$）与 `aftertaste`（$R^2=0.501$）为主锚点，`overall` 作同向辅证；
  3. 在严格锁定 $\Delta\text{ethanol}=0$ 时，非酒精化学调控约可挽回 $12\%\sim 25\%$ 的 `body`/`aftertaste`/`overall` 感官落差——这客观反映了乙醇本体温热感与黏度协同交互的物理边界；且调控效用源于统计条件关联预测，最终工业定型仍须经中试盲品验证。
- **供问题 2 直接复用的标准化输出（版本 `data/processed/ v1.0`）**：
  - [chem_unified_log10.csv](file:///D:/OneDrive/Desktop/学习与工作/数学建模/数模比赛中/data/processed/chem_unified_log10.csv)（250×242，统一 $\log_{10}$ 尺度、保留 73 格原 `NA` 防泄漏）、[feature_metadata.csv](file:///D:/OneDrive/Desktop/学习与工作/数学建模/数模比赛中/data/processed/feature_metadata.csv)（231 列尺度区块/单位/来源/阈值字典）、[sensory_panel_50d.csv](file:///D:/OneDrive/Desktop/学习与工作/数学建模/数模比赛中/data/processed/sensory_panel_50d.csv)（250×52，含 50 维专家评分与 5 项缺陷列）。

---

## 4. 本问图表产物清单（300 DPI 中文学术图，已视觉质检通过）
- [fig1_q1_base_matching_and_volcano.png](file:///D:/OneDrive/Desktop/学习与工作/数学建模/数模比赛中/results/q1/fig1_q1_base_matching_and_volcano.png)：非酒精配方基底粗类重构投影 + 230 维系统性偏移火山图
- [fig2_q1_pathway_oav_and_sensitivity.png](file:///D:/OneDrive/Desktop/学习与工作/数学建模/数模比赛中/results/q1/fig2_q1_pathway_oav_and_sensitivity.png)：气味活度 OAV 跨阈值诊断哑铃图 + 代谢来源通路富集与 M4 稳健性摘要
- [fig3_q1_model_cv_and_attribution.png](file:///D:/OneDrive/Desktop/学习与工作/数学建模/数模比赛中/results/q1/fig3_q1_model_cv_and_attribution.png)：5 类模型 5 折 CV 同口径 $R^2$ 对比 + TreeSHAP 与 Oaxaca 双重归因互证
- [fig4_q1_counterfactual_targets_and_consensus.png](file:///D:/OneDrive/Desktop/学习与工作/数学建模/数模比赛中/results/q1/fig4_q1_counterfactual_targets_and_consensus.png)：四道防线反事实最优调控靶标 + 跨 4 族异构模型折外共识验证
