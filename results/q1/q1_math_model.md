# 问题 1 数学模型规范文档（M2）：低/无醇啤酒的化合物–风味瓶颈诊断与反事实酿造调控

> **对应阶段**：问题 1 ／ M2（基于已验收的 `M0+M1 v1.1`）  
> **数据口径**：统一 $\log_{10}$ 尺度清洗数据 [chem_unified_log10.csv](file:///D:/OneDrive/Desktop/学习与工作/数学建模/数模比赛中/data/processed/chem_unified_log10.csv)（$N=250$，有效化学指标 $p=230$ [剔除 1 个内标物 `X3.methyl.2.butenal`]，含 $n_1=8$ 款 `Low/No alcohol` 与 $n_0=242$ 款全醇啤酒）。

---

## 1. 符号体系、量纲与取值域

| 符号 | 含义 | 单位 / 尺度 | 取值域 / 维度 |
| :--- | :--- | :--- | :--- |
| $\mathcal{I} = \mathcal{I}_1 \cup \mathcal{I}_0$ | 啤酒样本集合：低/无醇集 $\mathcal{I}_1$（$|\mathcal{I}_1|=8$）与全醇集 $\mathcal{I}_0$（$|\mathcal{I}_0|=242$） | 样本索引 `beer` | $\{1, \dots, 250\}$ |
| $\mathcal{G}_0$ | 21 个全醇啤酒原始粗类风格集合（`Blond`, `Pils/Lager`, `Wheat`, `Amber` 等） | 离散类别 | $|\mathcal{G}_0| = 21$ |
| $\mathcal{J}$ | 有效化学/理化特征集合（剔除内标物，含 225 实测 + 5 汇总） | 无量纲索引 | $|\mathcal{J}| = 230$ |
| $c_{ij}$ | 样本 $i$ 特征 $j$ 的原始物理量纲浓度或峰面积 | `mg/L`, `µg/L`, `EBC`, `IBU`, `%v/v` 等 | $c_{ij} \ge 0$ |
| $x_{ij}$ | 统一对数变换后的化学丰度值：$x_{ij} = \log_{10}(c_{ij})$（零值填 $\log_{10}(c_{\min,j}^+/2)$） | $\log_{10}(\text{原单位})$ | $x_{ij} \in \mathbb{R}$ |
| $T_j$ | 特征 $j$ 的文献中位感官感知阈值（来自 `8.xlsx[Sensory thresholds]`，43 项有定义） | 同 $c_{ij}$ 单位 | $T_j > 0$ |
| $\text{OAV}_{ij}$ | 气味活度值（Odor Activity Value）：$\log_{10}\text{OAV}_{ij} = x_{ij} - \log_{10} T_j$ | 无量纲比值（对数尺度） | $\mathbb{R}$（$>0$ 表示超人类感知阈值） |
| $y_{im}$ | 样本 $i$ 在目标感官维度 $m \in \mathcal{M}$ 上的标准化评分（`4.csv` 专家分或 `7.csv` 乙醛/青苹果论坛分） | 标准化无量纲分（SD） | $y_{im} \in \mathbb{R}$ |
| $\hat{g}_i \in \mathcal{G}_0$ | 低/无醇样本 $i \in \mathcal{I}_1$ 经非酒精配方基底特征重构归入的真实基底粗类 | 离散风格标签 | 实测聚焦 $\{\text{Pils/Lager}, \text{Blond}, \text{Wheat}, \text{Amber}\}$ |
| $\Delta \mathbf{x}_S$ | 阶段 III 决策变量：对核心可控校准化合物子集 $S \subset \mathcal{J}$（$|S| \le 8$）施加的对数浓度调控量 | $\Delta \log_{10}(\text{原单位})$ | $\Delta \mathbf{x}_S \in \mathbb{R}^{|S|}$ |

---

## 2. 模块 I：真实基底粗类重构与分层系统性偏移诊断模型（回答子问 ①）

### 2.1 非酒精基底粗类重构（破解 `tasting_category` 22×22 双射退化）
由数据事实与假设 **H1**，选取不受脱醇/限酵直接支配的**麦芽与酒花配方骨架特征向量** $\mathbf{b}_i$：
$$\mathbf{b}_i = \big(x_{i,\text{color.EBC.}},\; x_{i,\text{bitterness}},\; x_{i,\text{pH}},\; y_{i,\text{orange}},\; y_{i,\text{coriander}},\; y_{i,\text{A\_malt\_cara}},\; y_{i,\text{lactic}}\big)^\top$$
（注：亦构造纯化学非酒精基底 $\mathbf{b}_i^{\text{chem}} = (x_{i,\text{color}}, x_{i,\text{bitterness}}, x_{i,\text{pH}}, x_{i,\text{protein}}, x_{i,\text{betaglucan}}, x_{i,\text{lactic\_acid}}, x_{i,\text{acetic\_acid}}, x_{i,\text{aroma\_hops\_sum}})^\top$ 用于敏感性对照，避免目标感官标签自循环。）

对全醇 21 个粗类 $g \in \mathcal{G}_0$（剔除极端烈性/高酒精度风格仅保留合理基底候选或全域标准化原型），计算标准化特征空间 $\tilde{\mathbf{b}}_i = \mathbf{D}_{\sigma}^{-1}(\mathbf{b}_i - \boldsymbol{\mu}_b)$ 中的类质心 $\boldsymbol{\mu}_g$ 与正则化协方差对角尺度距离（标准欧氏/加权马氏原型距离）：
$$\hat{g}_i = \arg\min_{g \in \mathcal{G}_0} \left\| \tilde{\mathbf{b}}_i - \boldsymbol{\mu}_g \right\|_2, \quad \forall i \in \mathcal{I}_1$$
由此形成真实且互斥的重构基底粗类集合 $\mathcal{G}^* = \{\hat{g}_i : i \in \mathcal{I}_1\}$。

### 2.2 粗类内分层均值差、效应量与非参数置换检验
严格对应题注“以粗标签为匹配键，在每个粗类内比较 Low/No alcohol 与非 Low/No alcohol 样本的化合物均值差异”，对每个重构粗类 $g \in \mathcal{G}^*$ 及化学特征 $j \in \mathcal{J}$，定义粗类内均值差：
$$\Delta \mu_{g,j} = \bar{x}_{1,g,j} - \bar{x}_{0,g,j} = \frac{1}{n_{1,g}} \sum_{i \in \mathcal{I}_{1,g}} x_{ij} - \frac{1}{n_{0,g}} \sum_{i \in \mathcal{I}_{0,g}} x_{ij}$$
跨粗类按低/无醇样本数加权汇总得到**分层平均处理效应（Stratified ATT）**与**几何浓度折叠倍数（Fold Change）**：
$$\Delta \mu_{\text{strat}, j} = \sum_{g \in \mathcal{G}^*} \frac{n_{1,g}}{n_1} \Delta \mu_{g,j}, \qquad \text{FC}_j = 10^{\Delta \mu_{\text{strat}, j}}$$
同步计算小样本偏差校正的**分层 Hedges' $g$ 标准化效应量**（由组内合并标准差 $s_{p,j}$ 归一化，校正因子 $J(\nu) = 1 - \frac{3}{4\nu - 1}$）：
$$g_{\text{Hedges}, j} = J(\nu) \cdot \frac{\Delta \mu_{\text{strat}, j}}{s_{p,j}}$$

**显著性检验与多重比较控制（假设 H3）**：为规避高截断半定量列（区块 III）的非正态性与零膨胀失真，采用**粗类内分层精确置换检验（Stratified Permutation Test，$B=10{,}000$ 次）**：在每个粗类 $g \in \mathcal{G}^*$ 内部随机重抽样 $n_{1,g}$ 个标签置为 `Low/No`，保持各粗类样本结构严格不变，计算双侧经验 $p$ 值：
$$p_j = \frac{1 + \sum_{b=1}^{B} \mathbb{I}\!\left(|\Delta \mu_{\text{strat}, j}^{(b)}| \ge |\Delta \mu_{\text{strat}, j}|\right)}{B + 1}$$
对全部 $p=230$ 个特征统一施加 **Benjamini-Hochberg FDR 校正**得 $q_j$，界定系统性显著偏移标准为 $q_j < 0.05$ 且 $|\Delta \mu_{\text{strat}, j}| \ge 0.30$（对应浓度变化 $\ge 2$ 倍）或 $|g_{\text{Hedges}, j}| \ge 0.8$。对含大量 LOD 截断的列，另配 Fisher 精确检出率检验。

---

## 3. 模块 II：化合物偏移 $\rightarrow$ 感官缺陷定量归因模型（回答子问 ②）

### 3.1 目标感官集合与机理交互特征构造（假设 H2）
核心待解释感官缺陷集合 $\mathcal{M}$ 涵盖：
- **专家感官主指标（`4.csv`）**：酒体 `body`、余味 `aftertaste`、总酯香 `A_esters_all` & `F_esters_all`、苦度 `bitternes`、甜度 `sweetness`、总评 `overall`；
- **乙醛/青苹果跨表联动指标（`7.csv`）**：`taste_apple`（`8.xlsx` 官方映射为 `Acetaldehyde`）、`aroma_apple`、`aroma_acetaldehyde`、`taste_acetaldehyde`。

为检验酿造感官科学中的“**去掩蔽效应**”，在特征空间引入具有清晰物理量纲的对数比值特征：
$$r_{\text{acet/est}, i} = x_{i,\text{acetaldehyde}} - x_{i,\text{esters\_sum}} = \log_{10}\!\left(\frac{C_{i,\text{acetaldehyde}}}{\sum \text{OAV}_{i,\text{esters}}}\right), \qquad r_{\text{gfs/eth}, i} = x_{i,\text{GFS}} - x_{i,\text{ethanol}}$$

### 3.2 可解释线性基线与 Oaxaca-Blinder 缺陷分解
对每个目标感官维度 $m \in \mathcal{M}$，建立带 $L_2$/弹性网正则的线性基线模型（所有缺失值中位数插补与 $z$-标准化严格在训练折内拟合）：
$$\min_{\beta_{m,0}, \boldsymbol{\beta}_m} \; \frac{1}{2n_{\text{tr}}} \sum_{i \in \mathcal{T}_{\text{tr}}} \left(y_{im} - \beta_{m,0} - \tilde{\mathbf{x}}_i^\top \boldsymbol{\beta}_m\right)^2 + \alpha_m \left(\frac{1-\rho}{2}\|\boldsymbol{\beta}_m\|_2^2 + \rho \|\boldsymbol{\beta}_m\|_1\right)$$
利用 **Oaxaca-Blinder 均值分解**，将低/无醇啤酒相对同基底全醇对照的感官缺陷落差 $\Delta \bar{y}_m = \bar{y}_{1,m} - \bar{y}_{0,m,\text{matched}}$ 精确归因至单个化合物 $j$ 的线性贡献：
$$\widehat{\Delta y}_{m} = \sum_{j \in \mathcal{J}} \underbrace{\hat{\beta}_{m,j} \, \Delta \tilde{\mu}_{\text{strat}, j}}_{\text{化合物 } j \text{ 对缺陷 } m \text{ 的线性解释额 } C_{m,j}}$$

### 3.3 组学潜变量（PLS）与强正则非线性主模型（LightGBM / XGBoost）及 TreeSHAP 归因
针对高维小样本强共线性（十余种酯类高度相关）及非线性阈值/掩蔽交互，在**完全相同的 5 折分层交叉验证切分（跨 5 组随机种子测稳定性）**下，同口径对比三类模型：
1. **线性基线**：Ridge（$\rho=0$）与 ElasticNet（$\rho \in (0,1)$）；
2. **潜变量模型（PLSRegression）**：提取 $A \in \{2,\dots,8\}$ 个最大化 $\text{Cov}(\mathbf{X}\mathbf{w}_a, \mathbf{y}_m)$ 的正交潜成分，天然免疫多重共线性；
3. **强正则浅层 GBDT（LightGBM & XGBoost）**：目标函数最小化带树复杂度惩罚的平方误差：
   $$\mathcal{L}_m = \sum_{i} \frac{1}{2}(y_{im} - \hat{y}_{im})^2 + \sum_{t=1}^T \left(\gamma L_t + \frac{1}{2}\lambda_{\text{L2}} \|\mathbf{w}_t\|_2^2 + \lambda_{\text{L1}} \|\mathbf{w}_t\|_1\right)$$
   限定浅层树深 $d_{\max} \in \{2, 3\}$、最小叶样本 $n_{\min} \ge 12$、特征子采样 `colsample_bytree ≤ 0.6` 以严控 $N=250$ 过拟合。

利用 TreeSHAP 精确加性分解 $\hat{f}_m(\mathbf{x}_i) = \phi_{m,0} + \sum_j \phi_{m,j}(\mathbf{x}_i)$ 计算**低/无醇样本相对同基底全醇样本的平均 SHAP 落差归因**：
$$\Delta \Phi_{m,j} = \frac{1}{n_1}\sum_{i \in \mathcal{I}_1} \phi_{m,j}(\mathbf{x}_i) - \sum_{g \in \mathcal{G}^*} \frac{n_{1,g}}{n_1} \left(\frac{1}{n_{0,g}}\sum_{i \in \mathcal{I}_{0,g}} \phi_{m,j}(\mathbf{x}_i)\right)$$
并通过 XGBoost 原生 `pred_interactions=True` 提取二阶 SHAP 交互矩阵 $\Phi_{m, j, k}^{\text{int}}$，直接验证“乙醛 × 总酯/乙醇”的非线性去掩蔽效应。

---

## 4. 模块 III：四道防线反事实最小干预酿造调控优化模型（回答子问 ③）

### 4.1 问题形式化（区分模型本身与求解算法）
选定同时满足“阶段 I 显著偏移 + 阶段 II 高贡献 + 有明确物理单位与酿造工艺抓手”的核心可控校准变量子集 $S \subset \mathcal{J}$（$|S| \le 8$，且严格排除 `ethanol..v.v.` 以锁死酒精度不变）。对低/无醇平均或代表个体化学向量 $\mathbf{x}_0$（调控后为 $\mathbf{x}' = \mathbf{x}_0 + \mathbf{E}_S \Delta\mathbf{x}_S$，其中 $\mathbf{E}_S$ 为子空间嵌入矩阵），定义多感官综合修复效用函数（以 `body`、`aftertaste`、`overall` 正向修复与 `taste_apple` 负向压降的加权组合）：
$$U(\Delta\mathbf{x}_S) = \sum_{m \in \mathcal{M}_{\text{pos}}} w_m \Big[\hat{f}_m^{\text{convex}}(\mathbf{x}_0 + \mathbf{E}_S \Delta\mathbf{x}_S) - \hat{f}_m^{\text{convex}}(\mathbf{x}_0)\Big] - w_{\text{apple}} \Big[\hat{f}_{\text{apple}}^{\text{convex}}(\mathbf{x}_0 + \mathbf{E}_S \Delta\mathbf{x}_S) - \hat{f}_{\text{apple}}^{\text{convex}}(\mathbf{x}_0)\Big]$$

构建**四道防线受约束最小干预凸优化模型**：
$$\begin{aligned}
\max_{\Delta\mathbf{x}_S \in \mathbb{R}^{|S|}} \quad & U(\Delta\mathbf{x}_S) - \lambda_{\text{cost}} \left\| \mathbf{D}_{\sigma, S}^{-1} \Delta\mathbf{x}_S \right\|_2^2 \\
\text{s.t.} \quad & \Delta x_{\text{ethanol}} = 0 \quad \text{(硬约束：严守无醇/低醇法定红线)} \\
& l_j^{\text{style}} \le x_{0,j} + \Delta x_j \le u_j^{\text{style}}, \quad \forall j \in S \quad \text{(防线一/二：同基底全醇 } [P_{10}, P_{90}] \text{ 实测边界)} \\
& x_{0,j} + \Delta x_j \le \log_{10}(\kappa_j T_j), \quad \forall j \in S_{\text{guard}} \quad \text{(防线四：负向异味/溶剂味 OAV 安全上限)} \\
& \big(\mathbf{x}'_S - \boldsymbol{\mu}_{g,S}\big)^\top \widehat{\boldsymbol{\Sigma}}_{g,S}^{-1} \big(\mathbf{x}'_S - \boldsymbol{\mu}_{g,S}\big) \le \tau^2 \quad \text{(防线二：真实啤酒马氏流形置信椭球约束，防 OOD 伪解)} \\
& \sum_{j \in S} \frac{|\Delta x_j|}{\sigma_j} \le B_{\text{budget}} \quad \text{(工艺稀疏/总干预预算约束)}
\end{aligned}$$
其中 $\widehat{\boldsymbol{\Sigma}}_{g,S} = (1-\eta)\mathbf{S}_{g,S} + \eta \operatorname{diag}(\mathbf{S}_{g,S})$ 为 Ledoit-Wolf 型收缩正则协方差矩阵，$\tau^2 = \chi^2_{|S|, 0.90}$ 确保调控后的配方严格落在真实啤酒观测流形内部。

### 4.2 求解算法与跨模型折外共识检验（防线三）
- **数学性质与求解算法**：当 $\hat{f}_m^{\text{convex}}$ 采用折外集成的平滑线性/PLS 响应面时，目标函数严格凹、可行域为线性盒约束与凸二次椭球约束的交集（严格凸规划，SOCP/QCQP），利用 `scipy.optimize.minimize(method='SLSQP')` 从多初值求解，可验证 KKT 最优性条件并检查全部约束违反量 $< 10^{-8}$，获得**全局唯一最优调控向量 $\Delta\mathbf{x}_S^*$**（并绘制干预预算 $B_{\text{budget}}$ 与惩罚系数 $\lambda_{\text{cost}}$ 的帕累托前沿曲线）。
- **独立裁判跨模型共识核验**：将 $\mathbf{x}^* = \mathbf{x}_0 + \mathbf{E}_S \Delta\mathbf{x}_S^*$ 代入**独立训练的 5 折 Ridge、5 折 PLS 与 5 折强正则 LightGBM/XGBoost 模型族**，同时计算三类异构模型对各项感官增益的折外预测均值与标准差；同时将 $\mathbf{x}^*$ 与数据集中真实存在的正面无醇标杆（`beer=223`）做物理浓度比对，并将调控目标还原为原始物理量纲（`mg/L`, `µg/L`, `OAV`）衔接酿造文献给出工艺执行方案。
