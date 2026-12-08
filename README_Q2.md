# 2026 MathorCup 赛道 A 复赛 · 问题二（TriModal-BrewGuard Lite）代码与复现指南

> **锁定协议**：严格遵循 [团队并行开发_全局口径与接口锁定协议.md](./团队并行开发_全局口径与接口锁定协议.md)（`Semifinal-Contract-v1.0`）

---

## 第二轮交付与复现

本地分支 `q2/round2-breakthrough` 从 `739cfc2` 切出。[第二轮实验日志](outputs/q2/round2_experiment_log.md) 记录每个方向的筛选与验收。[三代同口径总表](outputs/q2/round2_full_comparison.csv) 和 [分重复核验](outputs/q2/round2_repeat_consistency.csv) 给出精确数值。论文正文仍保留原版。

检查刚检出的交付物可运行 `.\.venv\Scripts\python.exe -m q2.verify_round2_release --staged-checkout`。它核对原始发布文件、快筛证据和源码快照，并用两种 Git 换行配置做临时检出。应在重新生成 PDF 等文件之前运行，重绘时间戳会改变 PDF 的字节指纹。[图页复核](outputs/q2/round2_figure_review.md) 和[严格机审](outputs/q2/q2_audit_summary.md)分别记录图形和数值检查。

|环节|本轮实现与证据|
|---|---|
|风格|双空间层次分类结合 44 项面板原型及按实测通道计算的原型。RAPS 在 40 个训练啤酒上选取惩罚与温度，另 160 个训练啤酒产生分位数。[各折参数](outputs/q2/round2_fitted_parameters.csv)|
|感官|原六成员加逐目标 RBF-SVR、六个评分块各自的树。50 个输出均使用分组 OOF 凸组合，Core-40 的损失兼顾平方误差与平滑绝对误差。|
|缺陷|五项领域标记稀疏逻辑概率与原五风险按 45%/55% 混合，经广义 Noisy-OR 生成报告并保留逐项归因。直接并集融合单列验证，操作分流使用独立的基础风险。[策略对照](outputs/q2/round2_triage_policy_comparison.csv)|
|区间|66 个训练啤酒拟合非负尺度，独立的 134 个训练啤酒校准分位数。Core-40 使用预测强度、Copula 方差及原六成员的分歧，联合带单独取分位数。OOF 结果只解释为本数据上的经验覆盖。|
|生产附表|[仪器分块缺失](outputs/q2/q2_instrument_block_missing.csv) 和 [Mondrian 前沿](outputs/q2/q2_mondrian_alpha_frontier.csv) 均可追溯到每个留出折。基础化验只保留 15 列，严重程度超出 70% 的 MCAR 校准范围。|

各版本依赖见 [正式运行环境与仪器协议](outputs/q2/q2_instrument_protocol.json)。主表继续使用原列名，`aps_*` 在本分支指实际部署的 RAPS。`p_union_noisy_or` 为五项稀疏混合概率的广义 Noisy-OR，JSON 中的五项贡献对应这个分数。三色标签由独立的操作分数和类别条件分位数给出。以下“夜间优化分支”一节记录第一轮方法。

## 一、目录结构

```text
Mathorcup26_2/
├── 2026年MathorCup大数据挑战赛-赛道A复赛/附件/   # 官方附件 1–8 + beer_data_set.csv（只读，Git 与支撑材料均排除）
├── shared/                                    # 【全局锁定共享层】
│   ├── contract_config.py                     # 全部锁定常量、三态尺度名单、风格映射、评分卡拓扑
│   ├── data_loader.py                         # 主键 beer 对齐、双掩码 M/C_lod、折内 FoldPreprocessor、化学 OAV
│   ├── splits_3x5.json                        # 锁定 3×5 折分层交叉验证索引（15 折，200/50）
│   └── louvain_communities_231.json           # 附件 2 (rho>=0.40) Louvain 9 大社区 + 15 孤立节点
├── q2/                                        # 【问题二完整建模、共形、消融、出图与审计模块】
│   ├── copula_imputer.py                      # 模态 2：非参数高斯 Copula 闭式补全 + 解析方差 + 9 社区特征
│   ├── multitask_models.py                    # 缺失率路由双态多任务引擎 + 模态 3 附件 3 父子门控岭校正
│   ├── eb_defect_risk.py                      # 任务③：广义 Noisy-OR + 7→22 分层经验贝叶斯分风格阈值
│   ├── conformal_engine.py                    # 任务④：Mask-Conditional OOF 共形 + 40 维联合带 + APS + Mondrian + Top-3 补测
│   ├── optional_residual_mae.py               # 消融对照：CopulaResidualMAE + PureTabularMAE + Kaggle 外部宏观校验
│   ├── metrics_utils.py                       # 多任务评估、PDR 退化率与配对 Wilcoxon 检验
│   ├── run_q2.py                              # 一键主实验入口（15 折 × 5 MCAR × 4 档 × 6 模型）
│   ├── plot_q2_figures.py                     # 一键绘制出版级 300 DPI PNG + 矢量 PDF（图 5–7）
│   ├── audit_q2_integrity.py                  # 独立自动化完整性与防泄露金丝雀审计脚本
│   └── q1_recipe_cross_check.py               # 跨题联动：用问题二模型留一法校验问题一反事实无醇配方
└── outputs/q2/                                # 【问题二全部交付物】
    ├── q2_cv_metrics_by_missing_rate.csv      # 主结果表 1（6 模型 × 4 缺失档 + 70% PDR + Wilcoxon p）
    ├── q2_conformal_calibration.csv           # 主结果表 2（共形覆盖率、PIW、APS、Mondrian 三色分流）
    ├── q2_style_eb_threshold_comparison.csv   # 主结果表 3（统一阈值 vs 分层 EB 分风格阈值对比）
    ├── q2_batch_demo_cases.json               # 50% 缺失样本外典型批次完整预警报告（优先 #2、#40、#223，另按规则选留出案例）
    ├── q2_kaggle_sanity_check.json            # Kaggle 5,558 款啤酒独立跨库宏观一致性校验
    ├── q2_fold_level_records.csv              # 1,440 组折级明细记录（供复算与统计检验）
    ├── q2_audit_report.json / q2_audit_summary.md  # 15 折独立机审报告（0 ERROR）
    ├── fig5_q2_architecture.{png,pdf}         # 图 5：TriModal-BrewGuard Lite 架构图
    ├── fig6_q2_pdr_ablation.{png,pdf}         # 图 6：四档缺失压力与六模型消融 / 70% PDR 对比图
    ├── fig7_q2_conformal_dashboard.{png,pdf}  # 图 7：共形校准、三色分流与典型批次定向补测仪表盘
    └── q2_paper_section.md                    # 论文问题二完整正文章节（可直接合稿）
```

---

## 二、一键复现命令（Windows PowerShell）

环境要求：Python 3.11+（本仓库测试于 Python 3.14.7），依赖 `numpy`, `pandas`, `scipy`, `scikit-learn`, `lightgbm`, `torch`, `networkx`, `matplotlib`, `openpyxl`。

```powershell
# 1. 运行全量 15 折 x 5 MCAR x 4 缺失档 x 6 模型主实验，并复用模型输出工业压力测试
.\.venv\Scripts\python.exe -m q2.run_q2 --modes B0,A1,Full,A3,Full_ResMAE,Tabular_MAE --mcar-repeats 5 --supplemental
.\.venv\Scripts\python.exe -m q2.eval_instrument_block_missing
.\.venv\Scripts\python.exe -m q2.compare_round2
# 复算同一骨干的区间、风格集及风险头消融
.\.venv\Scripts\python.exe -m q2.eval_round2_controls

# （可选）快速 1 折冒烟验证，输出到独立预览目录
.\.venv\Scripts\python.exe -m q2.run_q2 --modes B0,A1,Full,A3 --max-folds 1 --mcar-repeats 2 --out-dir outputs/q2/_round2/smoke

# 2. 渲染正式版 300 DPI 三大图（PNG + 矢量 PDF）
.\.venv\Scripts\python.exe -m q2.plot_q2_figures
.\.venv\Scripts\python.exe -m q2.plot_round2_industrial

# 3. 运行严格 15 折独立防泄露、数学一致性机审与回归测试
.\.venv\Scripts\python.exe -m q2.audit_q2_integrity --require-full-15-folds
.\.venv\Scripts\python.exe -m unittest discover -s tests -v

# 4. （合稿联动）问题一交付 outputs/q1/q1_counterfactual_recipes.csv 后一键跨模型校验
.\.venv\Scripts\python.exe -m q2.q1_recipe_cross_check
```


## 第一轮夜间优化分支的复现与验收

本地分支 `q2/overnight-opt` 的完整消融与结果在 [晨间实验日志](outputs/q2/overnight_experiment_log.md)。[四档全量对照](outputs/q2/overnight_full_comparison.csv) 分开列出原版、仅修正协议和最终模型。[快筛证据包](outputs/q2/overnight_ablation_evidence.zip) 包含逐折记录、候选源代码补丁和 SHA-256 清单。论文正文保留旧版数值。

- 外折评测先生成整表 MCAR 掩码，再选取测试行。LOD 地板只按当前拟合折识别，遮挡的输入不产生可见地板标记。
- Full 和 A3 的感官模型对 Core-40 采用折内交叉拟合的逐目标凸权重。评分卡仍在凸融合之后工作。A1 保留原有无内层 OOF 的消融含义，B0 保持单模态。
- 风险报告和三色分流分别校准。`p_union_noisy_or` 使用再校准的五项概率，字段 `per_defect_attribution` 为该并集的归因。三色标签使用原基础风险头的分数，经独立的 Mondrian 阈值判定。单凭展示的并集概率不能还原三色标签。
- Core-40 边际区间同时使用插补不确定度和预测强度估计尺度。联合带单独校准，并覆盖各自的边际区间。OOF 经验覆盖不构成对未来批次的理论保证。
- `python -m q2.inspect_beer57` 复算 Rep-0 中该酒的真实留出预测、4VG 残差尺度、风格阈值与尾概率。运行时使用上文项目虚拟环境。
