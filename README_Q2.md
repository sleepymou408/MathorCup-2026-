# 2026 MathorCup 赛道 A 复赛 · 问题二（TriModal-BrewGuard Lite）代码与复现指南

> **锁定协议**：严格遵循 [团队并行开发_全局口径与接口锁定协议.md](./团队并行开发_全局口径与接口锁定协议.md)（`Semifinal-Contract-v1.0`）

---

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
    ├── q2_batch_demo_cases.json               # 50% 缺失样本外典型批次完整预警报告（Beer #2, #40, #223, #57）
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
# 1. 运行全量 15 折 x 5 MCAR x 4 缺失档 x 6 模型主实验（约 14 分钟）
.\.venv\Scripts\python.exe -m q2.run_q2 --modes B0,A1,Full,A3,Full_ResMAE,Tabular_MAE --mcar-repeats 5

# （可选）快速 1 折冒烟验证（约 35 秒）
.\.venv\Scripts\python.exe -m q2.run_q2 --modes B0,A1,Full,A3 --max-folds 1 --mcar-repeats 2

# 2. 渲染正式版 300 DPI 三大图（PNG + 矢量 PDF）
.\.venv\Scripts\python.exe -m q2.plot_q2_figures

# 3. 运行严格 15 折独立防泄露与数学一致性机审
.\.venv\Scripts\python.exe -m q2.audit_q2_integrity --require-full-15-folds

# 4. （合稿联动）问题一交付 outputs/q1/q1_counterfactual_recipes.csv 后一键跨模型校验
.\.venv\Scripts\python.exe -m q2.q1_recipe_cross_check
```
