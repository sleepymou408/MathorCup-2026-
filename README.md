# 2026 MathorCup 大数据挑战赛 · 赛道 A 复赛

啤酒酿造化合物分析与啤酒风味预测 — 复赛两问的并行实现与交付仓库。

- **协议版本**：`Semifinal-Contract-v1.0`（见 [`docs/团队并行开发_全局口径与接口锁定协议.md`](docs/团队并行开发_全局口径与接口锁定协议.md)）
- **主键**：全程以 `beer`（1–250）对齐；**严禁**用 `beer_id` 合并
- **随机种子**：`GLOBAL_SEED = 2026`
- **数据不入库**：原始附件 1–8 按协议 §5.2 排除，放置方式见 [`原始数据放置清单.md`](原始数据放置清单.md)

---

## 目录结构

```text
.
├── shared/                      # 全局锁定·只读共享（协议 §1）
│   ├── contract_config.py       # 协议 §3 全部静态常量（逐字摘录）
│   ├── data_loader.py           # 五条铁律：主键/对齐/清洗/防泄露/折内预处理
│   ├── splits_3x5.json          # 统一 3×5 折划分（RepeatedStratifiedKFold, seed=2026）
│   ├── louvain_communities_231.json   # 9 大社区 + 15 孤立节点（复用初赛 Q2）
│   └── reference/               # 初赛冻结的证据库（化学规则 102 条 + 文献 35 篇）
├── q1/                          # 问题一：低/无醇瓶颈诊断
├── q2/                          # 问题二：多源融合与共形预警
├── outputs/
│   ├── shared/                  # 数据审计表与 fig1
│   ├── q1/                      # 交付件 CSV + fig2/fig3/fig4
│   └── q2/                      # 交付件 CSV + fig5/fig6/fig7
└── docs/                        # 协议、准备文档、绘图参考资产
```

## 环境

| 项 | 版本 / 说明 |
|---|---|
| Python | 3.13 |
| 依赖 | `numpy` `pandas` `scipy` `scikit-learn` `openpyxl` |
| 图（矢量） | TeX Live 2026（`xelatex` + `pgfplots` + `xeCJK`），字体 Times New Roman + SimSun |
| 图（栅格） | 300 DPI PNG（协议 §5.2） |

## 复现入口

```powershell
# 问题一
python -X utf8 q1/01_chemical_shifts.py        # -> outputs/q1/q1_chemical_shifts.csv
python -X utf8 q1/02_style_matching.py         # -> outputs/q1/q1_style_matching.csv
python -X utf8 q1/03_shap_mediation.py         # -> outputs/q1/q1_shap_mediation.csv
python -X utf8 q1/04_counterfactual_recipes.py # -> outputs/q1/q1_counterfactual_recipes.csv
python -X utf8 q1/04_kaggle_validation.py      # -> outputs/q1/q1_kaggle_external_validation.csv (待建)


# 问题二
python -X utf8 q2/...                          # (待建)
```

## 交付件状态

### 问题一（协议 §4 队友 A）

| # | 文件 | 状态 |
|---|---|---|
| 1 | `outputs/q1/q1_style_matching.csv` | ✅ 完成 |
| 2 | `outputs/q1/q1_chemical_shifts.csv` | ✅ 完成 |
| 3 | `outputs/q1/q1_shap_mediation.csv` | ✅ 完成（含 model_agreement 标志） |
| 4 | `outputs/q1/q1_kaggle_external_validation.csv` | ⏩ 团队决定跳过 Kaggle |
| 5 | `outputs/q1/q1_counterfactual_recipes.csv` | ✅ 完成（3 款配方 + 五大工序 + L1/L2/L3） |
| 6 | 图件（PaperFig 重绘，含 PDF/PNG 600dpi/SVG） | ✅ 完成 → `outputs/figures/`；图注与口径见 [`paper_figs/图注与说明.md`](paper_figs/图注与说明.md) |

### 问题二（协议 §4 队友 B）

| # | 文件 | 状态 |
|---|---|---|
| 1–4 | `q2_cv_metrics_by_missing_rate.csv` 等 4 项 | ✅ 完成 |
| 5 | 图件（架构 / PDR 消融 / 共形分诊，PaperFig 重绘） | ✅ 完成 → `outputs/figures/` |
| 6 | 伪代码块（algorithm2e，算法 1–4） | ✅ 完成 → `outputs/figures/algo*.pdf` 等 |

## 关键口径速查

| 项 | 值 |
|---|---|
| 样本数 / 化学维 / 感官全集 | 250 / 231 / 50 |
| 核心报告维度 | **Core-40**（AF-30 + 3 味觉 + 3 香料 + 4 口腔质感），兼报 Full-50 |
| 低/无醇样本 | 8 款 `[2,10,40,83,86,141,155,223]`；严苛无醇 6 款排除 155/141 |
| 缺陷口径 | 4.csv 感官 τ=1.0，并集阳性 **56/250（22.4%）**；敏感性 τ=0.8/1.0/1.2 |
| 尺度三态 | 37 列 log10 原样 / 33 列 `log10(max(x,0)+eps_j)` / 161 列原表 |
| LOD 左删失 | 平台值 −1.81781854，共 **6807** 处 |
| 缺失压测 | 0% / 30% / 50% / 70%，MCAR 5 次重复 |
| 共形目标 | `CONFORMAL_ALPHA = 0.10`（名义覆盖率 90%） |

## 数据说明

原始附件（`1.csv` … `8.xlsx`）**不入库**。按 [`原始数据放置清单.md`](原始数据放置清单.md) 放入 `附件/` 目录后即可复现全部结果。

---

## 协作与推送须知（重要）

### 1. 本仓库是 SHA-256 对象格式

远程仓库使用 `sha256` 对象格式，而 `git init` 默认创建 `sha1`。**直接 `git init` + `git remote add` + `git push` 会报错**：

```
fatal: mismatched algorithms: client sha1; server sha256
```

两种正确做法：

```powershell
# 做法 A（推荐）：克隆，自动匹配格式
git clone https://github.com/sleepymou408/MathorCup-2026-

# 做法 B：已有本地目录需重建为 sha256
git init --object-format=sha256
git remote add origin https://github.com/sleepymou408/MathorCup-2026-
git fetch origin
git reset --soft origin/main      # 基于远程最新提交再 commit
```

### 2. 推送权限

需具备本仓库 **write** 权限的 GitHub 账号凭据。无权限时表现为：

```
remote: Permission to sleepymou408/MathorCup-2026-.git denied to <当前凭据账号>
fatal: unable to access ...: The requested URL returned error: 403
```

处理方式：仓库 Owner 在 *Settings → Collaborators* 添加对应账号，或使用具备 write 权限的 Personal Access Token。

### 3. 离线传递

如需在无权限环境下交接，可用 bundle：

```powershell
git bundle create repo.bundle main      # 导出
git clone repo.bundle local-copy        # 另一台机器导入
```

