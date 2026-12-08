# Round 4 合流交付与复现

本树合并 Q1 `1b20907`、Q2 `dd515a3`，基线为 `origin/integration/q1-q2@60e801a`，包含 `98cb507`。提交内原始结果继续位于 [`outputs/q1`](../outputs/q1) 和 [`outputs/q2`](../outputs/q2)。两题的锁文件、六模型主表、区间、RAPS、分流、仪器掉线、配方与跨题 2×2 结果均沿用封板版本。

## 一键核验

在仓库根目录，用已有项目环境运行以下任一命令。Windows 启动器会查找本树或主工作树的 `.venv`，也可通过 `-Python` 指定解释器。

```powershell
.\reproduce_round4.ps1
```

```shell
python reproduce_round4.py
```

本次实测的 Python 为 3.14.7，直接依赖及版本见 [requirements.txt](requirements.txt)。数据目录可以是根目录 `附件/`，也可以是 `2026年MathorCup大数据挑战赛-赛道A复赛/附件/`。两个目录都存在时优先使用根目录。原始附件不入库，默认核验使用 1、2、4、7 号 CSV。

| 默认步骤 | 可复核内容 |
|---|---|
| 来源与输入 | 对照从两个封板提交和兼容修复提取的 474 个 Git 对象，另查 R4 产生端的原始字节指纹和两题锁文件。对 15 折的训练及测试酒号逐项比较顺序 |
| Q1 数值复算 | 用封板逐酒预测重算 6,750 条酒款–终点记录的区间与统计、27 行终点–重复结果、主表、地板分层与三款配方护栏。在临时目录执行原验证器 |
| Q2 数值复算 | 从 Full 和 A3 的 24,000 条留出预测重算 480 组点指标，从区间端点与集合成员重算 240 组校准指标，同时核对 2×2 留一表的 12 个组合和配方输入 SHA-256 |
| Q2 正式机审 | 原检查器使用 `--require-full-15-folds`。为保留旧报告，将其报告目录设为正式输入的逐字节副本，源码、官方数据、折与六个检查均不变 |
| 全部测试 | `python -m pytest -q` 从仓库根目录正常收集既有单测与合流回归单测。任一失败均以非零状态退出 |

新日志与机审写入 `outputs/integration/runtime/round4_*/`，程序在开头打印具体位置。提交中保留了[本次验收](acceptance/acceptance.json)、[正式机审](acceptance/q2_audit_report.json)、[pytest 原始输出](acceptance/pytest.txt)与[来源对象核对](acceptance/sources.json)。默认入口使用归档留出预测，不重新拟合正式模型，不参与候选筛选。

## 三项兼容修复

1. `shared/contract_config.py` 使用 `98cb507` 的完整文件。归档 Q2 产生端的共享配置 SHA-256 与集成版不同，这是保留双路径探测和集成图件常量的预期差异。新核验同时校验旧指纹与集成文件，原模型清单和发布指纹均未重写。
2. Q2 保持其原版 `shared/data_loader.py`。Q1 独立使用 `shared/q1_data_loader.py`。Q1 的 1 基折号、酒号由共享的 0 基索引适配，原 JSON 不改。Q1 通用加载不打开 Excel。`q1/04` 仅从 `Sensory thresholds` 读取 `field_name_R` 与 `unit`，这正是封板配方代码消费的两列。`q1/01` 另显式读取物理阈值与来源。历史 `q1/03` 的外部 SHAP 对照在模型计算之后，默认入口及从原始数据重放入口均不调用该脚本。
3. Q1 社区按 `shared/louvain_communities_231.json` 的命名成员和显式孤立集合生成。每个节点只有一个标签，共 C0–C8 九个社区和 15 个孤立节点。集成保留的扁平兼容表被逐项核验。C3 与原 M4 为同一组 25 种化合物。M1 分入 C1 和 C2，M3 分入 C1 和 C5，旧汇总不可简单改列名。

当前展示使用[231 个字段的社区标签](communities/fields.csv)与[新旧成员交叉表](communities/membership_counts.csv)。[化学偏移](communities/q1_chemical_shifts.csv)、[SHAP 字段](communities/q1_shap_mediation.csv)和[外部对照字段](communities/q1_external_validation.csv)提供契约标签，同时保留原标签，每个数值单元格沿用原 CSV 文本。原表中按旧集合汇总的行保留在封板文件。手动运行历史描述脚本 `q1/01`、`q1/03` 时，重算表写入单独的 `outputs/integration/q1_descriptive/`。原始 Q1 配方 CSV 的检出换行也由 `.gitattributes` 固定，使 Q2 留一协议仍能复验产生时的字节指纹。

## 可选的原始数据重放

```powershell
.\reproduce_round4.ps1 -FromRaw -Workers 2
```

跨平台可运行 `python reproduce_round4.py --from-raw --workers 2`。此模式在新的临时树中复制所需输入，从原始数据按锁定配置执行 Q1 正式 15 折及配方、Q2 六模型正式 15 折及仪器掉线评估、两代配方 × 两代裁判留一核验。调用的都是正式路径，不运行开发筛选或写锁命令。主表、留出预测、区间、集合和跨题表由该临时树生成并与原件精确比较。冷重放额外需要 `8.xlsx` 的物理阈值表，以及原 Q2 附带外部校验所用的 `beer_data_set.csv`。两者均放在同一数据目录。

本次在子目录附件布局和[无 Git 元数据的干净导出](acceptance/clean_checkout.json)上各运行一次完整默认入口。干净导出只在根目录放置 1、2、4、7 号 CSV。两种布局均为 6/6 PASS、0 ERROR、0 WARN，全部 41 项 pytest 通过，其中七项检查合流接口、冷重放输入隔离和审稿脚本。本次没有再次执行耗时的全套原始数据拟合。原封板阶段已有独立重训证据，可查 [Q1](../outputs/q1/round4/independent_replay.json) 与 [Q2](../outputs/q2/round4/independent_replay.json)。

## 可选审稿附表

```shell
python -m integration.b2_native_gbdt
```

两条附表模型使用 LightGBM 原生 NaN，分别以原始训练谱、原始谱加 30%/50%/70% 掩码训练。增强版对同一酒的总权重为 1。所有拟合只用本外折的 200 款酒，参数固定，不做筛选。使用合同的 15 折、四档 MCAR 和四类固定仪器掉线条件。预期输出 480 行 MCAR 折–掩码记录、120 行仪器掉线折记录，以及按条件汇总的附表和训练 ID 清单。该脚本只在独立的 `outputs/integration/runtime/b2_*/` 写结果，不接入六模型主表、校准或分流。

B2 已用合成数据测试原生 NaN、酒款权重及批次预测一致性。它未在这次合流中对正式数据训练，因而本交付不报告 B2 的性能数值。
