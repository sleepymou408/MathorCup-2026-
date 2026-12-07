# 问题二独立完整性审计

**WARN** · 检出外折 **15 / 15** · UTC 2026-12-07T13:54:12.774211+00:00

| 机审项目 | 状态 | 错误数 | 提醒数 |
|---|---|---:|---:|
| static_leakage_scan | WARN | 0 | 1 |
| data_contract_check | PASS | 0 | 0 |
| fold_isolation_canary | WARN | 0 | 1 |
| metrics_recomputation_check | PASS | 0 | 0 |
| conformal_and_eb_check | PASS | 0 | 0 |
| demo_cases_check | PASS | 0 | 0 |

## static_leakage_scan

扫描 14 个文件，核对 27 个协议常量，记录 62 个种子使用位置。
- q2/run_q2.py:399 外折评测使用基础种子加 s_idx * 7，与协议仅列基础公式有差异

## data_contract_check

原始位置 Spearman 最大误差 6.66e-16。原始缺失 73 格，缺陷并集 56/250，各项 [13, 14, 21, 7, 8]。

## fold_isolation_canary

训练态最大绝对差为 eps_map_ 0.0，mean_ 0.0，std_ 0.0，Sigma_ 0.0，tau_matrix_ 0.0。

A1、Full、Full_ResMAE 使用附件 2.csv 的全 250 款酒相关矩阵先验。A3 每个外折仅用 200 款训练酒重算 Spearman 和 Louvain。同折同掩码的 Full 与 A3 差值衡量切换图先验及其调参流程的影响。

金丝雀只覆盖指定组件和外折边界。A3 内层 OOF 的隔离性需要单独验证。
- 全量载入的 C_lod 与仅训练折识别的掩码相差 17 格，未计入五类参数断言

## metrics_recomputation_check

1440 条评估记录，24 个汇总组。检出 5 次正缺失档重复。
复算最大绝对差为 mean 0，pdr 0，wilcoxon 0。
同一缺失档按 split_id 与 mcar_rep 一一配对。少于 5 对或全近零差按导出约定记 1。同折掩码重复不独立。

同折同掩码 Full 减 A3 的均值差，保留指标原单位。

| 缺失率 | Top-1 | Core-40 MAE | Core-40 R² | 缺陷 AUC |
|---:|---:|---:|---:|---:|
| 0% | -0.0053 | +0.0000 | +0.0004 | +0.0008 |
| 30% | +0.0101 | -0.0015 | +0.0044 | +0.0117 |
| 50% | +0.0163 | -0.0029 | +0.0093 | +0.0167 |
| 70% | +0.0296 | -0.0048 | +0.0153 | +0.0044 |

## conformal_and_eb_check

表中为 Mask-Conditional OOF-Conformal 在现有外折上的经验覆盖率与平均区间宽度。名义覆盖率为 90%，这些统计量不能给出标准 CV+ 理论保证。

| 缺失率 | Core-40 边际覆盖 | 联合覆盖 | 平均边际宽度 | 平均联合宽度 |
|---:|---:|---:|---:|---:|
| 0% | 90.44% | 90.53% | 1.4473 | 5.1075 |
| 30% | 90.51% | 90.43% | 1.4484 | 5.0908 |
| 50% | 90.53% | 90.83% | 1.4558 | 5.1255 |
| 70% | 90.58% | 90.91% | 1.4675 | 5.1440 |

## demo_cases_check

- Beer #2，核对 10 个区间，补测项命中缺失掩码 3/3。
- Beer #40，核对 10 个区间，补测项命中缺失掩码 3/3。
- Beer #223，核对 10 个区间，补测项命中缺失掩码 3/3。
- Beer #57，核对 10 个区间，补测项命中缺失掩码 3/3。
Beer #223 双乙酰字段 {"observed": false, "is_missing_diacetyl_list": true, "oav_mean": null}

输入文件的 SHA-256 见 JSON。同一轮实验缺少跨文件运行标识，稳定快照不能单独证明所有文件来自同一运行。
