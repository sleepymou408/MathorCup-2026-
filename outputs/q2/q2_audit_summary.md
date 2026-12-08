# 问题二独立完整性审计

**PASS** · 检出外折 **15 / 15** · UTC 2026-12-08T02:49:16.963396+00:00

| 机审项目 | 状态 | 错误数 | 提醒数 |
|---|---|---:|---:|
| static_leakage_scan | PASS | 0 | 0 |
| data_contract_check | PASS | 0 | 0 |
| fold_isolation_canary | PASS | 0 | 0 |
| metrics_recomputation_check | PASS | 0 | 0 |
| conformal_and_eb_check | PASS | 0 | 0 |
| demo_cases_check | PASS | 0 | 0 |

## static_leakage_scan

扫描 26 个文件，核对 27 个协议常量，记录 76 个种子使用位置。

## data_contract_check

原始位置 Spearman 最大误差 6.66e-16。原始缺失 73 格，缺陷并集 56/250，各项 [13, 14, 21, 7, 8]。

## fold_isolation_canary

训练态最大绝对差为 lod_floor_ 0.0，eps_map_ 0.0，mean_ 0.0，std_ 0.0，Sigma_ 0.0，tau_matrix_ 0.0。

A1、Full、Full_ResMAE 使用附件 2.csv 的全 250 款酒相关矩阵先验。A3 每个外折仅用 200 款训练酒重算 Spearman 和 Louvain。同折同掩码的 Full 与 A3 差值衡量切换图先验及其调参流程的影响。

金丝雀只覆盖指定组件和外折边界。A3 内层 OOF 的隔离性需要单独验证。

## metrics_recomputation_check

1440 条评估记录，24 个汇总组。检出 5 次正缺失档重复。
复算最大绝对差为 mean 0，pdr 0，wilcoxon 2.17e-19。
同一缺失档按 split_id 与 mcar_rep 一一配对。少于 5 对或全近零差按导出约定记 1。同折掩码重复不独立。

同折同掩码 Full 减 A3 的均值差，保留指标原单位。

| 缺失率 | Top-1 | Core-40 MAE | Core-40 R² | 缺陷 AUC |
|---:|---:|---:|---:|---:|
| 0% | +0.0013 | +0.0001 | -0.0006 | +0.0031 |
| 30% | +0.0125 | -0.0010 | +0.0033 | +0.0080 |
| 50% | +0.0160 | -0.0025 | +0.0096 | +0.0085 |
| 70% | +0.0235 | -0.0042 | +0.0159 | +0.0154 |

## conformal_and_eb_check

表中为 Mask-Conditional OOF-Conformal 在现有外折上的经验覆盖率与平均区间宽度。名义覆盖率为 90%，这些统计量不能给出标准 CV+ 理论保证。

| 缺失率 | Core-40 边际覆盖 | 联合覆盖 | 平均边际宽度 | 平均联合宽度 |
|---:|---:|---:|---:|---:|
| 0% | 90.60% | 90.53% | 1.3860 | 4.6172 |
| 30% | 90.71% | 90.69% | 1.3852 | 4.6590 |
| 50% | 90.54% | 90.99% | 1.3876 | 4.6814 |
| 70% | 90.70% | 91.07% | 1.4072 | 4.8038 |

## demo_cases_check

- Beer #2，核对 10 个区间，补测项命中缺失掩码 3/3。
- Beer #40，核对 10 个区间，补测项命中缺失掩码 3/3。
- Beer #223，核对 10 个区间，补测项命中缺失掩码 3/3。
- Beer #13，核对 10 个区间，补测项命中缺失掩码 3/3。
- Beer #220，核对 10 个区间，补测项命中缺失掩码 3/3。
Beer #223 双乙酰字段 {"observed": false, "is_missing_diacetyl_list": true, "oav_mean": null}

输入文件的 SHA-256 见 JSON。同一轮实验缺少跨文件运行标识，稳定快照不能单独证明所有文件来自同一运行。
