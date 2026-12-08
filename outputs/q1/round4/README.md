# Q1 Round 4 复验与复现

本分支由 597aaa1 建立。729234e 保存了仅用 Rep-0 选择的模型、配方和整任务退回判据。[验收](acceptance.json)、[逐重复对照](repeat_comparison.csv)、[地板与非地板误差](residual_strata.csv)、[候选决定](model_ledger.csv)及[配方政策比较](recipe_ledger.csv)是主证据。原 45 个单模型对照和 Round 3 的九行均保留在主表中。

苹果味是最明确的确认收益。甜感的 35% 味觉比值核在开发中胜出，两个确认重复的 R² 都低于相应 Round 3。卷心菜味的平滑目标降低地板酒的 MAE，同时进一步低估 20 款非地板酒。苦度的确认方向也不一致。各指标保留原值，未按确认结果回选。全任务通过预设的平均 R²、区间覆盖、化学与数值护栏。

## 复现

从本工作树根目录使用原仓库的 `.venv/Scripts/python.exe`，令 `OMP_NUM_THREADS`、`OPENBLAS_NUM_THREADS`、`MKL_NUM_THREADS` 和 `LOKY_MAX_CPU_COUNT` 各为 1，`PYTHONUTF8=1`。官方附件保持在原位置，通过本树忽略的 `附件` 目录访问。两个分支各用自己的 shared。以下命令中的 python 表示上述解释器。

```powershell
python -m q1.r4_experiment dev
foreach ($policy in 'risk_micro','risk_mild','risk_low','risk_medium','risk_high') {
  python q1/04_counterfactual_recipes.py --policy $policy --out-dir "outputs/q1/round4/$policy"
}
# 封存的 lock.json 已存在时直接开始正式运行。r4_lock 拒绝覆盖既有锁。
python -m q1.r4_experiment formal
python q1/04_counterfactual_recipes.py
python -m q1.r4_verify
python -m q1.r4_replay
python -m q1.r4_entry_check
python -m unittest discover -s tests -v
```

三个正式配方文件与开发锁定版本逐字节一致。交叉复核所需的 Round 3 配方和 231 维谱在 [control](control)。[各训练折的源酒排除清单](recipe_training_ids.json)可核验八款低／无醇酒全部被排除。配方的全醇风险代理只用于候选筛选。对独立 Q2 裁判的结论以联合报告为准。独立重训 Rep-2 的所有点和区间精确重现。[重训记录](independent_replay.json)

新谱推断命令为 `python -m q1.round4_predict profiles.csv predictions.csv`。提供与附件 1 同名的化学列，保持原始存储尺度。输入存在 beer 列时，该酒会从参考训练集排除。

[原尺度推断入口复算](entry_check.json)覆盖 Rep-0 第一折全部 50 款留出酒、九个终点，最大差为 0。仅提交其中三行时，向量化运算因批大小产生的最大差为 4.44×10⁻¹⁶。
