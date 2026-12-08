# Q1 正式复验与配方安全记录

本地基线为 fa9e6f8，筛选锁定提交为 57573b5。输入只有附件 1 的化学向量。附件 4、7 提供训练终点，其他感官维度只作为多输出树的训练标签。对验证酒不提供感官或风格作为预测输入。附件 8 仅在配方程序中读取物理阈值工作表，图 3c 使用基线已有的事后对照表。原论文、官方数据、划分和合同常量均未改动。

## 怎样读结果

[前后对照](before_after.csv) 区分历史发布值与本环境严格重算的同族基线。Ridge 和 ElasticNet 的超参在训练折内部三折重选，每个内折单独拟合尺度和插补。二者可与此前的全训练折预处理加 GCV/CV 数值不同。每次重复先拼齐 250 个外折预测再算 R²、MAE、RMSE、Spearman，最后对三次重复等权。主交付表保留原 45 个模型行，另加九个 Round3 行。对应三次重复见 [逐重复对照](repeat_consistency.csv)。

[筛选台账](dev_decisions.csv) 列出每个端点和候选的基线、R²、MAE 差及五个折的 MSE 胜数。化学组核改善酒体、苦度和余味。酯香、总评获得的增量来自混合训练目标的树与提升树组合。零膨胀两阶段回归未入选，甜感仍使用原 LGBM。锁定后的同粗类内化学组置换显示，打乱基础理化组时，酒体、苦度、余味 MSE 各增约 0.053、0.087、0.060。卷心菜的缺陷标记组未显示稳定的正增量。置换改变联合分布，存在相关测量的替代解释，结果不可作发酵因果识别。[置换明细](postlock_group_permutation.csv)保留各折和两种置换范围。

独立区间模型用每个训练折的 130 款酒拟合经验秩、核及强度尺度，余下 70 款校准分位数。点模型可以使用全部 200 款训练酒。交付区间包含独立区间以及主点估计。名义覆盖 90%，逐目标实测见前后表，不能将合并覆盖解释为所有终点或所有严重度均达标。卷心菜味的 230 款地板酒和 20 款非地板酒分别列在 [误差分层](residual_strata.csv)。最高值为 11.318，是难以预测的极端论坛描述。

## 配方与裁判

旧配方冻结为输入。旧脚本把五个模型的预测取均值时，源酒会出现在其中四个训练集。本次所有配方政策及四族裁判都只用全醇训练酒。各训练子集分别拟合变换和插补，参考分布也排除全部八款低／无醇酒。目标酒的真实感官分值只用于优化后的描述。新目标保留酒体、余味、总评，同时惩罚 Ridge、PLS 对酯香和甜感的负向响应。树模型并未进入个体配方的数值目标，开发期用其结果比较了四种政策。三款酒不构成独立临床或生产样本。

原发布裁判的严格正向组合为 14/18；统一裁判重评冻结配方为 13/18，本轮为 16/18。普通目标重训为 15/18，同时加大酯香甜感权重为 12/18，加入五项缺陷代理惩罚为 13/18。仅保留 consensus 路线。每种政策各有配方、231 维向量、同裁判旧新比较及运行日志。两个剩余分歧为 #2 总评和 #86 苦度。校验以八个逐酒护栏检查、五初值全部成功、目标极差和最大标准化坐标极差为准。三份正式配方 CSV 与所选开发输出逐字节一致。[验收数据](acceptance.json)

## 复现顺序

在 Q1 工作树根使用原仓库的指定解释器。将官方附件目录作为本树忽略的 `附件` 目录访问。设置 `OMP_NUM_THREADS=1`、`OPENBLAS_NUM_THREADS=1`、`MKL_NUM_THREADS=1` 和 `PYTHONUTF8=1`。安装版本记录在 [环境与文件指纹](provenance.json)。下文的 `python` 指该解释器。

```powershell
python -m q1.round3_cv dev
python -m q1.r3_decisions
python -m q1.round3_calibration dev
# 可在各自输出目录重放 control、balanced、fault_aware、consensus
python q1/04_counterfactual_recipes.py --policy consensus --out-dir outputs/q1/round3/consensus
python -m q1.round3_cv formal
python -m q1.round3_calibration formal
python q1/04_counterfactual_recipes.py
python -m q1.r3_verify
python -m q1.round3_attribution
python -m unittest discover -s tests -v
```

对新化学谱的入口为 `python -m q1.round3_predict profiles.csv predictions.csv`。输入保留附件 1 的原始列顺序约定与物理存储尺度，可用 `--exclude-beers` 指定额外排除的训练酒。
