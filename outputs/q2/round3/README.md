# 联合优化的运行说明

Q1 基线为 fa9e6f8，Q2 基线为 9a50841。两个工作树使用各自的 shared 模块。锁定提交为 Q1 的 57573b5 和 Q2 的 0c79263。正式运行所用 Python、包版本、锁定文件指纹和保护分支核查保存在 [provenance.json](provenance.json)。不需要推送或合并分支。

## 数据和执行

在原仓库保留官方附件及 `.venv\Scripts\python.exe`。Q1 的忽略路径 `附件`、Q2 的忽略路径 `2026年MathorCup大数据挑战赛-赛道A复赛\附件` 都指向该原始附件目录。两个工作树均从自己的根目录运行命令，避免导入另一问的 shared。下例只写相应工作树的派生输出。

```powershell
$py = 'C:\Users\shell\Documents\Study\Mathorcup26_2\.venv\Scripts\python.exe'
$q1 = 'C:\Users\shell\.codex\worktrees\q1-opt-round3\Mathorcup26_2'
$env:PYTHONUTF8 = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:LOKY_MAX_CPU_COUNT = '1'
& $py -m q2.r3_cache 0 1 2 3 4
& $py -m q2.r3_screen
& $py -m q2.r3_screen2
& $py -m q2.r3_cache 0 1 2 3 4 --spectral --dir outputs/q2/_round3/spectral
& $py -m q2.r3_screen --spectral
& $py -m q2.r3_dev_ledger
& $py -m q2.r3_formal --workers 2
& $py -m q2.r3_case_evidence
& $py -m unittest discover -s tests -v *> outputs/q2/round3/unittest_full.txt
& $py -m q2.audit_q2_integrity --require-full-15-folds
& $py -m q2.r3_comparison
& $py -m q2.r3_cross --q1 "$q1/outputs/q1"
& $py -c "from q2 import r3_formal as m; m.WORK=m.WORK.parent/'independent'; m.run_one(2)"
& $py -m q2.r3_replay
& $py -m q2.r3_environment --q1-root $q1
& $py -m q2.r3_report --q1-root $q1
& $py -m q2.plot_q2_figures
& $py -m q2.plot_round2_industrial
& $py -m q2.r3_cross_plot
& $py -m q2.r3_figures --q1-root $q1
& $py -m q2.r3_bundle --q1-root $q1
```

## 训练、比较与退回

正式的六个模型行是 B0、A1、Full、A3、Full_ResMAE、Tabular_MAE。三次重复的测试酒逐一核验。每折 0% 缺失评一次，另外三档各用五个合同掩码。共有 1,440 个模型－折－掩码记录。Full 与 A3 的逐酒预测压缩存储在 heldout_predictions.npz，允许从原附件独立重算点指标。A1 以及两个可选 MAE 对照同样限定图的训练域。附件 2 的历史社区只用于指定两种仪器掉线压力测试要删去哪些通道，不参与拟合。弱于旧全图的结果也保留。

- 保留在当前训练折的秩相关矩阵上做固定低秩收缩，内层验证折与 Copula 自身调参的子折也分别估计。Rep-0 的 70% 缺失 Core-40 R² 从严格 A3 的 0.2460 到 0.2487。点风格采用 25% 化学秩核，按外折训练酒的分组 OOF 预测拟合温度。感官均值在 MCAR 下保持原组合，基础理化场景加入 25% 专用估计。
- 根据连续感官阈值附近的强度训练辅助缺陷概率。完整谱的主概率沿用稀疏缺陷头，观测缺失率达到 20% 时加入 25% 辅助估计。实际权重仅取决于该行可观测性。开发时此路线改善了缺失档 PR-AUC 和 Brier，部分 ROC-AUC 下降。50% 权重进一步损害完整谱的排序，未采用。
- 按预测风格回代各类的感官均值和缺陷发生率，使多数 MCAR 档点预测变差，退回。仅用辅助核独立分流会使 Rep-0 的 70% 缺失绿灯 FNR 达到 13.26%，也退回。记录分别在 screen_prior.csv、screen_triage.csv。
- 最终区间、RAPS、分流由与主点模型分开的校准模型产生。每个外折按缺陷并集分层，120 个 proper-fit ID 和 80 个 calibration ID 严格互斥。一款酒的所有缺失视图跟随同一 ID。校准酒不参与该模型的尺度、图、分类器、RAPS 参数、局部尺度或风险打分函数拟合。基础化验场景用校准酒的同类整块遮罩定区间，另外三种仪器压力场景仍落入最近 MCAR 档。
- 在独立校准未放宽时，Rep-0 完整谱的边际／联合覆盖为 89.59%／89.20%。锁定 1.04 倍边际半宽和 1.08 倍联合半宽后分别为 90.73%／92.00%，宽度代价也纳入门槛。主点模型使用全部外折训练酒，交付的预测区间包含独立校准区间及主点估计。分流和展示概率的打分函数不同。案例 JSON 的 p_union_reported 是主概率，p_union_noisy_or 是其分量，score_for_triage 用于绿黄红分流。
- [lock.json](lock.json) 事先规定全 Q2 退回条件。两次确认重复若任一 MCAR 档联合覆盖不足 90%，就整体不采纳该候选。总覆盖、宽度、仪器覆盖、绿灯、测试与审计也有固定要求。[acceptance.json](acceptance.json) 记录各门槛的布尔判定。通过门槛不代表每个性能指标都改善。

[候选台账](candidate_decisions.csv)保留每个路线上 Rep-0 的值、对照和决定。screen_* 和 spectral_screen_* 为同折同掩码筛选明细。部分设计先按任务拆开筛选，再按预先确定的权重组合，正式 Rep-0 重跑未用于回选。Q1 同类记录保存在 Q1 工作树的 outputs/q1/round3。

## 证据边界

旧 Full 和题面提供的全样本相关图相同。严格 2×2 的旧代对照使用旧点预测头，却必须在留一训练酒内重建图，并隔离校准酒。旧图公布的三个原配方结果作为历史参照单独保存。外折覆盖、FNR 与三款酒的前后区间不提供外部酒厂或真实干预的保证。

## 交付入口

[联合报告](JOINT_REPORT.md)包含全指标和确认重复。[七页矢量图](figures.pdf)和[逐页检查](figure_review.md)单独可读。证据包包括两个工作树的模型、复现和测试代码、合同文件快照、候选及正式输出。两代历史代码和已发布表可在 baselines 目录独立检查。包内 SHA256SUMS.json 记录每个文件的字节数和 SHA-256，包的外部指纹在 round3_evidence.zip.sha256。官方原始附件、虚拟环境、临时分片及论文正文不打包。历史数据表从两个本地基线提交读取，重新执行需保留该 Git 历史。
