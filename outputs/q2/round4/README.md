# Round 4 联合证据与运行顺序

[联合报告](JOINT_REPORT.md)包含九个 Q1 终点、Q2 四档核心指标、两个确认重复相对 R3 与严格 A3 的差值、校准代价、缺陷极端案例和全部跨题配对。Q1、Q2 的基线为 597aaa1、db28b0f，锁定提交为 729234e、be97963。源码、输入、保护引用与测试环境见 [provenance.json](provenance.json)。未修改论文、附件、锁定划分、协议常量或 Round 3 分支。

## 模型与证据边界

- 开发只使用 Rep-0 的五个外折和合同掩码。每档随机缺失的五张掩码作为同一酒的不同观测。完整谱只评一张。正式对照为六个原模型行，Full 与 A3 都在内外训练折内重新建图，附件 2 历史社区仅用于规定仪器失效的删列集合。
- 每个外折内按啤酒分五组，每个成员独立拟合其 160 个训练酒的 Full 图、内层变换、温度及辅助头。其余 40 款酒提供这一成员的残差和分流打分。同一酒各缺失视图跟随相同成员分组。在同档内每个训练酒只贡献一个校准分数，各成员共享的训练样本不产生额外独立酒。主点仍使用全部 200 款酒。[15 折成员清单](../r3_calibration_groups.json)的字段名为兼容旧版保留，members 给出每个实际训练集和打分集。
- 边际带和联合带使用与成员对应的留出残差构造候选端点，再取有限样本次序统计量。局部尺度只从该成员训练域估计。联合带含边际带与主点。RAPS 采用跨成员计数，分流在训练酒的折外超阈风险上作 Mondrian 定阈。等宽残差参照也使用成员折外残差的合并分位数，以历史字段 plain_cp_* 保存。对这套分档、多输出、混合预测系统只报告实测覆盖。
- [退回条件](lock.json)先于两次确认。安全约束、覆盖门槛、70% 缺失的区间与集合效率、复算、独立重训与机审都纳入整体验收。主概率、Noisy-OR 分量和分流打分是三个不同字段。旧字段保留，交付案例另有 p_union_reported 和 score_for_triage。
- [点预测记录](heldout_predictions.npz)、[区间及类别集合](heldout_intervals.npz)按模型、折、掩码与 beer 对齐。按酒重抽样结果只描述固定折外预测，不包含拟合不确定性。

## Windows 复现

在 Q2 工作树根目录执行。官方附件仍放在原仓库。Q2 使用目录联接 2026年MathorCup大数据挑战赛-赛道A复赛，其下为附件目录。Q1 使用自己的顶层附件目录。Q1 的具体命令在另一个工作树的 outputs/q1/round4/README.md。复现时保留 Git 历史及对应基线，官方原始附件不随证据包分发。

```powershell
$py = 'C:/Users/shell/Documents/Study/Mathorcup26_2/.venv/Scripts/python.exe'
$q1 = 'C:/Users/shell/.codex/worktrees/q1-opt-round4/Mathorcup26_2'
$env:PYTHONUTF8 = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:LOKY_MAX_CPU_COUNT = '1'
$cache = 'outputs/q2/_round4/r3_spectral'
& $py -m q2.r3_cache 0 1 2 3 4 --spectral --dir $cache
& $py -m q2.r4_dev_inputs
& $py -m q2.r4_caldata --workers 2
& $py -m q2.r4_caldev --cache $cache
& $py -m q2.r4_pointdev --cache $cache
& $py -m q2.r4_pointdev --conditional --cache $cache
& $py -m q2.r4_pointdev --drop --cache $cache
& $py -m q2.r4_pointdev --margin --cache $cache
& $py -m q2.r4_screen_replay --cache $cache
& $py -m q2.r4_triage --legacy outputs/q2/_round4/r3_rep0_samples.csv.gz
& $py -m q2.r4_combined_dev --cache $cache
# 本交付已含 lock.json。首次开发的 r4_lock 拒绝重复写锁。
& $py -m q2.r4_formal --workers 3
& $py -m q2.r4_case_evidence
& $py -m unittest discover -s tests -v *> outputs/q2/round4/tests.txt
& $py -m q2.audit_q2_integrity --require-full-15-folds
& $py -m q2.r4_verify
& $py -c "from q2 import r4_formal as m; m.WORK=m.WORK.parent/'independent'; m.run_one(2)"
& $py -m q2.r4_replay
& $py -m q2.r4_verify --final
& $py -m q2.r4_cross --q1 "$q1/outputs/q1"
& $py -m q2.r4_beer_resampling --q1-root $q1
& $py -m q2.r4_provenance --q1-root $q1
& $py -m q2.plot_q2_figures
& $py -m q2.plot_round2_industrial
& $py -m q2.r4_cross_plot
& $py -m q2.r4_cost_plot
& $py -m q2.r4_figures --q1-root $q1
& $py -m q2.r4_report --q1-root $q1
& $py -m q2.r4_bundle --q1-root $q1
```

原始开发复用了上一轮严格谱收缩主干的五个 Rep-0 缓存，按锁定酒号和种子核验。上面的 r3_cache 可从原始数据重新生成。独立重训使用空白分片目录，不读正式拟合对象。证据包内附逐文件 SHA-256，外部另存 ZIP 指纹。
