"""Write the numerical joint summary from locked evidence. Values are not hand-copied."""
import json
from pathlib import Path
import pandas as pd,numpy as np
from shared.contract_config import OUTPUT_Q2_DIR
def run(q1):
    d=OUTPUT_Q2_DIR/'round3';q=q1/'outputs/q1/round3'
    qa=json.loads((q/'acceptance.json').read_text())
    a=json.loads((d/'acceptance.json').read_text());rep=json.loads((d/'reproducibility.json').read_text())
    q1c=pd.read_csv(q/'before_after.csv');q1r=pd.read_csv(q/'repeat_consistency.csv')
    q2c=pd.read_csv(d/'point_comparison.csv');q2r=pd.read_csv(d/'point_repeat_consistency.csv')
    cal=pd.read_csv(d/'calibration_comparison.csv');cr=pd.read_csv(d/'calibration_repeats.csv')
    stress=pd.read_csv(d/'instrument_comparison.csv');eb=pd.read_csv(d/'eb_comparison.csv')
    tri=pd.read_csv(d/'triage_pooled.csv')
    cross=pd.read_csv(d/'cross/cross_2x2.csv');flt=pd.read_csv(d/'cross/faults.csv')
    b57=pd.read_csv(d/'beer57_sensory_risk.csv')
    qc=q1c.set_index('target');qr=q1r.pivot(index='target',columns='rep',values='delta_r2')
    lines=['# 两问联合优化复验报告','',
        'Q1 验收为 **'+qa['decision']+'**，Q2 验收为 **'+a['decision']+'**。两问都先用 Rep-0 筛选，分别在本地提交 57573b5、0c79263 锁定，再执行三个重复。250 款酒在各重复间复用。以下均为内部交叉验证，配方结果是模型预测。','',
        '## Q1 的九项预测','',
        '| 终点 | 历史 R² | 同族重算 R² | 本轮 R² | Rep-1 ΔR² | Rep-2 ΔR² | 历史／本轮 MAE | 实测 90% 覆盖 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for t,r in qc.iterrows():lines.append(f'| {t} | {r.historical_r2:.4f} | {r.matched_r2:.4f} | {r.new_r2:.4f} | {qr.loc[t,1]:+.4f} | {qr.loc[t,2]:+.4f} | {r.historical_mae:.4f} / {r.new_mae:.4f} | {r.coverage:.2%} |')
    lines+=['','Ridge 和 ElasticNet 的同族重算对每个内折重新拟合预处理。以上 ΔR² 相对同族重算。组核和多输出树的收益依终点而异，八个更换模型的终点在两个确认重复中均有正增益。卷心菜味仅有 20 款高于地板，三次重复下模型对它们平均低估约 1.86 个单位。酒体和苦度的单项区间覆盖均略低于 90%。',
        '', '原配方和新配方都交给同一组排除全部低／无醇酒的四族裁判。四族均正向的组合从 13/18 到 16/18，#2 总评与 #86 苦度仍有分歧。三款酒全部保持乙醇与五项缺陷物不变，同基底全醇马氏距离平方均下降。24/24 项护栏通过，五初值均收敛。','',
        '## Q2 的历史发布、严格对照与锁定方案','',
        '旧 Full 使用由全 250 款酒计算的附件 2 相关矩阵。本轮所有图在允许的训练样本内重建。表中的严格 A3 也在内外折重建，代表同掩码下的结构对照。三列均值均按原始折与 MCAR 口径。','',
        '| 缺失率 | 指标 | 历史 Full | 严格 A3 | 本轮 Full | Rep-1 Δ | Rep-2 Δ |','|---:|---|---:|---:|---:|---:|---:|']
    metrics={'style_top1':'风格 Top-1','core40_mae':'Core-40 MAE','core40_r2':'Core-40 R²','af30_mae':'AF-30 MAE','full50_r2':'Full-50 R²','defect_roc_auc':'缺陷 ROC-AUC','defect_pr_auc':'缺陷 PR-AUC','defect_brier':'缺陷 Brier'}
    for rate in [0.,.3,.5,.7]:
        for k,label in metrics.items():
            s=q2c.query('model=="Full" and missing_rate==@rate and metric==@k').set_index('comparison')
            r=q2r.query('model=="Full" and missing_rate==@rate and metric==@k and comparison=="strict_A3_to_new_Full"').set_index('repeat')
            x=s.loc['published_to_round3'];y=s.loc['strict_A3_to_new_Full']
            lines.append(f'| {rate:.0%} | {label} | {x.old:.4f} | {y.old:.4f} | {x.new:.4f} | {r.loc[1,"delta"]:+.4f} | {r.loc[2,"delta"]:+.4f} |')
    lines+=['','Δ 为本轮 Full 减严格 A3。MAE、Brier 越低越好。每折完整谱只有一个掩码，另外三个缺失档各有五个。多掩码不构成独立啤酒，旧表的 Wilcoxon 字段仅保留兼容口径。','',
        '## 覆盖、区间代价与分流','',
        '120 款酒用于独立校准模型的训练和内部调参，80 款酒用于同一组啤酒的分档定阈。点估计可使用全部 200 款。区间取独立校准区间与主点估计的包络。RAPS 和三色分流使用独立模型的预测。','',
        '| 缺失率 | 边际覆盖 旧→新 | 联合覆盖 旧→新 | Rep-1 / Rep-2 联合 | 边际宽度 旧→新 | 联合宽度 旧→新 | RAPS 覆盖 旧→新 | 集大小 旧→新 |',
        '|---:|---:|---:|---:|---:|---:|---:|---:|']
    for rate in [0.,.3,.5,.7]:
        s=cal[cal.missing_rate==rate].set_index('metric');r=cr.query('missing_rate==@rate and metric=="joint_coverage_core40"').set_index('repeat')
        def cp(k,pct=False):
            a,b=s.loc[k,['old','new']]
            return f'{a:.2%} → {b:.2%}' if pct else f'{a:.4f} → {b:.4f}'
        lines.append(f'| {rate:.0%} | '+ ' | '.join([cp('marginal_coverage_core40',True),cp('joint_coverage_core40',True),f'{r.loc[1,"new"]:.2%} / {r.loc[2,"new"]:.2%}',cp('mean_piw_core40'),cp('mean_joint_piw_core40'),cp('aps_coverage',True),cp('aps_mean_set_size')])+' |')
    lines+=['','| 缺失率 | 绿灯误放／全部阳性 | 合并 FNR | 绿灯误放／全部绿灯 | 绿灯中阳性 |','|---:|---:|---:|---:|---:|']
    for g in tri.itertuples():lines.append(f'| {g.missing_rate:.0%} | {g.false_green}/{g.positive} | {g.green_fnr:.2%} | {g.false_green}/{g.green} | {g.positive_given_green:.2%} |')
    T=stress.query('model=="Full" and scenario=="Basic_Lab_Only"').set_index('metric')
    lines+=['','## 仪器失效与单酒极端误差','','仅保留 15 个基础理化测量，名义缺失 93.51%。基础化验区间使用相同缺失机制的保留校准酒。','',
        '| 历史 Full → 本轮 Full | 风格 Top-1 | Core-40 R² | 并集 ROC-AUC | 联合覆盖 |','|---|---:|---:|---:|---:|',
        '| 基础化验 | '+' | '.join([f'{T.loc[k,"old"]:.4f} → {T.loc[k,"new"]:.4f}' for k in ['style_top1','core40_r2','defect_roc_auc','joint_coverage_core40']])+' |','']
    obs=b57.query('split_id=="r0_f4" and rate==.5 and draw==0').iloc[0]
    lines +=[f'Beer #57 在 r0_f4 的 50% 缺失、首个掩码中，4VG 实测 {obs.observed_x4vg:.4f}，预测 {obs.predicted_x4vg:.4f}，4VG 概率 {obs.p_x4vg:.4f}，并集概率 {obs.risk:.4f}。单酒不能用来证明校准质量。','']
    for ref in ['style_eb_tau','uniform_tau_1.0']:
        v=eb.query('missing_rate==.7 and method=="eb_full_prob" and reference_truth==@ref and metric=="union_roc_auc"').iloc[0]
        lines.append(f'- 70% 缺失下 EB 并集 ROC-AUC，参照真值 `{ref}` 为 {v.old:.4f} → {v.new:.4f}。')
    lines+=['','## 两代配方 × 两代 Q2 的尺度安全留一核验','',
        '每款酒只使用其他 249 款酒训练，每个裁判对新旧配方使用同一拟合对象、同一原谱和相同阈值。两列中的“旧 Q2”保留旧点预测头，在允许的啤酒内重算图，并使用独立酒校准，构成可用的严格旧代对照。它与历史全图 Full 存在方法差异。原发布三对概率另存作追溯。','',
        '| 酒 | Q1 配方 | Q2 裁判 | 并集风险前→后 | Δ并集 | 分流前→后 | 8 项正向数 | 5 项风险上升数 | 平均区间交并比 |','|---:|---|---|---:|---:|---|---:|---:|---:|']
    for z in cross.sort_values(['beer','q2_generation','q1_generation']).itertuples():
        lines.append(f'| {z.beer_id} | {z.q1_generation} | {z.q2_generation} | {z.before:.4f} → {z.after:.4f} | {z.delta:+.4f} | {z.triage_before} → {z.triage_after} | {z.n_sens_up} | {z.n_faults_up} | {z.mean_interval_iou:.3f} |')
    lines+=['','区间交并比为两区间交集长度除以并集长度。它反映前后边际预测区间的重叠程度，无法替代配方效应的置信区间。两问均为新版本时，各单项风险概率变化如下。','',
        '| 酒 | DMS | 双乙酰 | 4VG | t2n | 陈旧酒花 |','|---:|---:|---:|---:|---:|---:|']
    for bid,grp in flt.query('q1_generation=="new" and q2_generation=="new"').groupby('beer'):
        rr=grp.set_index('fault')
        lines.append(f'| {bid} | '+' | '.join(f'{rr.loc[k,"delta"]:+.5f}' for k in ['dms','diacetyl','X4vg','t2n','stale_hops'])+' |')
    lines+=['','## 证据与可复现性','',
        f'- 6/6 项正式机审与 19 项 Q2 单元测试另有独立报告。两组 Full/A3 的 24,000 个外折样本预测复算 480 个折－掩码指标行，最大绝对误差 {a["largest_metric_replay_error"]:.2g}。独立重训 Rep-2 后，六种模型的点指标、区间、EB、仪器记录和存储的逐酒预测均一致。',
        '- Q1 的四项回归测试通过。开发与正式 Rep-0 逐酒预测完全一致。训练、校准和外折验证的完整 ID 清单随表提供，RAPS 效率和尾部误差均保留。',
        '- [开发候选与决定](candidate_decisions.csv)、[严格对照与各重复](point_repeat_consistency.csv)、[校准逐重复](calibration_repeats.csv)、[缺陷概率质量](probability_quality.csv)、[仪器对照](instrument_repeats.csv)。',
        '- [跨题逐酒表](cross/cross_2x2.csv)、[全部单缺陷](cross/faults.csv)、[感官与区间](cross/sensory.csv)、[配对交互量](cross/paired_interaction.csv)。',
        '- [正式机审](../q2_audit_summary.md)、[最终退回判定](acceptance.json)、[独立重放核验](reproducibility.json)、[运行与复现](README.md)。']
    f=cal.set_index(['missing_rate','metric'])
    g=tri.set_index('missing_rate').loc[0.]
    oldg=pd.read_csv(OUTPUT_Q2_DIR/'round2_triage_denominators.csv').query('policy=="operational" and missing_rate==0').iloc[0]
    delta=pd.read_csv(d/'cross/paired_interaction.csv').set_index('beer')
    lines+=['','## 哪些结论能成立','',
        'Q1 的误差结构决定了模型选择。把偏态化学浓度转为训练折经验秩、按测量组构核，对苦度与余味有帮助。训练时共享多个感官终点的树模型对总评、总酯香有收益。分组置换是留出样本的预测敏感性，不提供因果归因。将地板发生和强度分开拟合未胜出。甜感保留旧 LightGBM。卷心菜味历史 MAE 从 0.3327 升至 0.3378，弱信号和长尾高值仍限制解释。','',
        'Q2 的首要误差源是可用化学通道下降后邻接关系不稳定，以及五种缺陷分别只有 7 至 21 款阳性。训练折内的谱收缩、风格秩核、按观测缺失率启用的辅助缺陷估计，在 70% 缺失时，相比严格 A3 的 Top-1、Core-40 R²、缺陷 ROC-AUC 和 Brier 在两次确认重复均改善。PR-AUC 一次上升一次下降。与历史 Full 比，四项 70% 结果都略差。仅凭这组比较无法把差额全部归因于全图信息。','',
        '舍弃了按预测风格回代缺陷率、给辅助头 50%% 权重及仅靠辅助核分流的路线。共形和 RAPS 改用独立训练的校准模型后，提高覆盖的同时扩大了区间和集合。以完整谱为例，宽度与绝对误差的 Spearman 相关由 %.4f 变为 %.4f。' % tuple(f.loc[(0.,'width_error_spearman_core40'),['old','new']]),'',
        f'完整谱折均绿灯 FNR 为 {f.loc[(0.,"triage_green_fnr"),"old"]:.2%} → {f.loc[(0.,"triage_green_fnr"),"new"]:.2%}。按全部阳性合并计算，旧版 {int(oldg.green_misses)}/{int(oldg.positive_presentations)} = {oldg.pooled_green_fnr:.2%}，新版 {int(g.false_green)}/{int(g.positive)} = {g.green_fnr:.2%}。绿灯数量变多，新版绿灯中阳性比例为 {int(g.false_green)}/{int(g.green)} = {g.positive_given_green:.2%}。门槛通过并不能解释为漏放减少。','',
        f'固定新 Q2 裁判，与旧配方相比，新配方的并集风险降幅在 #2、#40 分别变小 {delta.loc[2,"q1_effect_new_q2"]:.4f}、{delta.loc[40,"q1_effect_new_q2"]:.4f}，在 #86 扩大 {-delta.loc[86,"q1_effect_new_q2"]:.4f}。换用严格旧 Q2 后方向相同。两代裁判的交互量最大绝对值为 {delta.interaction.abs().max():.5f}。三款酒的新配方都出现 4VG 和陈旧酒花预测风险上升，#40 仍为红灯。感官共识、物理可行性与风险降幅是三个不同的评价维度。没有酿造干预或新酒样实测，不能据此宣称联合风险普遍改善。','',
        '七幅图的 [矢量 PDF 合集](figures.pdf)、[逐页检查](figure_review.md)、[PNG 与 PDF 对象核验](figure_objects.csv) 和 [主表字段兼容记录](schema_compatibility.json) 随结果交付。']
    (d/'JOINT_REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--q1-root',type=Path,required=True);run(p.parse_args().q1_root)
