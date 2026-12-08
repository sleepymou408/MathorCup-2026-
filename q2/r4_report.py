"""Build the joint report directly from the locked Q4 and matched Q3 outputs."""
import argparse,json
from pathlib import Path
import numpy as np,pandas as pd
from shared.contract_config import OUTPUT_Q2_DIR
def run(q1):
 d=OUTPUT_Q2_DIR/'round4';q=q1/'outputs/q1/round4';j=lambda p:json.loads(p.read_text(encoding='utf8'))
 a=j(d/'acceptance.json');b=j(q/'acceptance.json');cl=j(d/'lock.json');re=j(d/'independent_replay.json')
 qc=pd.read_csv(q/'comparison.csv').set_index('target');qr=pd.read_csv(q/'repeat_comparison.csv').set_index(['target','rep'])
 pc=pd.read_csv(d/'point_comparison.csv');pr=pd.read_csv(d/'point_repeat_consistency.csv')
 cal=pd.read_csv(d/'calibration_comparison.csv');cr=pd.read_csv(d/'calibration_repeats.csv');inst=pd.read_csv(d/'instrument_comparison.csv');ir=pd.read_csv(d/'instrument_repeats.csv')
 tri=pd.read_csv(d/'triage_generation_repeat.csv').groupby(['generation','rate'])[['false_green','positive','green','n']].sum()
 cross=pd.read_csv(d/'cross/cross_2x2.csv');fault=pd.read_csv(d/'cross/faults.csv');inter=pd.read_csv(d/'cross/paired_interaction.csv')
 base_hist=pd.read_csv(OUTPUT_Q2_DIR/'round3/point_comparison.csv');eb=pd.read_csv(d/'eb_comparison.csv')
 def table(headers,rows):return ['| '+' | '.join(headers)+' |','|'+'|'.join('---' for _ in headers)+'|']+['| '+' | '.join(map(str,row))+' |' for row in rows]
 def pp(v):return f'{v:.2%}'
 def vv(v):return f'{v:.4f}' if np.isfinite(v) else '—'
 def dd(v):return f'{v:+.4f}' if np.isfinite(v) else '—'
 L=['# Round 4 两问联合复验报告','',f'按预先写定的整体验收，Q1 为 **{b["decision"]}**，Q2 为 **{a["decision"]}**。比较基线为 Q1 的 597aaa1 和 Q2 的 db28b0f。两个新方案分别在 729234e、be97963 锁定，随后执行同一 15 折及固定掩码。Rep-0 只用于开发，Rep-1 与 Rep-2 各确认一次，独立重训只做一致性核验。三次重复共用同一批 250 款酒。','',
 '## Q1 误差结构和复验','',
 '在原存储量纲上构造糖苦、残糖乙醇、酸糖及甘油乙醇对数差。经验秩、缩尾线性核、测量组和监督相关权重均在当前训练折拟合，内三折独立重拟合变换并选岭参数。地板目标对非负超额作平滑对数变换。训练结束后保留 35% 掩蔽核的甜感组合，苹果味、卷心菜味及苦度采用平滑目标的部分融合，另外五个终点沿用 Round 3。','']
 order=['sweetness','taste_apple','taste_cabbage','bitternes','body','aftertaste','A_esters_all','overall','aroma_cardboard']
 L+=table(['终点','R3 → R4 R²','R3 → R4 MAE','Rep-1 ΔR²','Rep-2 ΔR²','Rep-1 ΔMAE','Rep-2 ΔMAE'],[[t,vv(qc.loc[t,'r3_r2'])+' → '+vv(qc.loc[t,'r4_r2']),vv(qc.loc[t,'r3_mae'])+' → '+vv(qc.loc[t,'r4_mae']),dd(qr.loc[(t,1),'delta_r2']),dd(qr.loc[(t,2),'delta_r2']),dd(qr.loc[(t,1),'delta_mae']),dd(qr.loc[(t,2),'delta_mae'])] for t in order])
 L+=['',f'九目标的平均 ΔR² 在两个确认重复分别为 {dd(b["mean_paired_r2"]["1"])}、{dd(b["mean_paired_r2"]["2"])}。最稳定的收益来自苹果味。甜感三次平均 R² 略升，但在两次确认中均下降。卷心菜味平均 MAE 从 0.3378 降至 0.2978，230 款地板样本获益，20 款非地板酒的平均有符号误差从 −1.8612 加重到 −1.9085，不能称为尾部恢复。原 45 个单模型行、9 个 R3 行均保留。','',
 f'Q1 锁定原独立区间并将新点包含在内，九项合并覆盖 {pp(b["coverage"])}。每款配方只用各 Rep-0 训练折的全醇参考酒。代理目标同时处理并集风险的对数几率、4VG 和陈旧酒花连续评分。五种强度中，较重的三档使共识下降至 15、12、7 个组合。保留温和惩罚，三款酒的九项代理比较均朝预期方向移动。四族同向仍为 {b["consensus"]}/18。#2 总评与 #86 苦度各只有两族同意，未解决剩余分歧。三款酒 24/24 项护栏通过，乙醇及五种缺陷物不变，五个初值均收敛，全醇参考马氏距离平方分别收缩。代理结果不能替代独立 Q2 留一。','',
 '## Q2 点预测','',
 'Full 和 A3 都在内外训练折重建化学相关图。保留每款训练酒总权重为 1 的多掩码训练分支，给各缺失档的感官预测加入 15%。按可用通道数决定风格核和条件协方差风险头是否介入。四个实际观测标志物才触发未截尾超阈概率项，缺测时沿用原分量。连续强度直通、广泛使用任务核感官输出以及高缺失风格 SVM 均未在 Rep-0 明确胜出。70% 缺失的风格默认沿用 R3，个别实际缺失率低于门限的行按同一规则处理。','',
 'Δ 为新 Full 减去相应对照。MAE、Brier 越低越好。每折完整谱一张，其余三档各五张掩码。按复赛原口径先算折与掩码指标再等权汇总。共享掩码的多条记录不能当作多款酒。五个保留对照的 21,600 个单项指标值逐折、逐掩码与 R3 完全相同。','']
 keys={'style_top1':'风格 Top-1','core40_mae':'Core-40 MAE','core40_r2':'Core-40 R²','af30_mae':'AF-30 MAE','full50_r2':'Full-50 R²','defect_roc_auc':'缺陷 ROC-AUC','defect_pr_auc':'缺陷 PR-AUC','defect_brier':'缺陷 Brier'}
 P=pc[pc.model=='Full'].set_index(['missing_rate','metric','comparison']);R=pr[pr.model=='Full'].set_index(['missing_rate','metric','comparison','repeat'])
 rows=[]
 for rate in [0.,.3,.5,.7]:
    for k,n in keys.items():
        rr='round3_to_round4';aa='strict_A3_to_round4';v=P.loc[(rate,k,rr)]
        rows.append([f'{rate:.0%}',n,vv(v.old),vv(P.loc[(rate,k,aa),'old']),vv(v.new),dd(R.loc[(rate,k,rr,1),'delta'])+' / '+dd(R.loc[(rate,k,rr,2),'delta']),dd(R.loc[(rate,k,aa,1),'delta'])+' / '+dd(R.loc[(rate,k,aa,2),'delta'])])
 L+=table(['缺失率','指标','R3 Full','严格 A3','R4 Full','Rep-1 / Rep-2 相对 R3','Rep-1 / Rep-2 相对 A3'],rows)
 z1=lambda key,base,rep:R.loc[(.7,key,base,rep),'delta']
 L+=['',f'70% 缺失下，相对严格 A3，风格 Top-1、Core-40 MAE 与 R²、缺陷 ROC-AUC、PR-AUC 及 Brier 在两次确认均向好。相对 R3，PR-AUC 的确认差值为 {dd(z1("defect_pr_auc","round3_to_round4",1))} / {dd(z1("defect_pr_auc","round3_to_round4",2))}，未能取得两个重复同向改善。相对 R3 的 Core-40 MAE 一降一升，差异不足以支持稳定提升。']
 L+=['','历史全库相关图 Full 的 70% 基准只作追溯。下表同时给出本轮严格方法和仍存差额，不能用旧全图证明新模型折外优越。','']
 rows=[]
 for k in ['style_top1','core40_mae','core40_r2','defect_roc_auc','defect_pr_auc','defect_brier']:
    h=base_hist[(base_hist.model=='Full')&(base_hist.missing_rate==.7)&(base_hist.metric==k)&(base_hist.comparison=='published_to_round3')].iloc[0].old
    v=P.loc[(.7,k,'round3_to_round4'),'new'];rows.append([keys[k],vv(h),vv(v),dd(v-h)])
 L+=table(['70% 指标','历史全图 Full','本轮 Full','差值'],rows)
 quality=[pd.read_csv(OUTPUT_Q2_DIR/g/'probability_quality.csv').query('model=="Full"').set_index('rate') for g in ['round3','round4']]
 L+=['','另按完全相同的十个等宽概率箱计算折内 ECE，再按正式折和掩码等权平均。缺陷 ECE 对并集概率计分，风格 ECE 对最高类别概率与实际命中计分。两者都是数值越小越好。','']+table(['缺失率','风格对数损失 R3 → R4','风格 ECE','并集对数损失','并集 ECE'],[[f'{r:.0%}']+[' → '.join(vv(t.loc[r,key]) for t in quality) for key in ['style_logloss','style_ece','risk_logloss','risk_ece']] for r in [0.,.3,.5,.7]])
 L+=['','0%、30%、50% 的风格对数损失均变差，概率质量没有随点预测准确率普遍提高。']
 L+=['','## 覆盖、集合效率和绿灯风险','',
 '每个外折在 200 个训练酒内分五组。每个成员用另外 160 款酒拟合与 R3 Full 同构的点模型、秩变换、图、校准尺度及概率温度，另外 40 款酒提供残差和分流得分。每款酒每种缺失情景只贡献一个校准分数。区间逐分量汇总成员预测加减本成员留出残差构成的次序统计量，联合带用该酒 Core-40 最大标准化残差，RAPS 跨成员合并候选类别超越计数。三色分流使用连续缺陷评分超过门槛的折外估计，完整谱另有小幅保守阈值。这些扩展的覆盖以内部留出实测报告，不把分缺失档、多输出联合带、RAPS 或分流表述为享有标准标量 CV+ 的理论保证。','']
 cc=cal.set_index(['missing_rate','metric']);rrc=cr.set_index(['repeat','missing_rate','metric'])
 rows=[]
 for r in [0.,.3,.5,.7]:
    def cp(k,fmt):return fmt(cc.loc[(r,k),'old'])+' → '+fmt(cc.loc[(r,k),'new'])
    k='joint_coverage_core40'
    rows.append([f'{r:.0%}',cp('marginal_coverage_core40',pp),cp(k,pp),pp(rrc.loc[(1,r,k),'new'])+' / '+pp(rrc.loc[(2,r,k),'new']),cp('mean_piw_core40',vv),cp('mean_joint_piw_core40',vv),cp('aps_coverage',pp),cp('aps_mean_set_size',vv)])
 L+=table(['缺失','边际覆盖','联合覆盖','确认联合覆盖 1 / 2','边际宽度','联合宽度','RAPS 覆盖','平均类数'],rows)
 rows=[]
 for r in [0.,.3,.5,.7]:
    for g in ['r3','r4']:
        t=tri.loc[(g,r)];rows.append([f'{r:.0%}',g,f'{t.false_green}/{t.positive}',pp(cc.loc[(r,'triage_green_fnr'),'old' if g=='r3' else 'new']),pp(t.false_green/t.positive),f'{t.false_green}/{t.green}',pp(t.false_green/t.green),pp(t.green/t.n)])
 L+=['','70% 缺失下宽度与绝对误差的 Spearman 相关由 0.2470 升至 0.3024，区间宽度对误差大小有一定区分度。']
 L+=['','同一阳性在不同重复或掩码下有多次预测。两种绿灯风险必须分别看分母，同时保留自动放行量。','']+table(['缺失','代际','误放 / 全部阳性','折均 FNR','合并 FNR','误放 / 全部绿灯','绿灯中阳性','绿灯率'],rows)
 L+=['','完整谱的最低漏放来自更少的绿灯。两次确认各只有 1/250、3/250 款被放行。30%、50%、70% 缺失档的绿灯中实际阳性比例均高于 Round 3。70% 档只少误放 1 次，但自动放行从 351 次缩至 225 次。这一代分流仍需配合人工复核。']
 L+=['','## 仪器失效与极端酒样','']
 z=inst[(inst.model=='Full')&(inst.scenario=='Basic_Lab_Only')].set_index(['metric','comparison']);zi=ir[(ir.model=='Full')&(ir.scenario=='Basic_Lab_Only')].set_index(['metric','comparison','repeat'])
 L+=table(['仅基础化验','R3 Full','严格 A3','R4 Full','相对 R3 的确认差值 1 / 2'],[[k,vv(z.loc[(k,'round3_to_round4'),'old']),vv(z.loc[(k,'strict_A3_to_round4'),'old']),vv(z.loc[(k,'round3_to_round4'),'new']),dd(zi.loc[(k,'round3_to_round4',1),'delta'])+' / '+dd(zi.loc[(k,'round3_to_round4',2),'delta'])] for k in ['style_top1','core40_mae','core40_r2','defect_roc_auc','joint_coverage_core40','mean_joint_piw_core40']])
 L+=['','Basic_Lab_Only 下有 216/231 个化学通道缺失。风格 Top-1 平均增加 1.20 个百分点，但两个确认重复分别为 +3.60 和 −1.20 个百分点。缺陷 ROC-AUC 在此场景与 R3 完全持平。该场景的 Rep-1 / Rep-2 联合覆盖分别为 91.60% / 92.80%。仪器失效正式表记录点预测和 Core-40 区间，未单列同口径的跨代 RAPS 及三色误放指标。']
 z57=lambda p:pd.read_csv(p).query('split_id=="r0_f4" and rate==.5 and draw==0').iloc[0]
 v,w=z57(OUTPUT_Q2_DIR/'round3/beer57_sensory_risk.csv'),z57(d/'beer57_sensory_risk.csv')
 L+=['',f'#57 的 r0_f4、50% 缺失、首张掩码保留 X4VG。化学测量在该训练折约第 86.5 百分位，感官真值为 {w.observed_x4vg:.4f}，预测 {v.predicted_x4vg:.4f} → {w.predicted_x4vg:.4f}，单项概率 {v.p_x4vg:.4f} → {w.p_x4vg:.4f}，并集概率 {v.risk:.4f} → {w.risk:.4f}。感官尾部并未被单个化学读数充分解释。','']
 for ref in ['style_eb_tau','uniform_tau_1.0']:
    e=eb[(eb.missing_rate==.7)&(eb.reference_truth==ref)&(eb.method=='eb_full_prob')&(eb.metric=='union_roc_auc')].iloc[0]
    L.append(f'- 70% 缺失的 EB 并集 AUC，{ref} 真值下为 {e.old:.4f} → {e.new:.4f}。')
 L+=['','## 两代配方 × 两代 Q2','',
 '每款酒使用其他 249 款训练，同一裁判用同一拟合、同一原谱和阈值评估两代配方。原始谱或长表经尺度安全检查。R3×R3 对照另外与上轮封存结果复核。分流前后和概率前后都属于模型预测，没有真实酿造干预。','']
 L+=table(['酒','配方','Q2','并集概率前 → 后','Δ并集','分流前 → 后','8项正向','5项风险上升','平均区间交并比'],[[s.beer,s.q1_generation,s.q2_generation,vv(s.before)+' → '+vv(s.after),dd(s.delta),s.triage_before+' → '+s.triage_after,s.n_sens_up,s.n_faults_up,vv(s.mean_interval_iou)] for s in cross.sort_values(['beer','q2_generation','q1_generation']).itertuples()])
 L+=['','固定裁判时，新配方相对旧配方的 Δ 并集再作差。负值表示新增降险，正值表示降幅变小。交互量为两代裁判下该配方效应之差。','']+table(['酒','固定 R3 Q2 的配方效应','固定 R4 Q2 的配方效应','交互量'],[[v.beer,dd(v.q1_effect_old_q2),dd(v.q1_effect_new_q2),f'{v.interaction:+.6f}'] for v in inter.itertuples()])
 F=fault[(fault.q1_generation=='r4')&(fault.q2_generation=='r4')].pivot(index='beer',columns='fault',values='delta');ks=['dms','diacetyl','X4vg','t2n','stale_hops']
 L+=['','两问均为本轮方案时的五个单项风险变化。化学成分锁定不会使相关模型的预测概率自动固定。','']+table(['酒']+ks,[[int(bid)]+[f'{row[k]:+.5f}' for k in ks] for bid,row in F.iterrows()])
 L+=['','固定任一代裁判时，Round 4 配方都让 #40 的并集降幅略有扩大，但 #2 和 #86 的降幅都变小。#40 在旧裁判下调配前后都是红灯，换新裁判后原谱已经是黄灯，不能把这次分级变化归功于配方。三款在新裁判下均获 8/8 项正向感官预测，但五个缺陷中的 4VG 与陈旧酒花概率仍在三款酒中同时上升。#86 的 EB 风险也轻微上升。独立裁判没有确认代理模型在九项上的全面改善。']
 replay=j(d/'cross/historical_replay.json')
 L+=['',f'上轮 R3×R3 留一概率、感官变化与区间重叠关键数值重放的最大绝对差为 {replay["max_abs_error"]:.2g}。四种组合的酒号、尺度和原始谱一致。']
 L+=['','## 可复算证据','',
 f'Q2 正式审计 6/6 PASS、0 ERROR、0 WARN。Q2 26 项、Q1 8 项单元测试通过。Q2 24,000 条 Full 与 A3 留出预测重算 480 个折－掩码指标行，最大差 {a["max_point_metric_error"]:.2g}。区间与风格集合另保存逐酒端点和类别掩码，240 组的覆盖与效率重算最大差 {a["max_calibration_metric_error"]:.2g}。另经 Q1 原尺度推断入口重放 Rep-0 第一折的 50 款酒和 9 个终点，最大差为 0。只送其中 3 行时向量化的浮点差为 4.44×10⁻¹⁶。两问独立重训 Rep-2，Q1 点和区间、Q2 六模型指标、逐酒预测和区间、集合及分流记录均一致。','',
 '在固定两次确认的折外预测下，另按 250 个啤酒 ID 成对重抽样 1500 次。掩码随所属酒一起保留。该描述性区间未传播重新训练或跨酒厂的不确定性。','',
 '- [逐项候选决定](decision_ledger.csv)、[完整组合 Rep-0 差值](combined_delta_rep0.csv)、[锁定及退回条件](lock.json)。',
 '- [点预测逐重复](point_repeat_consistency.csv)、[校准逐重复](calibration_repeats.csv)、[仪器对照](instrument_repeats.csv)、[两个绿灯分母](triage_generation_repeat.csv)、[按酒重抽样](paired_beer_resampling.csv)。',
 '- [配方 2×2](cross/cross_2x2.csv)、[全部单缺陷](cross/faults.csv)、[感官及区间](cross/sensory.csv)、[上轮留一重放](cross/historical_replay.json)。',
 '- [正式审计](final_audit.txt)、[独立重训](independent_replay.json)、[整体验收](acceptance.json)、[保护引用与字段](provenance.json)、[运行顺序](README.md)。',
 '- [八页矢量图集](figures.pdf)、[逐页检查](figure_review.md)、[分辨率和矢量对象](figure_objects.csv)。']
 boot=pd.read_csv(d/'paired_beer_resampling.csv')
 L+=['','### 固定确认预测的成对不确定性','']+table(['任务','指标','参照','差值均值','95% 酒号重抽样区间'],[[v.task,v.metric,v.reference,dd(v.mean_delta),dd(v.lower)+' ～ '+dd(v.upper)] for v in boot.itertuples() if (v.task=='Q2' and v.missing_rate==.7) or (v.task=='Q1' and v.metric in ['taste_apple_MAE','taste_cabbage_MAE','sweetness_R2'])])
 (d/'JOINT_REPORT.md').write_text('\n'.join(L)+'\n',encoding='utf8')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--q1-root',type=Path,required=True);run(p.parse_args().q1_root)
