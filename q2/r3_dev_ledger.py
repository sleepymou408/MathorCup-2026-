"""Build small decision tables directly from the saved Rep-0 screen records."""
from pathlib import Path
import pandas as pd
from shared.contract_config import OUTPUT_Q2_DIR
D=OUTPUT_Q2_DIR/'round3'
def run():
    rows=[]
    for spectral,prefix in [(False,''),(True,'spectral_')]:
        g=pd.read_csv(D/(prefix+'screen_points.csv'),dtype={'rate':str})
        if set(g.fold)!=set(range(5)):raise ValueError('Missing dev folds')
        for (rate,w),v in g.groupby(['rate','weight']):
            basic=rate=='basic';r=1. if basic else float(rate)
            choices=dict(style=(.0 if basic else .25),sens=.25 if basic else 0.,risk=.25 if r>0 else 0.)
            stats={'style':['style_top1','style_top3'],'sens':['core40_r2','core40_mae'],'risk':['defect_roc_auc','defect_pr_auc','defect_brier']}
            baseline=g[(g.rate==rate)&(g.weight==0)]
            for task,keys in stats.items():
                for k in keys:
                    rows.append(dict(hypothesis='spectral_kernel' if spectral else 'kernel',task=task,rate=rate,
                        setting=w,decision='KEEP' if spectral and w==choices[task] else ('CONTROL' if not spectral and w==0 else 'REVERT'),
                        metric=k,value=v[k].mean(),within_graph_delta=v[k].mean()-baseline[k].mean(),folds=5))
    g=pd.read_csv(D/'screen_prior.csv',dtype={'rate':str})
    for (rate,w),v in g.groupby(['rate','weight']):
        for k in ['core40_r2','defect_roc_auc','defect_pr_auc','defect_brier']:
            base=g[(g.rate==rate)&(g.weight==0)][k].mean()
            rows.append(dict(hypothesis='style_prevalence',task='points',rate=rate,setting=w,decision='CONTROL' if w==0 else 'REVERT',metric=k,value=v[k].mean(),within_graph_delta=v[k].mean()-base,folds=5))
    g=pd.read_csv(D/'screen_honest_cal.csv',dtype={'rate':str})
    for (rate,w,j),v in g.groupby(['rate','fm','fj']):
        for k in ['marginal','joint','width','joint_width','raps','size']:
            rows.append(dict(hypothesis='independent_calibration',task='calibration',rate=rate,setting=f'{w:.2f}/{j:.2f}',
                decision='KEEP' if w==1.04 else 'REVERT',metric=k,value=v[k].mean(),folds=5))
    g=pd.read_csv(D/'screen_triage.csv',dtype={'rate':str})
    h=pd.read_csv(D/'screen_honest_triage.csv',dtype={'rate':str}).assign(policy='disjoint_backbone')
    for (rate,policy),v in pd.concat([g,h]).groupby(['rate','policy']):
        for k in ['green_rate','green_fnr','red_precision']:
            rows.append(dict(hypothesis='triage',task='triage',rate=rate,setting=policy,decision='KEEP' if policy=='disjoint_backbone' else ('CONTROL' if policy=='old' else 'REVERT'),metric=k,value=v[k].mean(),folds=5))
    pd.DataFrame(rows).to_csv(D/'candidate_decisions.csv',index=False)
if __name__=='__main__':run()
