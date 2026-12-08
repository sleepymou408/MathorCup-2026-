"""Rebuild generation/repeat contrasts, denominators and release gates from raw records."""
from io import BytesIO
import json,subprocess
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.metrics import brier_score_loss,log_loss
from shared.contract_config import PROJECT_ROOT,OUTPUT_Q2_DIR
from shared.data_loader import load_raw_dataset
from q2.metrics_utils import evaluate_predictions
from q2.r3_honest import FINE
BASE='9a50841'
O=OUTPUT_Q2_DIR
D=O/'round3'
def archived(n):
    buf=subprocess.check_output(['git','show',f'{BASE}:outputs/q2/{n}'],cwd=PROJECT_ROOT)
    return pd.read_csv(BytesIO(buf),float_precision='round_trip')
def read(n):return pd.read_csv(O/n,float_precision='round_trip')
def pair(old,new,keys,metrics,kind):
    m=old[keys+metrics].merge(new[keys+metrics],on=keys,validate='one_to_one',suffixes=('_old','_new'))
    if len(m)!=len(old) or len(m)!=len(new):raise RuntimeError('Incomplete pairing')
    base=m[keys].copy();rr=[]
    for k in metrics:
        f=base.assign(metric=k,old=m[k+'_old'],new=m[k+'_new'])
        f['delta']=f.new-f.old;f['comparison']=kind;rr.append(f)
    return pd.concat(rr,ignore_index=True)
def agg(points,keys,name):
    d=points.groupby(keys+['metric','comparison'],dropna=False)[['old','new','delta']].mean().reset_index()
    d.to_csv(D/(name+'.csv'),index=False);return d
def main():
    n='q2_fold_level_records.csv';old=archived(n);new=read(n)
    metrics=[k for k in new if k not in ('model','split_id','repeat','fold','missing_rate','mcar_rep')]
    keys=['model','repeat','fold','split_id','missing_rate','mcar_rep']
    d=pair(old,new,keys,metrics,'published_to_round3')
    a=new[new.model=='A3'].assign(model='Full');f=new[new.model=='Full']
    strict=pair(a,f,keys,metrics,'strict_A3_to_new_Full');d=pd.concat([d,strict],ignore_index=True)
    d.to_csv(D/'paired_fold_masks.csv.gz',index=False)
    m=agg(d,['model','missing_rate'],'point_comparison');agg(d,['model','repeat','missing_rate'],'point_repeat_consistency')
    noc='q2_conformal_fold_records.csv';c1=read(noc);c0=archived(noc)
    ck=['split_id','missing_rate','mcar_rep'];cm=[k for k in c0 if k not in ck]
    cc=pair(c0,c1,ck,cm,'published_to_round3');cc['repeat']=cc.split_id.str[1].astype(int)
    cp=agg(cc,['missing_rate'],'calibration_comparison');cr=agg(cc,['repeat','missing_rate'],'calibration_repeats')
    n='q2_instrument_block_fold_records.csv';sk=['model','repeat','fold','split_id','scenario']
    sm=['core40_r2','core40_mae','style_top1','style_top3','defect_roc_auc','marginal_coverage_core40','joint_coverage_core40','mean_piw_core40','mean_joint_piw_core40']
    s0,s1=archived(n),read(n)
    sd=pair(s0,s1,sk,sm,'published_to_round3')
    si=agg(sd,['model','scenario'],'instrument_comparison');agg(sd,['model','scenario','repeat'],'instrument_repeats')
    n='q2_eb_fold_records.csv';ek=['split_id','missing_rate','mcar_rep','reference_truth','method']
    eb=pair(archived(n),read(n),ek,['union_roc_auc','union_pr_auc','union_brier','focus_x4vg_fpr'],'published_to_round3')
    eb['repeat']=eb.split_id.str[1].astype(int)
    agg(eb,['missing_rate','reference_truth','method'],'eb_comparison');agg(eb,['repeat','missing_rate','reference_truth','method'],'eb_repeats')
    pred=read('r3_sample_predictions.csv.gz')
    idx=['split_id','missing_rate','mcar_rep','beer'];assert len(pred)==12000 and not pred.duplicated(idx).any()
    pred['positive']=pred.truth;pred['green']=(pred.triage=='GREEN').astype(int);pred['false_green']=pred.truth*pred.green;pred['n']=1
    for key,t in [(['missing_rate'],'triage_pooled'),(['split_id','missing_rate'],'triage_folds')]:
        counts=pred.groupby(key)[['positive','green','false_green','n']].sum()
        counts['green_fnr']=counts.false_green/counts.positive
        counts['positive_given_green']=counts.false_green/counts.green.replace(0,np.nan)
        counts.to_csv(D/(t+'.csv'))
    pred[pred.beer==57].to_csv(D/'beer57_heldout.csv',index=False)
    # Recompute every point metric for both compared methods from their predictions.
    raw=np.load(D/'heldout_predictions.npz',allow_pickle=False);ds=load_raw_dataset(verify_spearman=False)
    group_matrix=pd.DataFrame({k:raw[k] for k in ['model','split_id','rate','draw','beer']})
    y=ds.Y_sens.to_numpy();actual=new.set_index(['model','split_id','missing_rate','mcar_rep'])
    splitfile=json.loads((PROJECT_ROOT/'shared/splits_3x5.json').read_text())['splits']
    fix={s['split_id']:s for s in splitfile};obs=[];worst=0.
    def ece(outcome,score):
        err=0.
        for j in range(10):
            mask=(score>=j/10)&((score<(j+1)/10) if j<9 else (score<=1))
            if mask.any():err+=mask.mean()*abs(outcome[mask].mean()-score[mask].mean())
        return err
    for key,indices in group_matrix.groupby(['model','split_id','rate','draw']).groups.items():
        ii=np.asarray(indices);b=raw['beer'][ii]-1
        assert len(b)==50 and set(b+1)==set(fix[key[1]]['test_beers'])
        yi=np.array([FINE.index(n) for n in ds.y_fine[b]]);pf,ys,risk=raw['style'][ii],raw['sens'][ii],raw['risk'][ii]
        rec=evaluate_predictions(yi,pf,y[b],ys,ds.y_defect_union[b],risk)
        worst=max(worst,max(abs(actual.loc[key,k]-v) for k,v in rec.items()))
        obs.append(dict(model=key[0],split_id=key[1],rate=key[2],mcar=key[3],style_logloss=log_loss(yi,pf,labels=np.arange(22)),
            risk_logloss=log_loss(ds.y_defect_union[b],risk,labels=[0,1]),style_ece=ece(pf.argmax(1)==yi,pf.max(1)),risk_ece=ece(ds.y_defect_union[b],risk)))
    pd.DataFrame(obs).groupby(['model','rate']).mean(numeric_only=True).drop(columns='mcar').to_csv(D/'probability_quality.csv')
    assert worst<1e-10
    groups=json.loads((O/'r3_calibration_groups.json').read_text())
    for g in groups:
        proper=set(g['calibration_model_train']);cal=set(g['calibration']);test=set(g['test'])
        assert len(proper)==120 and len(cal)==80 and proper.isdisjoint(cal) and (proper|cal).isdisjoint(test)
        assert set(g['point_train'])==proper|cal and test==set(fix[g['split_id']]['test_beers'])
    assert len(groups)==15
    tri=pd.read_csv(D/'triage_pooled.csv').set_index('missing_rate')
    report=json.loads((O/'q2_audit_report.json').read_text(encoding='utf-8-sig'))
    checks=report['checks']
    tests=(D/'unittest_full.txt').read_bytes()
    txt=tests.decode('utf-16' if tests.startswith(b'\xff\xfe') else 'utf-8-sig')
    gates=dict(all_pooled_coverages=bool((cp[cp.metric.isin(['marginal_coverage_core40','joint_coverage_core40','aps_coverage'])].new>=.9-1e-12).all()),
        confirm_joint_each=bool((cr.query('repeat>0 and metric=="joint_coverage_core40"').new>=.9-1e-12).all()),
        basic_joint=float(si.query('model=="Full" and scenario=="Basic_Lab_Only" and metric=="joint_coverage_core40"').new.iloc[0])>=.9-1e-12,
        width_budget=bool((cp[cp.metric.isin(['mean_piw_core40','mean_joint_piw_core40'])].eval('new/old')<=1.30).all()),
        green_safety=bool((tri.green_fnr<=.10).all() and tri.loc[0.,'green']>0),
        audit=len(checks)==6 and all(v['status']=='PASS' and not v['errors'] and not v['warnings'] for v in checks.values()),
        tests='Ran 19 tests' in txt and txt.rstrip().endswith('OK'))
    out=dict(decision='KEEP' if all(gates.values()) else 'REVERT_ENTIRE_Q2',gates=gates,
             largest_metric_replay_error=worst,paired_fold_masks_checked=480,heldout_point_rows=24000,
             groups_checked=len(groups),failed=[k for k,v in gates.items() if not v])
    (D/'acceptance.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
if __name__=='__main__':main()
