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
BASE='db28b0f'
O=OUTPUT_Q2_DIR
D=O/'round4'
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
def main(final=False):
    n='q2_fold_level_records.csv';old=archived(n);new=read(n)
    metrics=[k for k in new if k not in ('model','split_id','repeat','fold','missing_rate','mcar_rep')]
    keys=['model','repeat','fold','split_id','missing_rate','mcar_rep']
    d=pair(old,new,keys,metrics,'round3_to_round4')
    controls=d[d.model!='Full'].delta.abs();assert len(controls)==21600 and controls.max()==0.
    a=new[new.model=='A3'].assign(model='Full');f=new[new.model=='Full']
    strict=pair(a,f,keys,metrics,'strict_A3_to_round4');d=pd.concat([d,strict],ignore_index=True)
    d.to_csv(D/'paired_fold_masks.csv.gz',index=False)
    m=agg(d,['model','missing_rate'],'point_comparison');agg(d,['model','repeat','missing_rate'],'point_repeat_consistency')
    noc='q2_conformal_fold_records.csv';c1=read(noc);c0=archived(noc)
    ck=['split_id','missing_rate','mcar_rep'];cm=[k for k in c0 if k not in ck]
    cc=pair(c0,c1,ck,cm,'round3_to_round4');cc['repeat']=cc.split_id.str[1].astype(int)
    cp=agg(cc,['missing_rate'],'calibration_comparison');cr=agg(cc,['repeat','missing_rate'],'calibration_repeats')
    n='q2_instrument_block_fold_records.csv';sk=['model','repeat','fold','split_id','scenario']
    sm=['core40_r2','core40_mae','style_top1','style_top3','defect_roc_auc','marginal_coverage_core40','joint_coverage_core40','mean_piw_core40','mean_joint_piw_core40']
    s0,s1=archived(n),read(n)
    sd=pair(s0,s1,sk,sm,'round3_to_round4')
    sd=pd.concat([sd,pair(s1[s1.model=='A3'].assign(model='Full'),s1[s1.model=='Full'],sk,sm,'strict_A3_to_round4')],ignore_index=True)
    si=agg(sd,['model','scenario'],'instrument_comparison');agg(sd,['model','scenario','repeat'],'instrument_repeats')
    n='q2_eb_fold_records.csv';ek=['split_id','missing_rate','mcar_rep','reference_truth','method']
    eb=pair(archived(n),read(n),ek,['union_roc_auc','union_pr_auc','union_brier','focus_x4vg_fpr'],'round3_to_round4')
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
    with np.load(D/'heldout_predictions.npz',allow_pickle=False) as f:raw={k:f[k] for k in f.files}
    ds=load_raw_dataset(verify_spearman=False)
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
        train,test=set(g['point_train']),set(g['test']);all_scores=[]
        assert len(train)==200 and not train&test and test==set(fix[g['split_id']]['test_beers'])
        assert len(g['members'])==5 and set(g['calibration'])==train
        for part in g['members']:
            t,c=set(part['train']),set(part['score']);assert len(t)==160 and len(c)==40 and not t&c and t|c==train
            all_scores+=part['score']
        assert len(all_scores)==len(set(all_scores))==200 and set(all_scores)==train
    assert len(groups)==15
    with np.load(D/'heldout_intervals.npz',allow_pickle=False) as f:iv={k:f[k] for k in f.files}
    core=__import__('q2.metrics_utils',fromlist=['CORE_40_IDX']).CORE_40_IDX
    groups_iv=pd.DataFrame({k:iv[k] for k in ['split_id','rate','draw']})
    ref_c=read('q2_conformal_fold_records.csv').set_index(['split_id','missing_rate','mcar_rep'])
    worst_cal=0.
    for k,ii in groups_iv.groupby(['split_id','rate','draw']).groups.items():
        ii=np.array(ii);beers=iv['beer'][ii]-1; yt=y[beers];assert len(set(beers))==50
        lo,up,jl,ju=[iv[v][ii] for v in ['lower','upper','joint_lower','joint_upper']]
        yi=np.array([FINE.index(z) for z in ds.y_fine[beers]]);sets=iv['sets'][ii];cov=(lo<=yt)&(yt<=up)
        # Fancy row indexing returns C order. Restore the stored endpoint traversal for the identical pairwise sum.
        vals=dict(marginal_coverage_core40=cov[:,core].mean(),marginal_coverage_full50=cov.mean(),
            joint_coverage_core40=((jl<=yt[:,core])&(yt[:,core]<=ju)).all(1).mean(),
            mean_piw_core40=(up-lo)[:,core].mean(),mean_joint_piw_core40=np.array(ju-jl,order='F' if iv['joint_upper'].flags.f_contiguous else 'C',copy=True).mean(),
            aps_coverage=sets[np.arange(len(ii)),yi].mean(),aps_mean_set_size=sets.sum(1).mean(),triage_green_rate=iv['green'][ii].mean())
        worst_cal=max(worst_cal,max(abs(ref_c.loc[k,n]-v) for n,v in vals.items()))
    # Fold and mask pairs are never counted as independent new beers.
    oldpred=pd.read_csv(BytesIO(subprocess.check_output(['git','show',BASE+':outputs/q2/r3_sample_predictions.csv.gz'],cwd=PROJECT_ROOT)),compression='gzip')
    trirows=[]
    for gen,t in [('r3',oldpred),('r4',pred)]:
        t=t.copy();t['repeat']=t.split_id.str[1].astype(int);t['green']=t.triage.eq('GREEN');t['miss']=t.green&t.truth.astype(bool)
        for (r,rate),g in t.groupby(['repeat','missing_rate']):
            p0=g.truth.sum();n0=g.green.sum();e0=g.miss.sum()
            trirows.append(dict(generation=gen,repeat=r,rate=rate,positive=p0,green=n0,false_green=e0,n=len(g),fnr=e0/p0,positive_given_green=e0/n0 if n0 else np.nan))
    pd.DataFrame(trirows).to_csv(D/'triage_generation_repeat.csv',index=False)
    # Compare the actual joint proposal against the first repeat, never for new selection.
    q=pd.read_csv(D/'combined_screen.csv',keep_default_na=False);q=q[q.rate!='basic'].copy();q['missing_rate']=q.rate.astype(float)
    pt=new[(new.model=='Full')&(new.repeat==0)].rename(columns={'mcar_rep':'draw'})
    match=q.merge(pt,on=['fold','missing_rate','draw'],validate='one_to_one',suffixes=('_dev','_formal'))
    devmax=max(float(abs(match[k+'_dev']-match[k+'_formal']).max()) for k in metrics)
    assert len(match)==80 and devmax<1e-12
    tri=pd.read_csv(D/'triage_pooled.csv').set_index('missing_rate')
    from q2.compare_round2 import triage_denominators
    legacy_counts=triage_denominators().reset_index()
    operational=legacy_counts[(legacy_counts.policy=='operational')&(legacy_counts.alpha_safe==.10)&(legacy_counts.alpha_defect==.10)].set_index('missing_rate')
    assert np.array_equal(operational.loc[tri.index,'green_misses'].to_numpy(),tri.false_green.to_numpy())
    assert np.array_equal(operational.loc[tri.index,'positive_presentations'].to_numpy(),tri.positive.to_numpy())
    report=json.loads((O/'q2_audit_report.json').read_text(encoding='utf-8-sig'))
    checks=report['checks']
    tests=(D/'tests.txt').read_bytes()
    txt=tests.decode('utf-16' if tests.startswith(b'\xff\xfe') else 'utf-8-sig')
    replay=D/'independent_replay.json'
    baseq=cp.set_index(['missing_rate','metric']);at70=baseq.loc[.7]
    gates=dict(all_pooled_coverages=bool((cp[cp.metric.isin(['marginal_coverage_core40','joint_coverage_core40','aps_coverage'])].new>=.90-1e-12).all()),
        confirm_joint_each=bool((cr.query('repeat>0 and metric=="joint_coverage_core40"').new>=.90-1e-12).all()),
        basic_joint=float(si.query('model=="Full" and scenario=="Basic_Lab_Only" and metric=="joint_coverage_core40"').new.iloc[0])>=.90-1e-12,
        narrower_and_smaller_70=bool((at70.loc[['mean_joint_piw_core40','aps_mean_set_size'],'new']<at70.loc[['mean_joint_piw_core40','aps_mean_set_size'],'old']).all()),
        green=bool((tri.green_fnr<=.10).all() and (tri.green>0).all()),zero_metric_difference=bool(worst==0.),
        full_audit=len(checks)==6 and all(c['status']=='PASS' and not c['errors'] and not c['warnings'] for c in checks.values()),
        tests=('Ran 26 tests' in txt and txt.rstrip().endswith('OK')))
    if final:gates['independent_replay']=replay.exists() and bool(json.loads(replay.read_text())['identical'])
    out=dict(decision=('KEEP' if all(gates.values()) else 'REVERT_ENTIRE_Q2') if final else ('PENDING_INDEPENDENT' if all(gates.values()) else 'REVERT_ON_PRESENT_GATES'),
             gates=gates,frozen_control_rows=len(controls),control_max_point_metric_delta=float(controls.max()),point_records=24000,metric_rows=480,max_point_metric_error=worst,
             calibration_metric_rows=240,max_calibration_metric_error=worst_cal,dev_point_max_difference=devmax,groups=15)
    (D/('acceptance.json' if final else 'preliminary.json')).write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--final',action='store_true');main(p.parse_args().final)
