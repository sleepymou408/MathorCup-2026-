"""Validate the locked release from beer-level records and produce publication tables."""
import json,hashlib,subprocess
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.metrics import r2_score
from q1.round3_cv import ROOT,OUT,SAVE,BASE,TARGETS
def run():
    cfg=json.loads((SAVE/'lock.json').read_text());d=pd.read_csv(SAVE/'formal_oof.csv.gz',float_precision='round_trip')
    m=pd.read_csv(SAVE/'formal_metrics.csv'); hist=pd.read_csv(SAVE/'legacy/q1_cv_model_comparison.csv')
    intervals=pd.read_csv(SAVE/'formal_intervals.csv.gz')
    groups=json.loads((SAVE/'formal_interval_ids.json').read_text())
    for g in groups:
        sets=[set(g[k]) for k in ('proper','cal','test')]
        assert [len(s) for s in sets]==[130,70,50] and len(set.union(*sets))==250
    counts=[];compare=[];rows=[];diag=[]
    for t in TARGETS:
        b,s=cfg['anchor'][t],cfg['selected'][t]
        z=pd.merge(d[(d.target==t)&(d.model==s)],d[(d.target==t)&(d.model==b)],on=['rep','fold','beer','target','truth'],validate='one_to_one',suffixes=('_new','_base'))
        assert len(z)==750
        for r,g in z.groupby('rep'):
            assert g.beer.nunique()==250
            scores={}
            for k,p in [('base','pred_base'),('new','pred_new')]:
                scores['r2_'+k]=r2_score(g.truth,g[p]);scores['mae_'+k]=abs(g.truth-g[p]).mean()
            compare.append(dict(rep=r,target=t,base=b,selected=s,**scores,delta_r2=scores['r2_new']-scores['r2_base'],delta_mae=scores['mae_new']-scores['mae_base']))
        mm=m.query('target==@t and model==@s'); ref=hist.query('target==@t and model==@b').iloc[0]
        zz=intervals[intervals.target==t]
        rows.append(dict(source_table=ref.source_table,target=t,model='Round3',r2_mean=mm.r2.mean(),r2_std=mm.r2.std(ddof=0),rmse_mean=mm.rmse.mean(),mae_mean=mm.mae.mean(),spearman_mean=mm.rho.mean()))
        counts.append(dict(target=t,old_family=b,new_family=s,historical_r2=ref.r2_mean,matched_r2=np.mean([r['r2_base'] for r in compare if r['target']==t]),new_r2=mm.r2.mean(),
            historical_mae=ref.mae_mean,new_mae=mm.mae.mean(),new_rmse=mm.rmse.mean(),new_rho=mm.rho.mean(),coverage=zz.covered.mean(),interval_width=zz.width.mean()))
        for label,g in z.groupby(z.truth==z.truth.min()):
            diag.append(dict(target=t,stratum='at_floor' if label else 'above_floor',n_beers=g.beer.nunique(),matched_mae=abs(g.truth-g.pred_base).mean(),new_mae=abs(g.truth-g.pred_new).mean(),mean_signed_error=(g.pred_new-g.truth).mean(),max_absolute_error=abs(g.pred_new-g.truth).max()))
    r=pd.DataFrame(compare);r.to_csv(SAVE/'repeat_consistency.csv',index=False)
    pd.DataFrame(counts).to_csv(SAVE/'before_after.csv',index=False);pd.DataFrame(diag).to_csv(SAVE/'residual_strata.csv',index=False)
    merged=pd.concat([hist,pd.DataFrame(rows)],ignore_index=True)
    assert len(hist)==45 and len(merged)==54
    merged.to_csv(OUT/'q1_cv_model_comparison.csv',index=False,encoding='utf-8-sig')
    g=pd.read_csv(OUT/'q1_counterfactual_recipes.csv').query("record_type=='guardrails'")
    v=pd.read_csv(OUT/'q1_counterfactual_vectors_231.csv').set_index(['beer','vector_state'])
    pair=pd.read_csv(OUT/'recipe_paired.csv')
    cv=(r.groupby('rep').delta_r2.mean()).round(10).to_dict()
    safety=[]
    for bid in (2,40,86):
        b=v.loc[bid,'before'];a=v.loc[bid,'after_optimized']
        assert a['ethanol..v.v.']==b['ethanol..v.v.']
        for k in ('DMS','X4VG','X2.3.butanedione','X.E..2.nonenal','acetaldehyde'):assert a[k]<=b[k]+1e-12
        g1=g[g.beer==bid].set_index('target'); assert g1.loc['mahalanobis_manifold','recommended']<g1.loc['mahalanobis_manifold','current']
        for k,thr in [('DMS',19),('X4VG',.20),('X2.3.butanedione',.09),('acetaldehyde',10),('ethyl_acetate',23)]:assert g1.loc[k,'recommended']<=thr*(1+1e-8)
        p=pair[pair.beer==bid]; assert p.converged.eq(5).all() and p.step_range_sd.max()<.02 and p.spread.max()<1.e-5
        safety.append(dict(beer=bid,all_checks=int(len(g1)),passing=int(g1.note.str.contains('✓').sum()),maha_before=g1.loc['mahalanobis_manifold','current'],maha_after=g1.loc['mahalanobis_manifold','recommended'],starts=5,max_objective_range=p.spread.max(),max_coordinate_range_sd=p.step_range_sd.max()))
    assert g.note.str.contains('✓').all()
    # Rep-0 predictions must replay irrespective of the formal-stage filtering.
    dev=pd.read_csv(SAVE/'dev_oof.csv.gz',float_precision='round_trip');match=pd.merge(d[d.rep==0],dev,on=['rep','fold','beer','target','model'],validate='one_to_one')
    assert len(match)==(d.rep==0).sum();replay=abs(match.pred_x-match.pred_y).max();assert replay<1e-10
    # Frozen recipe file replay on exactly the same input and policy.
    eq={}
    for n in ('q1_counterfactual_recipes.csv','q1_counterfactual_consensus.csv','q1_counterfactual_vectors_231.csv'):
        eq[n]=(OUT/n).read_bytes()==(SAVE/cfg['recipe']/n).read_bytes()
    assert all(eq.values())
    out=dict(decision='KEEP' if min(cv[1],cv[2])>0 and intervals.covered.mean()>=.90 else 'REVERT_ENTIRE_Q1',
             paired_r2_delta_by_repeat=cv,pooled_coverage=intervals.covered.mean(),rep0_max_replay_diff=replay,safety=safety,recipe_byte_replay=eq)
    (SAVE/'acceptance.json').write_text(json.dumps(out,indent=2),encoding='utf8')
    print(json.dumps(out,indent=2))
if __name__=='__main__':run()
