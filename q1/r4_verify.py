"""Independent per-beer replay, calibration, physical and source-exclusion audit."""
from shared.q1_data_loader import q1_splits
from shared.contract_config import DATA_DIR
import json,shutil
import numpy as np,pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error,r2_score,mean_squared_error
from q1.r4_experiment import D,OUT,ROOT,SAVE,TARGETS
def read(p):return pd.read_csv(p,float_precision='round_trip')
def main():
 spec=json.loads((D/'lock.json').read_text());d=read(D/'formal_oof.csv.gz');dev=read(D/'dev_oof.csv.gz')
 z=d.pivot(index=['rep','fold','beer','target','truth'],columns='model',values='pred').reset_index()
 assert len(z)==6750 and not z.duplicated(['rep','beer','target']).any()
 r3=read(SAVE/'formal_oof.csv.gz');sel=json.loads((SAVE/'lock.json').read_text())['selected']
 r3=r3[r3.model==r3.target.map(sel)];keys=['rep','fold','beer','target']
 joined=z.merge(r3,on=keys,validate='one_to_one');old_err=float(abs(joined.r3-joined.pred).max());assert old_err<1e-12
 ref=dev[dev.model==dev.target.map(spec['models'])]
 one=z[z.rep==0].merge(ref,on=keys,validate='one_to_one');replay=float(abs(one.r4-one.pred).max());assert replay<1e-12
 ci=read(SAVE/'formal_intervals.csv.gz')[keys+['lower','upper']].merge(z,on=keys,validate='one_to_one')
 ci['lower']=ci[['lower','r4']].min(axis=1);ci['upper']=ci[['upper','r4']].max(axis=1);ci['covered']=ci.truth.between(ci.lower,ci.upper);ci['width']=ci.upper-ci.lower
 ci.to_csv(D/'formal_intervals.csv.gz',index=False);scores=[];strata=[]
 for (t,rep),g in ci.groupby(['target','rep']):
    assert g.beer.nunique()==len(g)==250
    a=dict(target=t,rep=rep,coverage=g.covered.mean(),width=g.width.mean())
    for m in ['r3','r4']:
        for k,v in dict(r2=r2_score(g.truth,g[m]),mae=mean_absolute_error(g.truth,g[m]),rmse=np.sqrt(mean_squared_error(g.truth,g[m])),rho=spearmanr(g.truth,g[m]).statistic).items():a[m+'_'+k]=v
    for k in ('r2','mae','rmse','rho'):a['delta_'+k]=a['r4_'+k]-a['r3_'+k]
    scores.append(a)
    for below,h in g.groupby(g.truth==g.truth.min()):
        strata.append(dict(target=t,rep=rep,group='floor' if below else 'above_floor',n_beers=len(h),r3_bias=(h.r3-h.truth).mean(),r4_bias=(h.r4-h.truth).mean(),r3_mae=abs(h.r3-h.truth).mean(),r4_mae=abs(h.r4-h.truth).mean()))
 s=pd.DataFrame(scores);s.to_csv(D/'repeat_comparison.csv',index=False);avg=s.groupby('target').mean(numeric_only=True).drop(columns='rep');avg.to_csv(D/'comparison.csv')
 pd.DataFrame(strata).to_csv(D/'residual_strata.csv',index=False)
 split=q1_splits();bybeer=pd.read_csv(DATA_DIR/'1.csv').set_index('beer')
 from shared.contract_config import LOW_NO_ALL_8
 exclusions=set(LOW_NO_ALL_8);trainsets=[]
 for sp in split[:5]:
    t=sorted(set(sp['train'])-exclusions);assert not exclusions.intersection(t)
    trainsets.append(dict(rep=0,fold=sp['fold']-1,proper_fit=t,excluded=sorted(exclusions)))
 assert len(exclusions)==8
 (D/'recipe_training_ids.json').write_text(json.dumps(trainsets))
 g=read(OUT/'q1_counterfactual_recipes.csv').query("record_type=='guardrails'");v=read(OUT/'q1_counterfactual_vectors_231.csv').set_index(['beer','vector_state']);p=read(OUT/'recipe_paired.csv')
 safety=[];rfiles=['q1_counterfactual_consensus.csv','q1_counterfactual_vectors_231.csv','q1_counterfactual_recipes.csv']
 def same_csv(a,b):
    aa,bb=read(a),read(b);pd.testing.assert_frame_equal(aa,bb,check_exact=True);return True
 byt={k:(OUT/k).read_bytes()==(D/spec['recipe']/k).read_bytes() for k in rfiles};assert all(byt.values())
 for b in [2,40,86]:
    gg=g[g.beer==b].set_index('target');pp=p[p.beer==b];raw=v.loc[b,'before'];after=v.loc[b,'after_optimized']
    same=all(raw[k]==after[k] for k in ['ethanol..v.v.','DMS','X4VG','X2.3.butanedione','X.E..2.nonenal','acetaldehyde'])
    safety.append(dict(beer=b,passing=int(gg.note.str.contains('✓').sum()),n=len(gg),ethanol_and_markers_unchanged=same,maha_before=gg.loc['mahalanobis_manifold','current'],maha_after=gg.loc['mahalanobis_manifold','recommended'],starts=int(pp.converged.min()),max_objective_range=pp.spread.max(),max_coordinate_range_sd=pp.step_range_sd.max()))
 cns=int((p[p.recipe=='candidate'].groupby(['beer','target']).gain.min()>0).sum());mean=s.groupby('rep').delta_r2.mean()
 gates=dict(point=bool(mean.loc[[1,2]].min()>0),coverage=bool(ci.covered.mean()>=.90),replay=bool(old_err<1e-12 and replay<1e-12 and all(byt.values())),guards=all(a['n']==a['passing']==8 and a['ethanol_and_markers_unchanged'] and a['maha_after']<a['maha_before'] and a['starts']==5 and a['max_objective_range']<1e-5 and a['max_coordinate_range_sd']<.02 for a in safety),consensus=cns>=16)
 keep=all(gates.values());hist=read(D/'control/q1_cv_model_comparison.csv');new=[]
 for t,row in avg.iterrows():
    sr=s[s.target==t];new.append(dict(source_table=hist[hist.target==t].source_table.iloc[0],target=t,model='Round4',r2_mean=row.r4_r2,r2_std=sr.r4_r2.std(ddof=0),rmse_mean=row.r4_rmse,mae_mean=row.r4_mae,spearman_mean=row.r4_rho))
 report=dict(decision='KEEP' if keep else 'REVERT',gates=gates,mean_paired_r2=mean.to_dict(),coverage=ci.covered.mean(),consensus=cns,safety=safety,r3_oof_max_diff=old_err,dev_rep0_max_diff=replay,recipe_byte_replay=byt)
 (D/'acceptance.json').write_text(json.dumps(report,indent=2,default=lambda a:a.item()),encoding='utf8')
 if keep:pd.concat([hist,pd.DataFrame(new)],ignore_index=True).to_csv(OUT/'q1_cv_model_comparison.csv',index=False,encoding='utf-8-sig')
 else:
    for k in rfiles+['recipe_paired.csv','q1_cv_model_comparison.csv']:shutil.copy2(D/'control'/k,OUT/k)
 print(json.dumps(report,default=lambda a:a.item()))
if __name__=='__main__':main()
