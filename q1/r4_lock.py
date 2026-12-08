"""Choose the release on Rep-0 with chemical guardrails and held-source proxy comparisons."""
import json
from pathlib import Path
import numpy as np,pandas as pd
from q1.r4_experiment import D
def main():
 if (D/'lock.json').exists():raise RuntimeError('Lock already exists')
 rows=[]
 for name in ('risk_micro','risk_mild','risk_low','risk_medium','risk_high'):
    d=D/name;b=pd.read_csv(d/'recipe_paired.csv');p=pd.read_csv(d/'recipe_proxy.csv')
    h=p.groupby(['beer','recipe'])[['union_logit','x4vg','stale']].mean().unstack()
    diff=h.xs('candidate',axis=1,level=1)-h.xs('r3',axis=1,level=1)
    n=int(b[b.recipe=='candidate'].groupby(['beer','target']).gain.min().gt(0).sum())
    checks=pd.read_csv(d/'q1_counterfactual_recipes.csv');gu=checks[checks.record_type=='guardrails']
    stable=bool(len(gu)==24 and gu.groupby('beer').size().eq(8).all() and gu.note.str.contains('✓通过',regex=False).all() and (b.converged==5).all() and b.spread.max()<1e-5 and b.step_range_sd.max()<.02 and b.manifold_slack.min()>=-1e-6)
    rows.append(dict(policy=name,consensus=n,all_numeric_starts=stable,mean_union_difference=diff.union_logit.mean(),nine_proxy_improvements=int((diff<0).sum().sum()),eligible=n>=16 and stable and (diff<0).all().all()))
 best=min([r for r in rows if r['eligible']],key=lambda v:v['mean_union_difference'])['policy'] if any(v['eligible'] for v in rows) else 'consensus'
 for r in rows:r['decision']='KEEP' if r['policy']==best else 'REVERT'
 pd.DataFrame(rows).to_csv(D/'recipe_ledger.csv',index=False);spec=dict(baseline='597aaa1',development='Rep-0 only',models=json.loads((D/'model_choice.json').read_text()),recipe=best,
    calibration='preserve locked R3 band and extend to contain new point',model_screen='delta R2 >=.003, delta MAE <-.0005, 3/5 lower MSE, cabbage above-floor bias change >=-.05',
    reject_entire_q1_if='Any chemical guard, source exclusion, five-start stability, same-ID replay or calibration pooled coverage >=.90 fails; or paired mean R2 across 9 endpoints <=0 in either confirmation repeat. No endpoint reselection after lock.')
 (D/'lock.json').write_text(json.dumps(spec,indent=2),encoding='utf8')
if __name__=='__main__':main()
