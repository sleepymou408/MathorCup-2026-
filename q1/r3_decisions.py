"""Rebuild the Rep-0 point-model decision ledger without reading confirmation repeats."""
import pandas as pd,json
from q1.round3_cv import SAVE,BASE
def run():
    d=pd.read_csv(SAVE/'dev_oof.csv.gz');assert set(d.rep)=={0}
    scores=pd.read_csv(SAVE/'dev_metrics.csv').set_index(['target','model'])
    h=pd.read_csv(SAVE/'legacy/q1_cv_model_comparison.csv').sort_values('r2_mean').groupby('target').tail(1).set_index('target').model
    pick={};ledger=[]
    for t,b in h.items():
        z=d[d.target==t].pivot(index=['beer','fold','truth'],columns='model',values='pred').reset_index()
        e=z.drop(columns=['beer','fold','truth']).sub(z.truth,axis=0)
        wins=e.pow(2).groupby(z.fold).mean().lt(e[b].pow(2).groupby(z.fold).mean(),axis=0).sum()
        good=[m for m in wins.index if m not in BASE and wins[m]>=3 and scores.loc[t,m].r2>scores.loc[t,b].r2+.008 and scores.loc[t,m].mae<scores.loc[t,b].mae+.015]
        pick[t]=max(good,key=lambda m:scores.loc[t,m].r2) if good else b
        for m in wins.index:
            ledger.append(dict(target=t,model=m,baseline=b,decision='KEEP' if m==pick[t] else ('CONTROL' if m in BASE else 'REVERT'),
                fold_mse_wins=int(wins[m]),delta_r2=scores.loc[t,m].r2-scores.loc[t,b].r2,delta_mae=scores.loc[t,m].mae-scores.loc[t,b].mae))
    plan=dict(selected=pick,anchor=h.to_dict())
    (SAVE/'dev_selection.json').write_text(json.dumps(plan,indent=2))
    pd.DataFrame(ledger).to_csv(SAVE/'dev_decisions.csv',index=False)
    return pick
if __name__=='__main__':run()
