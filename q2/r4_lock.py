"""Verify Rep-0 pairing and write the immutable decision record before confirmation."""
import json,hashlib
import pandas as pd,numpy as np
from shared.contract_config import OUTPUT_Q2_DIR
D=OUTPUT_Q2_DIR/'round4'
def main():
 if (D/'lock.json').exists():raise RuntimeError('Already locked')
 draft=json.loads((D/'proposal.json').read_text());x=pd.read_csv(D/'combined_screen.csv',keep_default_na=False)
 q=pd.read_csv(D/'point_screen.csv',keep_default_na=False);old=q[q.w==0]
 ix=['fold','rate','draw'];met=['style_top1','core40_mae','core40_r2','defect_roc_auc','defect_pr_auc','defect_brier']
 assert len(x)==len(old)==85 and set(x.fold)==set(range(5)) and not x.duplicated(ix).any()
 delta=(x.set_index(ix)[met]-old.set_index(ix)[met]).groupby('rate').mean()
 assert delta.loc['0.7','defect_pr_auc']>.004 and delta.loc['0.7','defect_roc_auc']>0
 assert (delta.core40_mae<0).all() and (delta.core40_r2>0).all() and (delta.style_top1>=-1e-10).all()
 assert (x.groupby('rate')[['joint_coverage_core40','marginal_coverage_core40','raps']].mean()>=.90).all().all()
 delta.to_csv(D/'combined_delta_rep0.csv')
 decisions=[('TaskKernel style','KEEP','0-.6 actual missing and Basic only. Keep original extreme-MCAR Top-1.','point_screen.csv'),
 ('TaskKernel sensory/risk','REVERT','70% sensory MAE increases and risk sorting weakens.','point_screen.csv'),
 ('conditional covariance + neighbors','KEEP','Risk only, 15% on non-Basic rows with >=40% observed missingness.','conditional_screen.csv'),
 ('direct untruncated markers','KEEP','Only probability of observed marker, 22%. Four defect severity predictions did not improve uniformly.','beer57_screen.csv'),
 ('direct marker severity','REVERT','Beer 57 measured marker at 86.5th percentile. Direct severity estimate accentuates underprediction.','beer57_screen.csv'),
 ('beer-balanced mask augmentation','KEEP','15% sensory on every row. Higher weight increases MAE.','drop_screen.csv'),
 ('augmented margin style','REVERT','No high-missing Top-1 gain.','margin_screen.csv'),
 ('CV+ component order statistics','KEEP','5 trained Full members. Minimum tested joint factor meets all five development coverage constraints.','cal_screen.csv'),
 ('cross-scored RAPS','KEEP','Fixed mid-mass score, lambda=.015 and rank=3; larger hybrid scores and inflation add cost.','cal_screen.csv'),
 ('cross-fitted threshold risk','KEEP','Use continuous exceedance score. Independent of point union. Complete spectra add .08 training-risk-IQR buffer.','triage_screen.csv'),
 ('two-policy green agreement','REVERT','Much lower green throughput at several rates.','triage_screen.csv'),
 ('strong green veto','REVERT','Almost no green calls for some development scenarios.','triage_screen.csv')]
 pd.DataFrame(decisions,columns=['hypothesis','decision','evidence','records']).to_csv(D/'decision_ledger.csv',index=False)
 draft['screen_sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(D.glob('*screen.csv'))}
 (D/'lock.json').write_text(json.dumps(draft,indent=2,ensure_ascii=False),encoding='utf8')
if __name__=='__main__':main()
