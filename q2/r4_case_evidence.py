"""Join the deployed probability to the existing demo schema and audit its row identity."""
from pathlib import Path
import json,numpy as np,pandas as pd
from shared.contract_config import OUTPUT_Q2_DIR,SENS_50,DEFECT_5_SENSORY
from shared.data_loader import load_raw_dataset
def run():
    p=OUTPUT_Q2_DIR/'q2_batch_demo_cases.json'
    d=json.loads(p.read_text(encoding='utf8'))
    pred=pd.read_csv(OUTPUT_Q2_DIR/'r3_sample_predictions.csv.gz')
    one=pred[(pred.split_id.str.startswith('r0_'))&(pred.missing_rate==.5)&(pred.mcar_rep==0)].set_index('beer',verify_integrity=True)
    ds=load_raw_dataset(verify_spearman=False)
    for c in d['cases']:
        panel=c['sensory_highlights']
        dims=[h['dim'] for h in panel];obs=np.array([h['true'] for h in panel])
        rows=np.flatnonzero(np.all(abs(ds.Y_sens[dims].to_numpy()-obs)<=.000051,axis=1))
        if len(rows)!=1:raise ValueError("Ambiguous original panel fingerprint")
        c['beer']=int(ds.beer_ids[rows[0]])
        if c['beer_id']!=c['beer']:raise ValueError("Legacy display ID contradicts the canonical beer key")
        z=one.loc[c['beer']]
        assert z['triage']==c['defect_risk']['triage'] and abs(z.component-c['defect_risk']['p_union_noisy_or'])<=.000051
        c['defect_risk']['p_union_reported']=z.risk
        c['defect_risk']['score_for_triage']=z.score
        c['defect_risk']['attribution_scope']='Noisy-OR component of reported probability'
    p.write_text(json.dumps(d,indent=2,ensure_ascii=False),encoding='utf8')
    raw=np.load(OUTPUT_Q2_DIR/'round4/heldout_predictions.npz',allow_pickle=False)
    ds=load_raw_dataset(verify_spearman=False);j=SENS_50.index('X4vg');k=DEFECT_5_SENSORY.index('X4vg')
    keep=(raw['beer']==57)&(raw['model']=='Full')
    t=pd.DataFrame({n:raw[n][keep] for n in ['beer','split_id','rate','draw','risk']})
    t['observed_x4vg']=float(ds.Y_sens.iloc[56,j]);t['predicted_x4vg']=raw['sens'][keep,j]
    t['p_x4vg']=raw['fault'][keep,k]
    t.to_csv(OUTPUT_Q2_DIR/'round4/beer57_sensory_risk.csv',index=False)
if __name__=='__main__':run()
