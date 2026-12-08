"""Cross the two frozen recipes with two train-only Q2 generations after confirmation."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np,pandas as pd
from shared.contract_config import OUTPUT_Q2_DIR
from shared.data_loader import load_raw_dataset
from q2.q1_recipe_cross_check import reconstruct_raw_profiles_from_q1,evaluate_counterfactual_profiles
def evaluate_one(args):
    code,bs,v,x,meta,out=args
    payload=evaluate_counterfactual_profiles(list(bs),np.stack(x),out/(code+'.json'),list(meta),generation=code,variants=v)
    return code,payload
def run(q1):
    out=OUTPUT_Q2_DIR/'round4/cross';out.mkdir(parents=True,exist_ok=True)
    data=load_raw_dataset(verify_spearman=False);profiles=[];ids=[];meta={};hashes={}
    for code,folder in [('r3',q1/'round4/control'),('r4',q1)]:
        a=folder/'q1_counterfactual_recipes.csv';b=folder/'q1_counterfactual_vectors_231.csv'
        hashes[code]={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (a,b)}
        beer,x,m=reconstruct_raw_profiles_from_q1(data,a,b)
        assert set(beer)=={2,40,86} and all(v["ethanol_locked"] for v in m.values())
        for bid,row in zip(beer,x):profiles.append((bid,code,row,m[bid]))
    profiles.sort(key=lambda a:(a[0],a[1]))
    bs,v,x,meta=zip(*profiles);rows=[];senses=[];faults=[]
    (out/'recipe_input_sha256.json').write_text(json.dumps(hashes,indent=2))
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=2) as pool:
        evaluated=list(pool.map(evaluate_one,[(code,bs,v,x,meta,out) for code in ['r3','r4']]))
    for code,payload in evaluated:
        if code=='r4':
            new=[j for j in payload['results'] if j['q1_generation']=='r4']
            (OUTPUT_Q2_DIR/'q2_q1_recipe_cross_check.json').write_text(json.dumps({**payload,'n_recipes_checked':3,'results':new},indent=2,ensure_ascii=False),encoding='utf8')
        for z in payload['results']:
            k={n:z[n] for n in ('q2_generation','q1_generation','beer','beer_id')}
            assert k['beer_id'] not in z['fit_beers'] and len(set(z['fit_beers']))==249
            assert set(z['proper_ids']).isdisjoint(z['calibration_ids'])
            if code=='r4':
                fits=z['calibration_members']; assert len(fits)==5 and all(set(f['train']).isdisjoint(f['score']) and set(f['train'])|set(f['score'])==set(z['fit_beers']) for f in fits)
                assert sorted(i for f in fits for i in f['score'])==sorted(z['fit_beers'])
            ds=[];ov=[]
            for dim,n in z['sensory_shifts'].items():
                lo,hi=n['ci90_before'];la,ha=n['ci90_after']
                iou=max(0,min(hi,ha)-max(lo,la))/(max(hi,ha)-min(lo,la))
                ds.append(n['delta']);ov.append(iou)
                senses.append(dict(**k,target=dim,delta=n['delta'],before=n['before'],after=n['after'],lo_before=lo,hi_before=hi,lo_after=la,hi_after=ha,interval_iou=iou))
            rise=[]
            for name,b in z['per_defect_prob_before'].items():
                a=z['per_defect_prob_after'][name];rise.append(a-b)
                faults.append(dict(**k,fault=name,before=b,after=a,delta=a-b))
            rows.append(dict(**k,before=z['defect_risk_before'],after=z['defect_risk_after'],delta=z['defect_risk_delta'],
                eb_delta=z['eb_risk_delta'],triage_before=z['triage_before'],triage_after=z['triage_after'],
                n_sens_up=sum(np.array(ds)>0),mean_sens_delta=np.mean(ds),mean_interval_iou=np.mean(ov),n_faults_up=sum(np.array(rise)>0)))
    raw=pd.DataFrame(rows);raw.to_csv(out/'cross_2x2.csv',index=False)
    assert np.allclose(raw.groupby(['beer','q2_generation']).before.agg(np.ptp),0)
    pd.DataFrame(senses).to_csv(out/'sensory.csv',index=False);pd.DataFrame(faults).to_csv(out/'faults.csv',index=False)
    pv=raw.pivot(index='beer',columns=['q2_generation','q1_generation'],values='delta')
    eff=pd.DataFrame(dict(q1_effect_old_q2=pv['r3','r4']-pv['r3','r3'],q1_effect_new_q2=pv['r4','r4']-pv['r4','r3']))
    eff['interaction']=eff.q1_effect_new_q2-eff.q1_effect_old_q2;eff.to_csv(out/'paired_interaction.csv')
    baseline=pd.read_csv(OUTPUT_Q2_DIR/'round3/cross/cross_2x2.csv',float_precision='round_trip').query("q1_generation=='new' and q2_generation=='new'").set_index('beer')
    old=raw.query("q1_generation=='r3' and q2_generation=='r3'").set_index('beer');cols=['before','after','delta','mean_sens_delta','mean_interval_iou']
    err=float(np.abs(old[cols]-baseline[cols]).max().max());assert err<1e-12
    (out/'historical_replay.json').write_text(json.dumps(dict(max_abs_error=err,same_flags=bool((old.triage_after==baseline.triage_after).all()))));print(raw.to_string(index=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--q1',type=Path,required=True,help='Q1 outputs/q1 directory');run(p.parse_args().q1)
