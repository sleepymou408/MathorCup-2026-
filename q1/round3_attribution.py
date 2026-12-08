"""Post-lock group permutation, evaluated on the outer test beers only.
Both the baseline and new point model see identical permutations. No retraining or
candidate decisions use these results. Chemical groups may have correlated proxies.
"""
from shared.q1_data_loader import q1_splits
from shared.contract_config import DATA_DIR
import json
import numpy as np,pandas as pd
from shared.contract_config import COARSE_MAP_Q2_22
from q1.round3_cv import ROOT,SAVE,TARGETS,BASIC,EST,FAULT,HOPS,raw,fold
from q1.round3_trees import predict,additional_targets
def run():
    x,y,cols=raw();labels=additional_targets()
    style=pd.read_csv(DATA_DIR/'1.csv').sort_values('beer').tasting_category_fine.map(COARSE_MAP_Q2_22).to_numpy()
    cfg=json.loads((SAVE/'lock.json').read_text());rows=[]
    groups=np.array([next((name for name,members in [('basic',BASIC),('esters',EST),('fault_markers',FAULT),('hops',HOPS)] if c in members),'other') for c in cols])
    for s in q1_splits():
        r=s['repeat']-1;f=s['fold']-1;tr,te=(np.asarray(s[k])-1 for k in ('train','test'))
        blocks=[x[te]];keys=[('original','none')]
        for k,g in enumerate(sorted(set(groups))):
            for within in [True,False]:
                rng=np.random.default_rng(2026+1000*r+100*f+2*k+int(within))
                ix=np.arange(len(te))
                for v in (np.unique(style[te]) if within else ['all']):
                    ids=np.flatnonzero(style[te]==v) if within else np.arange(len(te))
                    ix[ids]=rng.permutation(ids)
                z=x[te].copy();z[:,groups==g]=x[te[ix]][:,groups==g]
                blocks.append(z);keys.append((g,'within_coarse' if within else 'pooled'))
        xx=np.vstack([x]+blocks);vv=np.arange(len(x),len(xx));yy=np.vstack((y,np.full((len(vv),len(TARGETS)),np.nan)))
        p,_=fold(xx,yy,cols,tr,vv,r)
        p.update(predict(xx,yy,labels,cols,tr,vv,p,2027+r))
        for j,t in enumerate(TARGETS):
            for model in set([cfg['anchor'][t],cfg['selected'][t]]):
                a=p[model][:,j].reshape(len(keys),len(te));loss=(a-y[te,j])**2
                for i,(g,how) in enumerate(keys[1:],1):
                    rows.append(dict(rep=r,fold=f,target=t,model=model,group=g,permutation=how,
                        delta_mse=float(np.mean(loss[i]-loss[0])),n_test=len(te)))
        print(r,f,flush=True)
    d=pd.DataFrame(rows);d.to_csv(SAVE/'postlock_group_permutation.csv',index=False)
if __name__=='__main__':run()
