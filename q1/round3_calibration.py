"""Independent calibration of nine chemical-only Q1 prediction intervals.
The kernel anchor and all its transforms fit proper IDs only. All outputs share
one split by beer. The delivered band also contains the main model's point.
"""
from pathlib import Path
import argparse,json
import numpy as np,pandas as pd
from q1.round3_cv import raw,ROOT,SAVE,TARGETS,Transform,kernel_bank
def quantile(v):
    k=int(np.ceil((len(v)+1)*.90))
    if k>len(v):raise ValueError('Insufficient calibration beers')
    return np.sort(v,axis=0)[k-1]
def run(phase):
    data=pd.read_csv(SAVE/f'{phase}_oof.csv.gz')
    choice=json.loads((SAVE/'lock.json').read_text())['selected'] if phase=='formal' else json.loads((SAVE/'dev_selection.json').read_text())['selected']
    x,y,cols=raw();sp=json.loads((ROOT/'shared/splits_3x5.json').read_text(encoding='utf8'))['splits'];rows=[];groups=[]
    for s in sp:
        rep,fold=s['repeat']-1,s['fold']-1
        if phase=='dev' and rep:continue
        tr,te=(np.array(s[k])-1 for k in ('train','test'))
        ids=np.random.default_rng(2026+101*(5*rep+fold)).permutation(tr)
        t,c=ids[:130],ids[130:]
        tf=Transform().fit(x[t],cols)
        q,v=tf.apply(x[t])[2],tf.apply(x[np.r_[c,te]])[2]
        b=kernel_bank(q,v,y[t],cols).mean(-1); center,pc=b[:len(c)],b[len(c):]
        # The scale changes with predicted distance from the proper-training beer median.
        m=np.median(y[t],axis=0);sd=np.maximum(.1,y[t].std(0))
        groups.append(dict(rep=rep,fold=fold,proper=(t+1).tolist(),cal=(c+1).tolist(),test=(te+1).tolist()))
        for scale,factor in ([(0,1.),(.35,1.),(.35,1.05),(.35,1.10)] if phase=='dev' else [(json.loads((SAVE/'lock.json').read_text())['interval_scale'],json.loads((SAVE/'lock.json').read_text())['interval_factor'])]):
            q90=quantile(abs(y[c]-center)/(1+scale*abs(center-m)/sd))
            h=factor*q90*(1+scale*abs(pc-m)/sd)
            for j,name in enumerate(TARGETS):
                p=data[(data.rep==rep)&(data.fold==fold)&(data.target==name)&(data.model==choice[name])].set_index('beer').loc[te+1,'pred'].to_numpy()
                lo=np.minimum(pc[:,j]-h[:,j],p);hi=np.maximum(pc[:,j]+h[:,j],p)
                for bid,a,b_,obs in zip(te+1,lo,hi,y[te,j]):
                    rows.append(dict(rep=rep,fold=fold,beer=bid,target=name,scale=scale,factor=factor,lower=a,upper=b_,truth=obs,width=b_-a,covered=int(a<=obs<=b_)))
    pd.DataFrame(rows).to_csv(SAVE/f'{phase}_intervals.csv.gz',index=False)
    (SAVE/f'{phase}_interval_ids.json').write_text(json.dumps(groups))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['dev','formal']);run(p.parse_args().phase)
