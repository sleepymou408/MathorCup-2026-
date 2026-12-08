"""Fresh Rep-2 refits from raw chemistry; no launch of selection or alteration of published predictions."""
import json,numpy as np,pandas as pd
from q1.r4_experiment import anchor,D,ROOT,SAVE,raw,TARGETS
from q1.round4_model import predict,FAMILIES
from q1.round3_cv import Transform,kernel_bank
from q1.round3_calibration import quantile
def main():
 x,y,cols=raw();sp=json.loads((ROOT/'shared/splits_3x5.json').read_text())['splits'];locked=json.loads((D/'lock.json').read_text())['models']
 d=pd.read_csv(D/'formal_intervals.csv.gz',float_precision='round_trip');pm=0.;ci=0.
 for s in sp:
    r,f=s['repeat']-1,s['fold']-1
    if r!=2:continue
    tr,te=(np.array(s[k])-1 for k in ('train','test'))
    old=anchor(x,y,cols,tr,te,r);new=old.copy();a,_=predict(x[tr],y[tr],x[te],cols)
    for j,name in enumerate(TARGETS):
        k=locked[name]
        if k!='r3':
            fam,w=k.rsplit('_',1);w=float(w);new[:,j]=(1-w)*old[:,j]+w*a[:,j,FAMILIES.index(fam)]
    ids=np.random.default_rng(2026+101*(5*r+f)).permutation(tr);t,c=ids[:130],ids[130:]
    tf=Transform().fit(x[t],cols);q,v=tf.apply(x[t])[2],tf.apply(x[np.r_[c,te]])[2]
    pred=kernel_bank(q,v,y[t],cols).mean(-1);cal,ctr=pred[:len(c)],pred[len(c):]
    m=np.median(y[t],axis=0);sd=np.maximum(.1,y[t].std(0));scale=.35
    q90=quantile(abs(y[c]-cal)/(1+scale*abs(cal-m)/sd));h=1.05*q90*(1+scale*abs(ctr-m)/sd)
    lower=np.minimum(np.minimum(ctr-h,old),new);upper=np.maximum(np.maximum(ctr+h,old),new)
    for j,name in enumerate(TARGETS):
        b=d[(d.rep==r)&(d.fold==f)&(d.target==name)].set_index('beer').loc[te+1]
        pm=max(pm,np.max(abs(b.r4-new[:,j])),np.max(abs(b.r3-old[:,j])))
        ci=max(ci,np.max(abs(b.lower-lower[:,j])),np.max(abs(b.upper-upper[:,j])))
    print('independent Q1 Rep-2',f,flush=True)
 assert pm==0 and ci<1e-12,(pm,ci)
 (D/'independent_replay.json').write_text(json.dumps(dict(point_bitwise_equal=bool(pm==0),max_point_difference=pm,max_interval_difference=ci,interval_bitwise_equal=bool(ci==0),n_beers=250,endpoints=9,folds=5),indent=2))
if __name__=='__main__':main()
