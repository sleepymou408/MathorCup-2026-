"""Predict the nine locked Q1 endpoints from any table in original 1.csv units.
Supply a reference-ID training set for counterfactual or out-of-sample work.
"""
import json,argparse
import numpy as np,pandas as pd
from q1.round3_cv import raw,fold,TARGETS,SAVE
from q1.round3_trees import predict as trees,additional_targets
def predict_profiles(frame,ids,seed_repeat=0):
    x,y,cols=raw()
    ids=np.asarray(ids)
    if ids.dtype.kind not in 'iu' or len(set(ids))!=len(ids) or min(ids)<1 or max(ids)>len(x):
        raise ValueError('Provide unique numeric training beer IDs')
    if 'beer' in frame and set(frame.beer)&set(ids):raise ValueError('Prediction beer also in training')
    new=frame[cols].to_numpy(float);allx=np.vstack((x,new));ally=np.vstack((y,np.full((len(new),len(TARGETS)),np.nan)))
    te=np.arange(len(x),len(allx));tr=ids-1
    pred,_=fold(allx,ally,cols,tr,te,seed_repeat);pred.update(trees(allx,ally,additional_targets(),cols,tr,te,pred,2027+seed_repeat))
    spec=json.loads((SAVE/'lock.json').read_text())['selected']
    return pd.DataFrame({t:pred[spec[t]][:,j] for j,t in enumerate(TARGETS)},index=frame.index)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('profiles');p.add_argument('out');p.add_argument('--exclude-beers',nargs='*',type=int,default=[])
    a=p.parse_args();df=pd.read_csv(a.profiles);omit=set(a.exclude_beers)|set(df.get('beer',[]));ids=np.array(sorted(set(range(1,251))-omit))
    out=predict_profiles(df,ids)
    if 'beer' in df:out.insert(0,'beer',df.beer)
    out.to_csv(a.out,index=False)
