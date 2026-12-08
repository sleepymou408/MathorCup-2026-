"""Apply locked R4 models in original measurement units, excluding any query beer from training."""
import json,argparse
import numpy as np,pandas as pd
from q1.round3_cv import raw,TARGETS
from q1.round3_predict import predict_profiles as baseline
from q1.round4_model import predict,FAMILIES
from q1.r4_experiment import D
def predict_profiles(frame,ids,seed_repeat=0):
 x,y,cols=raw();ids=np.asarray(ids);old=baseline(frame,ids,seed_repeat)
 if (D/'acceptance.json').exists() and json.loads((D/'acceptance.json').read_text())['decision']!='KEEP':return old
 z,_=predict(x[ids-1],y[ids-1],frame[cols].to_numpy(),cols)
 for j,(t,b) in enumerate(zip(TARGETS,[json.loads((D/'lock.json').read_text())['models'][t] for t in TARGETS])):
    if b!='r3':
        f,w=b.rsplit('_',1);w=float(w);old[t]=(1-w)*old[t]+w*z[:,j,FAMILIES.index(f)]
 return old
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('profiles');p.add_argument('out');p.add_argument('--exclude-beers',nargs='*',type=int,default=[])
 a=p.parse_args();df=pd.read_csv(a.profiles);omit=set(a.exclude_beers)|set(df.get('beer',[]));o=predict_profiles(df,np.array(sorted(set(range(1,251))-omit)))
 if 'beer' in df:o.insert(0,'beer',df.beer)
 o.to_csv(a.out,index=False)
