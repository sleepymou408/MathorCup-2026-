"""Test the deployed raw-unit input path on unseen profiles against frozen OOF values."""
import json,numpy as np,pandas as pd
from q1.round4_predict import predict_profiles
from q1.r4_experiment import ROOT,D,TARGETS
def main():
    sp=json.loads((ROOT/'shared/splits_3x5.json').read_text())['splits'][0]
    ids=sp['test'][:3];frame=pd.read_csv(ROOT/'附件/1.csv').set_index('beer',drop=False).loc[ids]
    out=predict_profiles(frame,sp['train']);f=pd.read_csv(D/'formal_intervals.csv.gz',float_precision='round_trip');f=f[(f.rep==0)&(f.fold==0)].pivot(index='beer',columns='target',values='r4').loc[ids,TARGETS]
    err=float(np.max(abs(out[TARGETS].to_numpy()-f.to_numpy())));assert err<1e-12
    (D/'entry_check.json').write_text(json.dumps(dict(source_units='official 1.csv storage units',reference_count=len(sp['train']),held_out_ids=ids,endpoints=len(TARGETS),max_error=err),indent=2))
if __name__=='__main__':main()
