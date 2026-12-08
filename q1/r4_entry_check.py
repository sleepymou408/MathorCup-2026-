"""Test the deployed raw-unit input path on unseen profiles against frozen OOF values."""
from shared.q1_data_loader import q1_splits
from shared.contract_config import DATA_DIR
import json,numpy as np,pandas as pd
from q1.round4_predict import predict_profiles
from q1.r4_experiment import ROOT,D,TARGETS
def main():
    sp=q1_splits()[0]
    ids=sp['test'];raw=pd.read_csv(DATA_DIR/'1.csv').set_index('beer',drop=False)
    ref=pd.read_csv(D/'formal_intervals.csv.gz',float_precision='round_trip')
    ref=ref[(ref.rep==0)&(ref.fold==0)].pivot(index='beer',columns='target',values='r4')
    def diff(query):
        out=predict_profiles(raw.loc[query],sp['train'])
        return float(np.max(abs(out[TARGETS].to_numpy()-ref.loc[query,TARGETS].to_numpy())))
    small=diff(ids[:3]);full=diff(ids)
    assert small<1e-12 and full==0.
    (D/'entry_check.json').write_text(json.dumps(dict(source_units='official 1.csv storage units',reference_count=len(sp['train']),held_out_ids=ids[:3],endpoints=len(TARGETS),max_error=small,
        official_batch_ids=ids,official_batch_max_error=full,alternate_batch_max_error=small),indent=2))
if __name__=='__main__':main()
