"""Run all six original table rows on the locked splits. Shards write separate files."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','LOKY_MAX_CPU_COUNT'):os.environ[key]='1'
import argparse,json,hashlib,sys,shutil
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np,pandas as pd
from shared.contract_config import PROJECT_ROOT,OUTPUT_Q2_DIR
from q2.r4_release import LOCK as SPEC
from q2.eval_instrument_block_missing import SupplementalEvaluation,aggregate,digest,STRESS_RAW,FRONT_RAW,MANIFEST
from q2.run_q2 import run_experiments,_aggregate_cv_metrics
WORK=OUTPUT_Q2_DIR/'_round4/formal'
def lock_fingerprints(target):
    return {'round3_lock_sha256':digest(target/'round3/lock.json'),'round4_lock_sha256':digest(SPEC)}
def run_one(i):
    import contextlib,warnings,os
    warnings.filterwarnings('ignore')
    if not SPEC.exists():raise RuntimeError("Formal lock is missing")
    path=WORK/f'rep{i}';path.mkdir(parents=True,exist_ok=True)
    with (path/'run.txt').open('w',encoding='utf8',buffering=1) as h,contextlib.redirect_stdout(h),contextlib.redirect_stderr(h):
        run_experiments(out_dir=path,supplemental=SupplementalEvaluation(path),fold_indices=range(5*i,5*i+5))
        (path/'complete.json').write_text(json.dumps(dict(rep=i,lock=digest(SPEC))))
    return i
def assemble_shards(dirs=None):
    dirs=dirs or [WORK/f'rep{i}' for i in range(3)]
    for i,p in enumerate(dirs):
        if json.loads((p/'complete.json').read_text())!=dict(rep=i,lock=digest(SPEC)):raise RuntimeError('Incomplete shard')
    target=OUTPUT_Q2_DIR
    def combine(n):
        f=pd.concat([pd.read_csv(p/n,float_precision="round_trip") for p in dirs],ignore_index=True)
        f.to_csv(target/n,index=False,encoding='utf-8-sig');return f
    f=combine('q2_fold_level_records.csv')
    assert len(f)==6*15*16 and not f.duplicated(['model','split_id','mcar_rep','missing_rate']).any()
    _aggregate_cv_metrics(f).to_csv(target/'q2_cv_metrics_by_missing_rate.csv',index=False,encoding='utf-8-sig')
    cp=combine('q2_conformal_fold_records.csv')
    cp.drop(columns=['split_id','mcar_rep']).groupby('missing_rate').mean().reset_index().to_csv(target/'q2_conformal_calibration.csv',index=False,encoding='utf-8-sig')
    eb=combine('q2_eb_fold_records.csv')
    eb.drop(columns=['split_id','mcar_rep']).groupby(['missing_rate','reference_truth','method']).mean().reset_index().to_csv(target/'q2_style_eb_threshold_comparison.csv',index=False,encoding='utf-8-sig')
    for n in (STRESS_RAW,FRONT_RAW,'round2_fitted_parameters.csv','r3_sample_predictions.csv.gz'):combine(n)
    for n in ('q2_batch_demo_cases.json','q2_kaggle_sanity_check.json'):shutil.copy2(dirs[0]/n,target/n)
    groups=sum([json.loads((p/'r3_calibration_groups.json').read_text()) for p in dirs],[])
    (target/'r3_calibration_groups.json').write_text(json.dumps(groups))
    files=[np.load(p/'r3_heldout.npz',allow_pickle=False) for p in dirs]
    np.savez_compressed(target/'round4/heldout_predictions.npz',**{k:np.concatenate([d[k] for d in files]) for k in files[0].files})
    iv=[np.load(p/'r4_intervals.npz',allow_pickle=False) for p in dirs]
    np.savez_compressed(target/'round4/heldout_intervals.npz',**{k:np.concatenate([d[k] for d in iv]) for k in iv[0].files})
    meta=[json.loads((p/MANIFEST).read_text(encoding='utf8')) for p in dirs];m=meta[0].copy()
    for k in ('model_code_sha256','splits_sha256','dropped_columns','shared_sha256','library_versions'):
        assert all(a[k]==m[k] for a in meta),k
    m['heldout_folds']=sum([v['heldout_folds'] for v in meta],[])
    m['captured_sha256']={k:digest(target/k) for k in (STRESS_RAW,FRONT_RAW)}
    m.update(lock_fingerprints(target))
    (target/MANIFEST).write_text(json.dumps(m,ensure_ascii=False,indent=2),encoding='utf8')
    aggregate(target)
    for i,p in enumerate(dirs):shutil.copy2(p/'run.txt',target/f'round4/formal_rep{i}.txt')
    print('Merged 15 locked folds and 16 masks per fold per model',flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--workers',type=int,default=2)
    ap.add_argument('--repeats',nargs='+',type=int,default=[0,1,2]);ap.add_argument('--merge-only',action='store_true')
    a=ap.parse_args()
    if not a.merge_only:
        with ProcessPoolExecutor(max_workers=a.workers) as e:
            for i in e.map(run_one,a.repeats):print('Finished rep',i,flush=True)
    assemble_shards()
