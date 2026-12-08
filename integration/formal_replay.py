"""Optional cold replay in a new tree. The release checkout is never a write target."""
from pathlib import Path
import json,os,shutil,subprocess,sys
import numpy as np
from integration.validate import ROOT,Q1,Q2,DATA_DIR,load,same,sha

def prepare(dst):
    dst.mkdir()  # fail closed if any previous result is present
    for part in ('shared','q1','q2'):
        shutil.copytree(ROOT/part,dst/part,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    for p in ROOT.glob('*协议.md'):shutil.copyfile(p,dst/p.name)
    raw=dst/'附件';raw.mkdir()
    # Only copy data as opaque files. The Q1 recipe reader opens the one permitted threshold sheet.
    for n in ('1.csv','2.csv','4.csv','7.csv','8.xlsx','beer_data_set.csv'):shutil.copyfile(DATA_DIR/n,raw/n)
    def copy(src,dest):
        dest.parent.mkdir(exist_ok=True,parents=True)
        if src.is_dir():shutil.copytree(src,dest)
        else:shutil.copyfile(src,dest)
    a=dst/'outputs/q1';b=dst/'outputs/q2';selected=load(Q1/'round4/lock.json')['recipe']
    for n in ('q1_style_matching.csv','round3','round4/dev_oof.csv.gz','round4/lock.json','round4/control'):
        copy(Q1/n,a/n)
    if selected!='control':copy(Q1/'round4'/selected,a/'round4'/selected)
    for n in ('round3/lock.json','round3/cross/cross_2x2.csv','round4/lock.json'):
        copy(Q2/n,b/n)
    return a,b

def run(out,workers):
    dst=out/'raw_replay';a,b=prepare(dst)
    env=os.environ.copy();env.pop('PYTHONPATH',None);env['PYTHONDONTWRITEBYTECODE']='1'
    def command(name,*args):
        print('Locked replay:',name,flush=True)
        log=out/(name+'.txt')
        with log.open('w',encoding='utf8') as h:
            status=subprocess.run([sys.executable,*args],cwd=dst,env=env,stdout=h,stderr=subprocess.STDOUT).returncode
        if status:raise RuntimeError(f'{name} exited {status}. See {log}')
    command('q1_formal','-m','q1.r4_experiment','formal')
    command('q1_recipes','q1/04_counterfactual_recipes.py')
    command('q1_replay_metrics','-m','q1.r4_verify')
    command('q2_formal','-m','q2.r4_formal','--workers',str(workers))
    command('q1_q2_leave_one_out','-m','q2.r4_cross','--q1',str(a.resolve()))
    q1_tables=['round4/formal_oof.csv.gz','round4/formal_ridge.csv','round4/formal_intervals.csv.gz','round4/repeat_comparison.csv','q1_cv_model_comparison.csv',
               'q1_counterfactual_consensus.csv','q1_counterfactual_recipes.csv','q1_counterfactual_vectors_231.csv','recipe_paired.csv','recipe_proxy.csv']
    for n in q1_tables:same(Q1/n,a/n)
    assert load(a/'round4/acceptance.json')==load(Q1/'round4/acceptance.json')
    q2_tables=[n.name for n in Q2.glob('q2_*.csv')]+['r3_sample_predictions.csv.gz','round2_fitted_parameters.csv',
        'round4/cross/cross_2x2.csv','round4/cross/faults.csv','round4/cross/sensory.csv','round4/cross/paired_interaction.csv']
    for n in q2_tables:same(Q2/n,b/n)
    assert load(Q2/'r3_calibration_groups.json')==load(b/'r3_calibration_groups.json')
    assert load(Q2/'round4/cross/recipe_input_sha256.json')==load(b/'round4/cross/recipe_input_sha256.json')
    arrays=0
    for n in ['heldout_predictions.npz','heldout_intervals.npz']:
        with np.load(Q2/'round4'/n,allow_pickle=False) as left,np.load(b/'round4'/n,allow_pickle=False) as right:
            assert set(left)==set(right)
            for k in left:
                x,y=left[k],right[k]
                assert x.dtype==y.dtype and x.shape==y.shape and sha(np.ascontiguousarray(x).tobytes())==sha(np.ascontiguousarray(y).tobytes()),k
                arrays+=1
    return dict(q1_tables=len(q1_tables),q2_tables=len(q2_tables),heldout_arrays=arrays,
                max_numeric_delta=0,release_mutated=False,model_or_threshold_selection=False)
