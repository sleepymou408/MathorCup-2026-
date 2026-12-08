"""One-command Round 4 delivery verification. Existing release files are read only."""
import argparse,json,os,subprocess,sys,tempfile
from contextlib import redirect_stdout,redirect_stderr
from pathlib import Path
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','LOKY_MAX_CPU_COUNT'):os.environ[k]='1'
os.environ['PYTHONUTF8']='1'
ROOT=Path(__file__).resolve().parent
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--from-raw',action='store_true',help='Also replay both locked formal fits and the recipe cross-check in a separate copy')
    ap.add_argument('--workers',type=int,default=2,help='Q2 formal repeat workers in --from-raw mode (1 to 3)')
    args=ap.parse_args()
    if not 1<=args.workers<=3:ap.error('--workers must be between 1 and 3')
    from integration.validate import files_and_contract,q1_metrics,q2_metrics,audit,write
    base=ROOT/'outputs/integration/runtime';base.mkdir(parents=True,exist_ok=True)
    out=Path(tempfile.mkdtemp(prefix='round4_',dir=base));result={}
    print(f'Round 4 evidence: {out}',flush=True)
    for name,run in [('freeze',files_and_contract),('Q1',lambda:q1_metrics(out)),('Q2',q2_metrics),('audit',lambda:audit(out))]:
        print(f'Checking {name}',flush=True)
        with (out/(name+'.txt')).open('w',encoding='utf8') as f,redirect_stdout(f),redirect_stderr(f):result[name]=run()
    with (out/'pytest.txt').open('w',encoding='utf8') as fp:
        proc=subprocess.run([sys.executable,'-m','pytest','-q'],cwd=ROOT,stdout=fp,stderr=subprocess.STDOUT)
    if proc.returncode:
        print((out/'pytest.txt').read_text(encoding='utf8',errors='replace'),file=sys.stderr)
        raise SystemExit(proc.returncode)
    result['pytest']=(out/'pytest.txt').read_text(encoding='utf8',errors='replace').strip().splitlines()[-1]
    if args.from_raw:
        from integration.formal_replay import run
        result['from_raw']=run(out,args.workers)
    # Check the input and release fingerprints again after all subprocesses have exited.
    assert files_and_contract()==result['freeze']
    result['frozen_before_after_identical']=True
    write(out/'acceptance.json',result)
    print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)
    return out
if __name__=='__main__':main()
