"""Record immutable inputs, environment, and protected ref checks after the run."""
import json,sys,hashlib,subprocess
import importlib.metadata as md
from pathlib import Path
from shared.contract_config import PROJECT_ROOT,OUTPUT_Q2_DIR,DATA_DIR
def git(*args,where=PROJECT_ROOT):
    return subprocess.check_output(['git',*args],cwd=where)
def main(q1):
    def h(p):return hashlib.sha256(p.read_bytes()).hexdigest()
    tr=git('worktree','list','--porcelain').decode().splitlines()
    primary=Path(tr[0].split(' ',1)[1])
    fixed={'refs/heads/main':'1b9a3769cb211ac3418a7eef896c2d69305a2d46a7508fc6585a666f3c1cba7c',
           'refs/heads/q2/overnight-opt':'739cfc2301463a5d80d4390d7093702bd23f7df296b81b68beaef5b3f3178375',
           'refs/heads/q2/round2-breakthrough':'9a50841b9da8c000aec250409042a71b41c2e50fc26e2500e3c78e448a67e1a3',
           'refs/heads/q2/trimodal-brewguard':'9a50841b9da8c000aec250409042a71b41c2e50fc26e2500e3c78e448a67e1a3'}
    protection={k:git('rev-parse',k).decode().strip()==v for k,v in fixed.items()}
    remote_probe=subprocess.run(['git','show-ref','--verify','--quiet','refs/remotes/origin/semifinal-q1-fused'],cwd=primary).returncode
    assert all(protection.values()) and remote_probe==1
    assert not git('status','--porcelain',where=primary).strip()
    locked={}
    for repo,base,prefix in [(PROJECT_ROOT,'9a50841','Q2'),(q1,'fa9e6f8','Q1')]:
        paths=['shared/contract_config.py','shared/splits_3x5.json','shared/data_loader.py']
        if prefix=='Q2':paths+=['outputs/q2/q2_paper_section.md']
        for n in paths:
            diff=git('diff',base,'--',n,where=repo);assert not diff
            locked[prefix+'/'+n]=h(repo/n)
    import csv,io
    schemas={}
    for file in sorted(OUTPUT_Q2_DIR.glob('q2_*.csv')):
        source=git('show','9a50841:'+file.relative_to(PROJECT_ROOT).as_posix()).decode('utf-8-sig')
        oldcols=next(csv.reader(io.StringIO(source)))
        with file.open(encoding='utf-8-sig',newline='') as stream:newcols=next(csv.reader(stream))
        absent=set(oldcols)-set(newcols)
        assert not absent,(file,absent)
        schemas[file.name]=dict(original_fields=len(oldcols),retained=len(oldcols),added=sorted(set(newcols)-set(oldcols)))
    for name in ('q2_batch_demo_cases.json','q2_q1_recipe_cross_check.json','q2_instrument_protocol.json'):
        file=OUTPUT_Q2_DIR/name;old=json.loads(git('show','9a50841:'+file.relative_to(PROJECT_ROOT).as_posix()));new=json.loads(file.read_bytes())
        assert not(set(old)-set(new))
        collections={}
        for key,rows in old.items():
            if isinstance(rows,list) and rows and isinstance(rows[0],dict):
                required=set.intersection(*(set(row) for row in rows))
                assert new[key] and all(required<=set(row) for row in new[key])
                collections[key]=sorted(required)
        schemas[name]=dict(retained_top_level=sorted(old),retained_record_fields=collections)
    (OUTPUT_Q2_DIR/'round3/schema_compatibility.json').write_text(json.dumps(schemas,indent=2),encoding='utf8')
    archive=json.loads(git('show','9a50841:outputs/q2/q2_audit_report.json'))['input_sha256']
    inputs={k:h(DATA_DIR/k) for k in ('1.csv','2.csv','4.csv','7.csv')}
    for k in ('1.csv','2.csv','4.csv'):assert next(v for name,v in archive.items() if name.endswith('/'+k))==inputs[k]
    r=dict(python=sys.executable,python_version=sys.version,
        packages={k:md.version(k) for k in ['numpy','pandas','scipy','scikit-learn','torch','networkx','lightgbm','xgboost','matplotlib']},
        protected_refs=protection,protected_values=fixed,q1_ref_note='Fetch refspec tracks main only; Q1 read from FETCH_HEAD. No Q1 remote-tracking ref existed or was written.',
        root_worktree_clean=True,original_files=locked,official_inputs_sha256=inputs,
        raw_input_comparison='1,2,4 against the archived Round-2 audit; 7 recorded for replay; attachment 8 only its allowed physical-threshold sheet in Q1.',
        model_hashes={str(p.relative_to(PROJECT_ROOT)):h(p) for p in (PROJECT_ROOT/'q2').glob('*.py')},
        splits_semantically_equal=all(set(a['test'])==set(b['test_beers']) for a,b in zip(json.loads((q1/'shared/splits_3x5.json').read_text())['splits'],json.loads((PROJECT_ROOT/'shared/splits_3x5.json').read_text())['splits'])))
    assert r['splits_semantically_equal']
    (OUTPUT_Q2_DIR/'round3/provenance.json').write_text(json.dumps(r,indent=2),encoding='utf8')
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--q1-root',type=Path,required=True);main(p.parse_args().q1_root)
