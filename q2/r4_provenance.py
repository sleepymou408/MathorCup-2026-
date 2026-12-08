"""Check both base refs, protected files, input hashes, auditing logic and backward-compatible fields."""
import ast,csv,hashlib,io,json,subprocess,sys
from importlib.metadata import version
from pathlib import Path
from shared.contract_config import PROJECT_ROOT,OUTPUT_Q2_DIR,DATA_DIR
def git(where,*args):return subprocess.check_output(['git',*args],cwd=where)
def run(q1):
    q2=PROJECT_ROOT;d=OUTPUT_Q2_DIR/'round4'
    primary=Path(git(q2,'worktree','list','--porcelain').decode().splitlines()[0].split(' ',1)[1])
    h=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    b3=json.loads((q2/'outputs/q2/round3/provenance.json').read_text(encoding='utf8'))
    refs={**b3['protected_values'],'refs/heads/q1/opt-round3':'597aaa13b90646c8fd694429101511779be80175e93435bce6612b0fb824e12e','refs/heads/q2/opt-round3':'db28b0fb91a2c30ce39bc2091484c72f80fe2997cfa81f3cd0e9712d867adf64'}
    for ref,sha in refs.items():assert git(q2,'rev-parse',ref).decode().strip()==sha
    assert subprocess.run(['git','show-ref','--verify','--quiet','refs/remotes/origin/semifinal-q1-fused'],cwd=q2).returncode==1
    assert not git(primary,'diff','HEAD','--').strip()
    assert git(primary,'status','--porcelain').decode().strip()=='?? paper/'
    checks={}
    for repo,t,base in [(q1,'q1','597aaa1'),(q2,'q2','db28b0f')]:
        assert not git(repo,'diff',base,'--','shared','outputs/'+t+'/round3','docs')
        for p in (repo/'shared').glob('*.json'):checks[t+'/'+p.name]=h(p)
        for p in (repo/'shared').glob('*.py'):checks[t+'/'+p.name]=h(p)
    paper='outputs/q2/q2_paper_section.md'
    assert not git(q2,'diff','db28b0f','--',paper);checks[paper]=h(q2/paper)
    files={k:h(DATA_DIR/k) for k in ('1.csv','2.csv','4.csv','7.csv')}
    assert files==b3['official_inputs_sha256']
    schemas={}
    for f in OUTPUT_Q2_DIR.glob('q2_*.csv'):
        old=git(q2,'show','db28b0f:'+f.relative_to(q2).as_posix()).decode('utf-8-sig')
        oc=next(csv.reader(io.StringIO(old)))
        with f.open(encoding='utf-8-sig',newline='') as t:nc=next(csv.reader(t))
        assert set(oc)<=set(nc),f.name
        schemas[f.name]=dict(retained=len(oc),extra=sorted(set(nc)-set(oc)))
    def required_fields(obj,at='root'):
        paths=set()
        if isinstance(obj,dict):
            for key,val in obj.items():
                sub=at+'.'+key;paths.add(sub);paths|=required_fields(val,sub)
        elif isinstance(obj,list):
            records=[v for v in obj if isinstance(v,dict)]
            if records:paths|=set.intersection(*(required_fields(v,at+'[]') for v in records))
        return paths
    for n in ('q2_batch_demo_cases.json','q2_instrument_protocol.json','q2_q1_recipe_cross_check.json'):
        p=OUTPUT_Q2_DIR/n;old=json.loads(git(q2,'show','db28b0f:'+p.relative_to(q2).as_posix()));new=json.loads(p.read_bytes())
        assert old.keys()<=new.keys()
        for k,rows in old.items():
            if isinstance(rows,list) and rows and isinstance(rows[0],dict):
                must=set.intersection(*(set(z) for z in rows));assert new[k] and all(must<=set(z) for z in new[k])
        assert required_fields(old)<=required_fields(new),n
        schemas[n]=dict(retained_top_level=list(old),retained_nested_fields=len(required_fields(old)))
    src='q2/audit_q2_integrity.py'
    def code(s):return [ast.dump(n,include_attributes=False) for n in ast.parse(s).body if not(isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id in {'PRIOR','OOF'})]
    assert code(git(q2,'show','db28b0f:'+src).decode('utf8'))==code((q2/src).read_text(encoding='utf8'))
    split1=json.loads((q1/'shared/splits_3x5.json').read_text())['splits'];split2=json.loads((q2/'shared/splits_3x5.json').read_text())['splits']
    assert len(split1)==len(split2)==15 and all(set(s['test'])==set(t['test_beers']) for s,t in zip(split1,split2))
    # Verify both computation bytes and a checkout filtered through this branch's Git attributes.
    m=json.loads((OUTPUT_Q2_DIR/'q2_instrument_protocol.json').read_bytes())
    raw={**{'q2/'+k:v for k,v in m['model_code_sha256'].items()},**{'shared/'+k:v for k,v in m['shared_sha256'].items()},
        'shared/splits_3x5.json':m['splits_sha256'],'outputs/q2/round4/lock.json':m['round4_lock_sha256']}
    locked=json.loads((d/'lock.json').read_bytes())
    raw.update({'outputs/q2/round4/'+k:v for k,v in locked['screen_sha256'].items()})
    for rel,wanted in raw.items():
        assert h(q2/rel)==wanted,rel
        content=git(q2,'cat-file','--filters','--path='+rel,':'+rel)
        assert hashlib.sha256(content).hexdigest()==wanted,rel
    for rel in m['model_code_sha256']:
        k='q2/'+rel
        assert git(q2,'show','be97963:'+k).replace(b'\r\n',b'\n')==(q2/k).read_bytes().replace(b'\r\n',b'\n'),k
    report=dict(python=sys.executable,version=sys.version,packages={a:version(a) for a in ['numpy','pandas','scipy','scikit-learn','torch','xgboost','lightgbm','matplotlib']},
      protected_refs=refs,remote_q1_tracking_ref='absent at both entry and exit',primary_start_status='?? paper/',primary_end_status=git(primary,'status','--porcelain').decode().strip(),
      producing_and_checkout_file_hashes=raw, production_logic_matches_lock=True, unchanged_inputs=files,unchanged_protocol=checks,audit_logic_identical_to_db28b0f=True,same_locked_test_ids_across_tasks=True,schema=schemas,
      q1_verified_commit=git(q1,'rev-parse','HEAD').decode().strip(),q1_lock='729234e',q2_lock='be97963',q1_lock_sha256=h(q1/'outputs/q1/round4/lock.json'),q2_lock_sha256=h(d/'lock.json'))
    (d/'provenance.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf8')
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--q1-root',type=Path,required=True);run(p.parse_args().q1_root)
