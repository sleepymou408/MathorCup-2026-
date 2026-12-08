"""Build the portable integrity manifest directly from the three immutable Git parents."""
import hashlib,json,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def git(*a):return subprocess.check_output(['git',*a],cwd=ROOT)
def dump(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
def main():
    plan={'1b20907':['outputs/q1','q1/round4_model.py','q1/round4_predict.py','q1/round3_predict.py','shared/reference'],
          'dd515a3':['outputs/q2','q2','shared/data_loader.py','shared/splits_3x5.json','shared/louvain_communities_231.json'],
          '98cb507':['shared/contract_config.py','shared/louvain_communities_q1_flat.json']}
    entries={};counts={}
    proc=subprocess.Popen(['git','cat-file','--batch'],cwd=ROOT,stdin=subprocess.PIPE,stdout=subprocess.PIPE)
    try:
        for rev,paths in plan.items():
            names=git('ls-tree','-rz',rev,'--',*paths).split(b'\0');counts[rev]=0
            for rec in filter(None,names):
                meta,filename=rec.split(b'\t');n=filename.decode('utf8');oid=meta.split()[2]
                proc.stdin.write(oid+b'\n');proc.stdin.flush();line=proc.stdout.readline();size=int(line.split()[2])
                b=proc.stdout.read(size);assert proc.stdout.read(1)==b'\n';current=(ROOT/n).read_bytes()
                binary=(b'\0' in b) or (Path(n).suffix.lower() in {'.zip','.png','.pdf','.npz','.gz','.joblib','.pkl'})
                if binary:
                    assert b==current,n;mode='raw'
                else:
                    b=b.replace(b'\r\n',b'\n');assert b==current.replace(b'\r\n',b'\n'),n;mode='lf'
                entries[n]=dict(source=rev,git_blob=oid.decode(),mode=mode,sha256=hashlib.sha256(b).hexdigest());counts[rev]+=1
    finally:
        proc.stdin.close();proc.wait()
    ids=json.loads(git('show','1b20907:shared/splits_3x5.json'))['splits']
    semantic=hashlib.sha256(json.dumps(ids,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()
    dump(ROOT/'integration/frozen_files.json',dict(parents={r:git('rev-parse',r).decode().strip() for r in plan},
        counts=counts,q1_original_splits_semantic_sha256=semantic,integration_config_bytes_sha256=hashlib.sha256((ROOT/'shared/contract_config.py').read_bytes()).hexdigest(),files=entries))
    print(counts)
if __name__=='__main__':main()
