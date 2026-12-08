"""Archive both worktrees' code, locked protocols, tables and evidence, excluding original attachments."""
import argparse
import hashlib
import io
import subprocess
import json
import zipfile
from pathlib import Path
from shared.contract_config import OUTPUT_Q2_DIR, PROJECT_ROOT

def pack(q1):
    q2=PROJECT_ROOT
    out=OUTPUT_Q2_DIR/'round4'
    target=out/'round4_evidence.zip'
    receipt=out/'round4_evidence.zip.sha256'
    inputs={}
    def add(repo,tag,p):
        if p.is_file() and p not in (target,receipt):
            name=tag+'/'+p.relative_to(repo).as_posix()
            if 'paper_section' in name or '__pycache__' in name: raise ValueError(name)
            inputs[name]=p
    for repo,task in [(q1,'q1'),(q2,'q2')]:
        for name in ('.gitattributes','.gitignore','README.md','原始数据放置清单.md','团队并行开发_全局口径与接口锁定协议.md'):add(repo,task.upper(),repo/name)
        for folder in (task,'tests','shared'):
            for suffix in ('*.py','*.json'):
                for p in (repo/folder).rglob(suffix):add(repo,task.upper(),p)
        folder_out=repo/'outputs'/task
        for p in (folder_out/'round4').rglob('*'):add(repo,task.upper(),p)
        needed=(['lock.json','dev_oof.csv.gz','formal_oof.csv.gz','formal_intervals.csv.gz','formal_interval_ids.json','acceptance.json'] if task=='q1' else ['lock.json','heldout_predictions.npz','beer57_sensory_risk.csv','point_comparison.csv','cross/cross_2x2.csv','provenance.json'])
        for name in needed:add(repo,task.upper(),folder_out/'round3'/name)
        for p in folder_out.glob('*'):
            if p.name.startswith(('q1_','q2_','r3_','fig3_','fig4_','fig5_','fig6_','fig7_')) or p.name in {
                'recipe_paired.csv','recipe_proxy.csv','round2_industrial_stress.png','round2_industrial_stress.pdf',
                'round2_triage_denominators.csv','round2_triage_policy_comparison.csv','round2_fitted_parameters.csv'}:
                if 'paper_section' not in p.name:add(repo,task.upper(),p)
    for p in (q2/'.planning/joint-round4').glob('*.md'):add(q2,'Q2',p)
    historical={}
    for repo,stage,commit in ((q1,'q1','597aaa1'),(q2,'q2','db28b0f')):
        paths=[stage,'shared','outputs/'+stage]
        archive=subprocess.check_output(['git','archive','--format=zip',commit,'--',*paths],cwd=repo)
        with zipfile.ZipFile(io.BytesIO(archive)) as original:
            for name in original.namelist():
                rel=Path(name)
                if not (rel.suffix in ('.py','.csv','.json') and 'paper_section' not in name):continue
                if '/'.join(rel.parts[:2])=='outputs/'+stage and not (rel.name.startswith(stage+'_') or rel.name=='round2_triage_denominators.csv'):continue
                historical['baselines/'+stage.upper()+'-'+commit+'/'+name]=original.read(name)
    digest=lambda x:hashlib.sha256(x).hexdigest()
    manifest={}
    with zipfile.ZipFile(target,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=4,allowZip64=True) as zipout:
        for name,p in sorted(inputs.items()):
            data=p.read_bytes();manifest[name]=dict(bytes=len(data),sha256=digest(data));zipout.writestr(name,data)
        for name,data in sorted(historical.items()):
            manifest[name]=dict(bytes=len(data),sha256=digest(data));zipout.writestr(name,data)
        zipout.writestr('SHA256SUMS.json',json.dumps(manifest,indent=1,ensure_ascii=False))
    with zipfile.ZipFile(target) as check:
        assert check.testzip() is None and set(check.namelist())==set(manifest)|{'SHA256SUMS.json'}
        assert json.loads(check.read('SHA256SUMS.json'))==manifest
        for name,m in manifest.items():
            data=check.read(name)
            if len(data)!=m['bytes'] or digest(data)!=m['sha256'] or digest(inputs[name].read_bytes() if name in inputs else historical[name])!=m['sha256']:
                raise ValueError(name)
    h=digest(target.read_bytes());receipt.write_text(h+'  '+target.name+'\n',encoding='ascii')
    print(f'{len(manifest)} verified source/evidence files ({len(historical)} historical) + internal manifest; {target.stat().st_size} bytes; SHA-256 {h}')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--q1-root',type=Path,required=True);pack(p.parse_args().q1_root)
