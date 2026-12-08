"""Maintainer acceptance check using only the staged tree and four original CSVs."""
import json,subprocess,sys,tempfile,shutil
from pathlib import Path
from integration.validate import ROOT,DATA_DIR,write
def main():
    parent=Path(tempfile.gettempdir()).resolve()
    with tempfile.TemporaryDirectory(prefix='mathorcup-r4-',dir=parent) as name:
        tree=Path(name).resolve()
        assert tree.parent==parent and tree.name.startswith('mathorcup-r4-')
        subprocess.run(['git','checkout-index','--all','--prefix='+tree.as_posix()+'/'],cwd=ROOT,check=True)
        assert not (tree/'.git').exists()
        data=tree/'附件';data.mkdir()
        for n in ('1.csv','2.csv','4.csv','7.csv'):shutil.copyfile(DATA_DIR/n,data/n)
        proc=subprocess.run([sys.executable,'reproduce_round4.py'],cwd=tree,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,encoding='utf8',errors='replace')
        if proc.returncode:raise RuntimeError(proc.stdout)
        dirs=list((tree/'outputs/integration/runtime').glob('round4_*'));assert len(dirs)==1
        report=json.loads((dirs[0]/'acceptance.json').read_bytes())
        assert report['frozen_before_after_identical'] and report['audit']['status']=='PASS'
        dest=ROOT/'integration/acceptance'
        write(dest/'clean_checkout.json',dict(layout='root attachment directory only',git_metadata=False,
            raw_data=['1.csv','2.csv','4.csv','7.csv'],result=report))
        shutil.copyfile(dirs[0]/'pytest.txt',dest/'clean_checkout_pytest.txt')
        print(report['pytest'],report['audit'],flush=True)
if __name__=='__main__':main()
