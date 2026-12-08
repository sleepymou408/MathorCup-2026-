"""Replay the original Rep-0 kernel/marker screen in a separate directory and compare its raw tables."""
import argparse,hashlib,json
from pathlib import Path
from q2 import r4_pointdev
from shared.contract_config import OUTPUT_Q2_DIR
def run(cache):
    actual=OUTPUT_Q2_DIR/'round4'
    target=OUTPUT_Q2_DIR/'_round4/screen_replay'
    target.mkdir(parents=True,exist_ok=True)
    r4_pointdev.D=target
    r4_pointdev.run(cache)
    check={}
    for n in ['point_screen.csv','beer57_screen.csv']:
        a,b=(hashlib.sha256((p/n).read_bytes()).hexdigest() for p in [actual,target])
        check[n]=dict(original_sha256=a,replay_sha256=b,byte_identical=a==b)
    (actual/'development_screen_replay.json').write_text(json.dumps(check,indent=2),encoding='utf8')
    if not all(v['byte_identical'] for v in check.values()):raise ValueError(check)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--cache',type=Path,required=True);run(p.parse_args().cache)
