"""Export the historical development repeat for portable replay, ignoring all other repeat rows."""
import csv,gzip,io,subprocess
from shared.contract_config import PROJECT_ROOT,OUTPUT_Q2_DIR
def main():
    dest=OUTPUT_Q2_DIR/'_round4/r3_rep0_samples.csv.gz';dest.parent.mkdir(parents=True,exist_ok=True)
    src=subprocess.check_output(['git','show','db28b0f:outputs/q2/r3_sample_predictions.csv.gz'],cwd=PROJECT_ROOT)
    with gzip.open(io.BytesIO(src),'rt',encoding='utf-8-sig',newline='') as inp,gzip.open(dest,'wt',encoding='utf8',newline='') as out:
        r=csv.DictReader(inp);w=csv.DictWriter(out,fieldnames=r.fieldnames);w.writeheader();n=0
        for row in r:
            if row['split_id'].startswith('r0_'):w.writerow(row);n+=1
    if n!=4000:raise RuntimeError('Expected 4,000 development presentations')
if __name__=='__main__':main()
