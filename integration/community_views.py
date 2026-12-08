"""Create field-level contract-labelled views of the immutable historical outputs."""
import csv
from collections import Counter,defaultdict
from pathlib import Path
from shared.q1_data_loader import community_map
BASE=Path(__file__).resolve().parent
def render(out):
    q1=BASE.parent/'outputs/q1';mapping=community_map();out.mkdir(parents=True,exist_ok=True)
    def read(name):
        with (q1/name).open(encoding='utf-8-sig',newline='') as h:return list(csv.DictReader(h))
    def write(name,rows):
        with (out/name).open('w',encoding='utf-8',newline='') as h:
            w=csv.DictWriter(h,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
    shifts=read('q1_chemical_shifts.csv')
    old={r['field']:r['community'] for r in shifts if r['field'] in mapping};assert set(old)==set(mapping)
    assert {k for k in old if old[k]=='M4'}=={k for k in mapping if mapping[k]=='C3'}
    write('fields.csv',[dict(field=k,community=mapping[k],historical_round4=old[k]) for k in old])
    groups=Counter((o,mapping[k]) for k,o in old.items())
    write('membership_counts.csv',[dict(historical_round4=o,community=c,n_fields=n) for (o,c),n in sorted(groups.items())])
    tables=[('q1_chemical_shifts.csv','field'),('q1_shap_mediation.csv','entity'),('q1_external_validation.csv','feature_or_descriptor')]
    for n,key in tables:
        rows=[]
        for r in read(n):
            if r[key] not in mapping or (n=='q1_shap_mediation.csv' and r['entity_type']!='compound'):continue
            if r['community']!=old[r[key]]:raise ValueError(f"{n}: inconsistent historical grouping")
            rows.append({**r,'community':mapping[r[key]],'historical_community':r['community']})
        write(n,rows)
    return len(mapping)
if __name__=='__main__':print(render(BASE/'communities'))
