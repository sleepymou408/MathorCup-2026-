import argparse,json
import numpy as np,pandas as pd
from sklearn.metrics import r2_score
from q1.round3_cv import ROOT,OUT,SAVE,raw,TARGETS,fold
from q1.round3_trees import predict as tree,additional_targets
from q1.round4_model import FAMILIES,predict
D=OUT/'round4'
def anchor(x,y,c,tr,te,rep):
    p,_=fold(x,y,c,tr,te,rep);p.update(tree(x,y,additional_targets(),c,tr,te,p,2027+rep));sel=json.loads((SAVE/'lock.json').read_text())['selected']
    return np.column_stack([p[sel[j]][:,k] for k,j in enumerate(TARGETS)])
def go(phase):
    specs=json.loads((D/'lock.json').read_text()) if phase=='formal' else None
    data=raw();x,y,c=data;sp=json.loads((ROOT/'shared/splits_3x5.json').read_text())['splits']
    base=json.loads((SAVE/'lock.json').read_text())['selected'];rows=[];regs=[]
    if phase=='dev':archive=pd.read_csv(SAVE/'dev_oof.csv.gz');assert set(archive.rep)=={0}
    for s in sp:
        r=s['repeat']-1;f=s['fold']-1
        if phase=='dev' and r:continue
        tr,te=(np.array(s[k])-1 for k in ('train','test'))
        if phase=='dev':
            def ref(j):
                m=base[j];return archive[(archive.fold==f)&(archive.target==j)&(archive.model==m)].set_index('beer').loc[te+1,'pred']
            old=np.column_stack([ref(j) for j in TARGETS])
        else:old=anchor(x,y,c,tr,te,r)
        paths,reg=predict(x[tr],y[tr],x[te],c)
        for j,t in enumerate(TARGETS):
            vals={'r3':old[:,j]}
            for h,name in enumerate(FAMILIES):
                for w in (.35,.65,1.):
                    vals[f'{name}_{w:.2f}']=(1-w)*old[:,j]+w*paths[:,j,h]
                regs.append(dict(rep=r,fold=f,target=t,family=name,ridge=reg[j,h]))
            if phase=='formal':vals={'r3':vals['r3'],'r4':vals[specs['models'][t]]}
            for name,val in vals.items():
                rows.extend(dict(rep=r,fold=f,beer=int(b)+1,target=t,model=name,pred=p,truth=v) for b,p,v in zip(te,val,y[te,j]))
        print(phase,r,f,flush=True)
    df=pd.DataFrame(rows);df.to_csv(D/(phase+'_oof.csv.gz'),index=False);pd.DataFrame(regs).to_csv(D/(phase+'_ridge.csv'),index=False)
    return df
def decide(d):
    records=[];pick={}
    for t,g in d.groupby('target'):
        p=g.pivot(index=['rep','fold','beer','truth'],columns='model',values='pred');y=p.index.get_level_values('truth').to_numpy();floor=y.min();v=y>floor+1e-8
        base=p.r3.to_numpy();e0=base-y
        for m in p:
            e=p[m].to_numpy()-y;delta=r2_score(y,p[m])-r2_score(y,base);dm=np.abs(e).mean()-np.abs(e0).mean()
            wins=int((pd.Series(e**2-e0**2,index=p.index).groupby('fold').mean()<0).sum())
            tail=e[v].mean()-e0[v].mean()
            ok=delta>=.003 and dm<-.0005 and wins>=3 and (t!='taste_cabbage' or tail>=-.05)
            records.append(dict(target=t,model=m,delta_r2=delta,delta_mae=dm,mse_fold_wins=wins,above_floor_bias_change=tail,eligible=ok))
        group=[z for z in records if z['target']==t and z['eligible']]
        pick[t]=max(group,key=lambda z:z['delta_r2']-z['delta_mae'])['model'] if group else 'r3'
    for z in records:z['decision']='KEEP' if z['model']==pick[z['target']] else ('CONTROL' if z['model']=='r3' else 'REVERT')
    pd.DataFrame(records).to_csv(D/'model_ledger.csv',index=False);(D/'model_choice.json').write_text(json.dumps(pick,indent=2))
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('phase',choices=['dev','formal']);a=ap.parse_args();d=go(a.phase)
    if a.phase=='dev':decide(d)
