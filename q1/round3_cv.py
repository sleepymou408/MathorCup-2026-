"""Chemical-only paired Q1 CV. Development reads only the first repeat's splits.
Metrics pool 250 out-of-fold predictions within repeat before averaging repeats.
"""
from shared.q1_data_loader import q1_splits
from shared.contract_config import DATA_DIR
from pathlib import Path
import argparse, json, warnings
import numpy as np
import pandas as pd
from scipy.linalg import solve
from scipy.optimize import minimize
from scipy.special import ndtri
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge, ElasticNet, enet_path, LogisticRegression
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor
from shared.contract_config import IDENTITY_33,LOG10_37,GLOBAL_SEED
warnings.filterwarnings("ignore")
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/q1'
SAVE=OUT/'round3'
TARGETS=['body','aftertaste','overall','A_esters_all','bitternes','sweetness','aroma_cardboard','taste_cabbage','taste_apple']
BASE=['Ridge','ElasticNet','PLS','LGBM','XGB']
# Fixed measurement groups derived from chemical identities, without using importance tables.
BASIC='ethanol..v.v. bitterness color.EBC. CO2.PSI. glycerol pH GFS unfermentables kcalperc protein.g.L. betaglucan.mg.L. lactic_acid.mg.L. acetic_acid.g.L. SO2.mg.L. iron'.split()
EST='esters_sum ethyl_acetate ethyl_hexanoate ethyl_octanoate isopentyl_acetate phenethyl_acetate ethyl_decanoate ethyl_isovalerate ethyl_propionate isobutyl_acetate isoamyl_alcohol phenethyl_alcohol'.split()
FAULT='DMS CS2 DES H2S MeSH SO2.mg.L. sulfur_sum X2.3.butanedione acetaldehyde X.E..2.nonenal X4VG X3.methylbutanal'.split()
HOPS='aroma_hops_sum linalool geraniol citronellol alpha.humulene E.caryophyllene bitterness'.split()
IDS=['wide','panel','focused','adaptive','hurdle','stack']
def raw():
    x,t,z=[pd.read_csv(DATA_DIR/f'{i}.csv').sort_values('beer') for i in (1,4,7)]
    for d in [x,t,z]:np.testing.assert_array_equal(d.beer,np.arange(1,251))
    fields=list(x.drop(columns=['beer','beer_id','tasting_category_fine']))
    y=np.column_stack([(t if j<6 else z)[k] for j,k in enumerate(TARGETS)])
    return x[fields].to_numpy(),y,fields
class Transform:
    def fit(self,x,fields):
        self.cols=fields;self.eps={}
        for k,c in enumerate(fields):
            if c in IDENTITY_33:
                pos=x[:,k][x[:,k]>0];self.eps[k]=.5*pos.min() if len(pos) else 1e-6
        u=self.trans(x)
        self.med=np.nan_to_num(np.nanmedian(u,axis=0));self.knots=[np.sort(v[np.isfinite(v)]) for v in u.T]
        u=np.where(np.isfinite(u),u,self.med)
        self.mu=u.mean(0);sd=u.std(0); self.sd=np.where(sd>1e-12,sd,1)
        return self
    def trans(self,x):
        u=np.array(x,dtype=float,copy=True)
        for k,e in self.eps.items():u[:,k]=np.log10(np.maximum(0,u[:,k])+e)
        return u
    def apply(self,x):
        u=self.trans(x);u=np.where(np.isfinite(u),u,self.med)
        q=np.column_stack([ndtri((np.searchsorted(a,v,'left')+np.searchsorted(a,v,'right')+1)/(2*len(a)+2)) for a,v in zip(self.knots,u.T)])
        return u,(u-self.mu)/self.sd,q
def sim(a,b,w):
    w=w/w.sum();g=(a*w)@b.T
    dist=np.maximum((a*a@w)[:,None]+(b*b@w)[None,:]-2*g,0)
    return .4*g+.45*np.exp(-.60*dist)+.15*np.exp(-2.0*dist)
def kernel_bank(q,v,y,cols):
    n,p=q.shape
    def weight(names):return np.array([float(c in names) for c in cols])
    def solve_kernel(w,yy,reg):
        mu=yy.mean(0);return mu+sim(v,q,w)@solve(sim(q,q,w)+reg*np.eye(n),yy-mu,assume_a='pos')
    groups=[set(LOG10_37+IDENTITY_33+['esters_sum','aroma_hops_sum','acids_sum','sulfur_sum']),set(BASIC),set(EST),set(FAULT),set(HOPS)]
    broad=solve_kernel(np.ones(p),y,.68)
    panel,basic,ester,fault,hops=[solve_kernel(weight(g),y,.85) for g in groups]
    p0=.35*broad+.45*panel+.2*basic
    focus=[basic,basic,basic,ester,hops,basic,fault,fault,fault]
    targeted=np.column_stack([.35*broad[:,k]+.32*panel[:,k]+.33*z[:,k] for k,z in enumerate(focus)])
    yc=y-y.mean(0)
    corr=np.abs((q-q.mean(0)).T@yc)/np.maximum(1.e-10,(q.std(0)[:,None]*y.std(0)[None,:]*n))
    adaptive=np.column_stack([solve_kernel(.012+np.minimum(corr[:,k],.7)**2,y[:,k],.95) for k in range(y.shape[1])])
    h=targeted.copy()
    for j in range(6,9):
        floor=y[:,j].min();pos=y[:,j]>floor+1e-8
        if 1<pos.sum()<n-1:
            # Binary occurrence and conditional amplitude on the original label scale.
            w=.2+weight(groups[0])+.8*weight(groups[3])
            lr=LogisticRegression(C=.06,max_iter=400).fit(q*np.sqrt(w),pos)
            prob=lr.predict_proba(v*np.sqrt(w))[:,1]
            amp=y[pos,j]-floor
            cond=amp.mean()+sim(v,q[pos],w)@solve(sim(q[pos],q[pos],w)+2.5*np.eye(pos.sum()),amp-amp.mean(),assume_a='pos')
            h[:,j]=floor+prob*np.maximum(.02,cond)
    return np.stack([broad,p0,targeted,adaptive,h],axis=-1)
def simplex(pred,y):
    prior=np.array([.20,.25,.2,.25,.1]);weights=[]
    for j in range(y.shape[1]):
        err=pred[:,j]-y[:,j,None]; g=err.T@err/len(y);lam=.04*max(1.e-6,np.mean(np.diag(g)))
        res=minimize(lambda w:w@g@w+lam*np.sum((w-prior)**2),prior,jac=lambda w:2*g@w+2*lam*(w-prior),bounds=[(0,1)]*5,constraints=[dict(type='eq',fun=lambda w:w.sum()-1)],method='SLSQP',options={'ftol':1e-12})
        weights.append(res.x if res.success else prior)
    return np.array(weights)
def fold(x,y,cols,tr,te,rep):
    yy=y[tr]; ar=np.logspace(-1,4,25); ae=np.logspace(.5,-2.2,10);ratios=[.2,.5,.8]
    sr=np.zeros((len(ar),len(TARGETS)));se=np.zeros((len(ratios),len(ae),len(TARGETS)))
    inner=np.empty((len(tr),len(TARGETS),5))
    for it,iv in KFold(3,shuffle=True,random_state=2026).split(tr):
        tf=Transform().fit(x[tr[it]],cols)
        _,za,qa=tf.apply(x[tr[it]]);_,zv,qv=tf.apply(x[tr[iv]])
        yt=yy[it];mu=yt.mean(0);inner[iv]=kernel_bank(qa,qv,yt,cols)
        for i,alpha in enumerate(ar):
            pred=Ridge(alpha=alpha).fit(za,yt).predict(zv)
            sr[i]+=((pred-yy[iv])**2).sum(0)
        for j in range(len(TARGETS)):
            for k,l in enumerate(ratios):
                _,co,_=enet_path(za,yt[:,j]-mu[j],alphas=ae,l1_ratio=l,max_iter=1500,tol=.001)
                se[k,:,j]+=((mu[j]+zv@co-yy[iv,j,None])**2).sum(0)
    tf=Transform().fit(x[tr],cols)
    xt,zt,qt=tf.apply(x[tr]);xv,zv,qv=tf.apply(x[te]);bank=kernel_bank(qt,qv,yy,cols)
    ww=simplex(inner,yy)
    pred={k:bank[:,:,i] for i,k in enumerate(IDS[:-1])};pred['stack']=(ww*bank).sum(-1)
    for name in BASE:pred[name]=np.empty_like(y[te])
    for j in range(len(TARGETS)):
        k,i=np.unravel_index(np.argmin(se[:,:,j]),se[:,:,j].shape)
        models=[Ridge(alpha=ar[np.argmin(sr[:,j])]),ElasticNet(alpha=ae[i],l1_ratio=ratios[k],max_iter=1500,tol=.001),PLSRegression(n_components=3),
                LGBMRegressor(n_estimators=120,learning_rate=.05,max_depth=3,num_leaves=6,min_child_samples=12,subsample=.8,subsample_freq=1,colsample_bytree=.5,reg_alpha=.5,reg_lambda=2,n_jobs=1,random_state=2027+rep,verbosity=-1),
                XGBRegressor(n_estimators=120,learning_rate=.05,max_depth=3,min_child_weight=10,subsample=.8,colsample_bytree=.5,reg_alpha=.5,reg_lambda=3,n_jobs=1,random_state=2027+rep,verbosity=0)]
        for k,(name,model) in enumerate(zip(BASE,models)):
            aa,vv=(zt,zv) if k<3 else (xt,xv)
            pred[name][:,j]=model.fit(aa,yy[:,j]).predict(vv).ravel()
    return pred,ww
def main(phase):
    SAVE.mkdir(parents=True,exist_ok=True)
    if phase=='formal':
        spec=json.loads((SAVE/'lock.json').read_text(encoding='utf8'));chosen=spec['selected']
    else:chosen=None
    x,y,cols=raw(); splits=q1_splits()
    rows=[];weights=[]
    for sp in splits:
        rep=sp['repeat']-1; fi=sp['fold']-1
        if phase=='dev' and rep:continue
        tr,te=(np.asarray(sp[k])-1 for k in ['train','test'])
        pre,ww=fold(x,y,cols,tr,te,rep)
        from q1.round3_trees import predict as tree_predict,additional_targets
        if phase=='dev' or any(s in ('multi_tree','tree_kernel','tree_boost') for s in chosen.values()):
            pre.update(tree_predict(x,y,additional_targets(),cols,tr,te,pre,2027+rep))
        for m,pred in pre.items():
            for j,t in enumerate(TARGETS):
                if chosen and m not in BASE and m!=chosen[t]:continue
                rows.extend(dict(rep=rep,fold=fi,beer=b+1,target=t,model=m,truth=v,pred=p) for b,v,p in zip(te,y[te,j],pred[:,j]))
        for t,w in zip(TARGETS,ww):weights.append(dict(rep=rep,fold=fi,target=t,**dict(zip(IDS,w))))
        print(phase,rep,fi,flush=True)
    d=pd.DataFrame(rows);d.to_csv(SAVE/f'{phase}_oof.csv.gz',index=False);pd.DataFrame(weights).to_csv(SAVE/f'{phase}_weights.csv',index=False)
    out=[]
    for (r,t,m),g in d.groupby(['rep','target','model']):
        assert len(g)==g.beer.nunique()==250
        out.append(dict(rep=r,target=t,model=m,r2=r2_score(g.truth,g.pred),mae=mean_absolute_error(g.truth,g.pred),rmse=mean_squared_error(g.truth,g.pred)**.5,rho=spearmanr(g.truth,g.pred).statistic))
    pd.DataFrame(out).to_csv(SAVE/f'{phase}_metrics.csv',index=False)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('phase',choices=['dev','formal']);main(ap.parse_args().phase)
