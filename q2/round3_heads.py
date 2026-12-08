"""Small fold-local chemistry models and a disjoint-ID risk triage.
Only raw chemistry and outcomes from the supplied training beers enter fit().
"""
import numpy as np
from scipy.linalg import solve
from scipy.special import ndtri,expit,softmax
from sklearn.model_selection import StratifiedKFold, train_test_split
from shared.contract_config import COARSE_MAP_Q2_22,DEFECT_5_SENSORY,SENS_50,MISSING_RATES
from shared.data_loader import generate_mcar_mask,apply_mask
from q2.panel import PANEL44
from q2.conformal_engine import MondrianRiskTriage
BASIC="pH ethanol..v.v. bitterness color.EBC. CO2.PSI. glycerol GFS unfermentables kcalperc protein.g.L. betaglucan.mg.L. iron SO2.mg.L. lactic_acid.mg.L. acetic_acid.g.L.".split()
DI=[SENS_50.index(n) for n in DEFECT_5_SENSORY]
FINE=sorted(COARSE_MAP_Q2_22)
def kernel(a,b):
    g=a@b.T/a.shape[1]
    d=np.maximum((a*a).mean(1)[:,None]+(b*b).mean(1)[None,:]-2*g,0)
    return .48*g+.36*np.exp(-.5*d)+.16*np.exp(-2*d)

class ChemistryKernel:
    def fit(self,x,y,fine,cols):
        self.basic=np.array([c in BASIC for c in cols]);self.panel=np.array([c in PANEL44 for c in cols])
        self.knots=[np.sort(v[np.isfinite(v)]) for v in x.T]
        q=self.ranks(x);q=np.nan_to_num(q)
        self.cov=.87*np.cov(q,rowvar=False)+.13*np.eye(q.shape[1])
        self.q=q
        df=y[:,DI];flags=df>1
        # A smoothed threshold supplies more information about near misses; preserve
        # the training prevalence of each binary endpoint before fitting.
        true=np.column_stack((flags,flags.any(1))).astype(float)
        soft=expit((np.column_stack((df,df.max(1)))-1)/.33)
        soft+=true.mean(0)-soft.mean(0)
        self.nclass=len(FINE)
        cls=np.equal(np.array(fine)[:,None],np.array(FINE)[None,:]).astype(float)
        labels=np.column_stack([y,.5*true+.5*soft,cls])
        self.mean=labels.mean(0)
        self.coefs=[]
        for k in self.kernels(q):
            self.coefs.append(solve(k+.95*np.eye(len(q)),labels-self.mean,assume_a='pos'))
        return self
    def ranks(self,x):
        out=np.full_like(x,np.nan)
        for j,a in enumerate(self.knots):
            ok=np.isfinite(x[:,j]);v=x[ok,j]
            out[ok,j]=ndtri((np.searchsorted(a,v,'left')+np.searchsorted(a,v,'right')+1)/(2*len(a)+2))
        return out
    def kernels(self,v):
        return [kernel(v,self.q),kernel(v[:,self.panel],self.q[:,self.panel]),kernel(v[:,self.basic],self.q[:,self.basic])]
    def predict(self,x):
        q=self.ranks(x);only=~np.isfinite(x[:,~self.basic]).any(1)
        for i,row in enumerate(q):
            seen=np.isfinite(row);m=~seen
            if not seen.any():q[i]=0.;continue
            if m.any():
                q[i,m]=self.cov[np.ix_(m,seen)]@solve(self.cov[np.ix_(seen,seen)],row[seen],assume_a='pos')
        out=[self.mean+k@a for k,a in zip(self.kernels(q),self.coefs)]
        z=.37*out[0]+.44*out[1]+.19*out[2]
        z[only]=.25*z[only]+.75*out[2][only]
        pi=np.maximum(1e-4,self.mean[-self.nclass:])
        return dict(sens=z[:,:50],risk=np.clip(z[:,50:56],.002,.998),style=softmax(6*z[:,56:]/np.maximum(.48,pi**.25)+.35*np.log(pi),axis=1))
def risk_blend(model,bucket,aux,weight):
    risk,component,p5=model.predict(bucket)
    mixed=(1-weight)*p5+weight*aux['risk'][:,:5]
    comp=model.models_[0].predict_proba(mixed)
    return (1-weight)*comp+weight*aux['risk'][:,5],comp,mixed

class SplitTriage:
    """One fit split for the entire chemistry scorer, another for all Mondrian ranks."""
    def fit(self,x,y,fine,cols,seed):
        binary=(y[:,DI]>1).any(1)
        t,c=train_test_split(np.arange(len(y)),test_size=.48,random_state=seed,stratify=binary)
        self.fit_ids_,self.cal_ids_=t,c
        self.scorer=ChemistryKernel().fit(x[t],y[t],fine[t],cols)
        oof={}
        for r in MISSING_RATES:
            mask=generate_mcar_mask(~np.isfinite(x[c]),r,0,extra_seed_offset=seed+79)
            oof[r]=dict(y_true=binary[c].astype(int),p_oof=self.score(apply_mask(x[c],mask)))
        self.buckets=oof;self.mondrian=MondrianRiskTriage().fit(oof)
        return self
    def score(self,x):return self.scorer.predict(x)['risk'][:,-1]

def aux_oof(x,y,fine,cols,seed,bs):
    pred={r:{} for r in bs}
    coarse=[COARSE_MAP_Q2_22[s] for s in fine]
    for t,v in StratifiedKFold(5,shuffle=True,random_state=seed+77).split(x,coarse):
        kernel_=ChemistryKernel().fit(x[t],y[t],fine[t],cols)
        for r,b in bs.items():
            q=kernel_.predict(apply_mask(x[v],b['miss_mask'][v]))
            for key,val in q.items():
                if key not in pred[r]:pred[r][key]=np.empty((len(y),val.shape[1]))
                pred[r][key][v]=val
    return pred
