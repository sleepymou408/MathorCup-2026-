"""Fold-local chemical kernels and smoothed floor targets. All inputs use the official stored units."""
import numpy as np
from scipy.linalg import eigh
from sklearn.model_selection import KFold
from q1.round3_cv import Transform,sim,TARGETS,BASIC,EST,HOPS,FAULT,LOG10_37,IDENTITY_33
REG=np.array([.12,.4,1.1,3.,9.])
FAMILIES=('dual','masking','weighted','smooth')
class Features:
    def fit(self,x,cols):
        self.tf=Transform().fit(x,cols);self.cols=cols
        u=self.tf.apply(x)[0]
        def ratio(a):
            ids={k:cols.index(k) for k in BASIC}
            # Basic columns in the locked log group already represent log10 concentration.
            def lg(c):
                v=a[:,ids[c]]
                return v if c in LOG10_37 else np.log10(np.maximum(0.,v)+.01)
            return np.column_stack([lg(l)-lg(r) for l,r in [('GFS','bitterness'),('unfermentables','bitterness'),('GFS','ethanol..v.v.'),('unfermentables','ethanol..v.v.'),('glycerol','ethanol..v.v.'),('lactic_acid.mg.L.','GFS'),('acetic_acid.g.L.','unfermentables')]])
        self.ratios=ratio
        a=np.column_stack([u,ratio(u)])
        self.lo,self.hi=np.quantile(a,[.025,.975],axis=0);a=np.clip(a,self.lo,self.hi);self.mu=a.mean(0);self.sd=np.maximum(a.std(0),1e-6)
        return self
    def apply(self,x):
        u,_,q=self.tf.apply(x);z=(np.clip(np.column_stack([u,self.ratios(u)]),self.lo,self.hi)-self.mu)/self.sd
        return q,z
def paths(x,y,v,cols):
    ft=Features().fit(x,cols);a,z=ft.apply(x);b,h=ft.apply(v);n,p=a.shape
    def pair(u,w,wt=None):
        wt=np.ones(u.shape[1]) if wt is None else wt
        return sim(np.vstack([u,w]),u,wt)
    groups=[BASIC,EST,HOPS,FAULT,LOG10_37+IDENTITY_33]
    ranks=pair(a,b); linear=np.vstack([z[:,:p],h[:,:p]])@z[:,:p].T/p
    gs=[pair(a[:,ix],b[:,ix]) for ix in [np.isin(cols,g) for g in groups]]
    taste=pair(z[:,p:],h[:,p:])
    dual=.30*ranks+.22*linear+.30*gs[-1]+.18*gs[0]
    centered=a-a.mean(0)
    corr=np.abs(centered.T@(y-y.mean(0)))/(n*np.maximum(a.std(0)[:,None]*y.std(0),1e-9))
    pred=np.empty((len(v),len(TARGETS),4,len(REG)))
    for j in range(y.shape[1]):
        focus=gs[[0,0,0,1,2,0,3,3,3][j]]
        mask=.38*dual+.26*focus+.16*gs[0]+.20*taste
        wc=.015+np.minimum(corr[:,j],.8)**2
        weight=.45*dual+.40*pair(a,b,wc)+.15*focus
        floor=y[:,j].min();s=max(.12,np.median((y[:,j]-floor)[y[:,j]>floor+1e-8]) if np.any(y[:,j]>floor+1e-8) else 1.)
        for bi,k in enumerate((dual,mask,weight,weight)):
            target=np.log1p((y[:,j]-floor)/s) if bi==3 else y[:,j]
            vals,vec=eigh((k[:n]+k[:n].T)/2,check_finite=False)
            coef=(vec.T@(target-target.mean()))[:,None]/(np.maximum(0,vals)[:,None]+REG)
            pp=target.mean()+(k[n:]@vec)@coef
            if bi==3:pp=floor+s*np.maximum(0,np.expm1(np.minimum(pp,8.)))
            pred[:,j,bi,:]=pp
    return pred
def predict(x,y,v,cols):
    err=np.zeros((len(TARGETS),4,len(REG)))
    for t,c in KFold(3,shuffle=True,random_state=42026).split(x):
        z=paths(x[t],y[t],x[c],cols);diff=z-y[c,:,None,None]
        err+=np.sum(diff**2,axis=0)
    # Slight shrinkage towards the middle regularizer if differences are tiny.
    err+=.002*np.var(y,axis=0)[:,None,None]*len(y)*np.abs(np.log(REG/1.1))[None,None,:]
    ix=err.argmin(-1); p=paths(x,y,v,cols)
    return np.take_along_axis(p,ix[None,:,:,None],axis=-1)[...,0],REG[ix]
