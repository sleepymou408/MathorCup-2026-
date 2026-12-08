"""Grouped CV+ endpoint construction and empirical cross-calibration for sets and triage."""
from types import SimpleNamespace
import numpy as np
from q2.r4_caldata import Member,masked,partitions,RATES,FINE,DI
from q2.r3_honest import HonestCalibration
from q2.conformal_engine import MondrianRiskTriage,_bucket,_q
from q2.metrics_utils import CORE_40_IDX
from q2.eval_instrument_block_missing import BASIC
from shared.contract_config import CONFORMAL_ALPHA
C=CORE_40_IDX
def operational(z,mix):
    from scipy.special import ndtr
    p=ndtr((z['ctr'][:,DI]-1)/np.maximum(.19,z['sc'][:,DI]));mech=1-np.prod(1-p,axis=1)
    return (1-mix)*z['risk']+mix*mech
def rankscores(p,hybrid):
    order=np.argsort(-p,axis=1,kind='stable');mass=np.take_along_axis(p,order,axis=1)
    rank=np.arange(p.shape[1])+1
    r=.5
    s=(1-hybrid)*(mass.cumsum(1)-r*mass)+hybrid*(1-mass)+.015*np.maximum(0,rank-3)
    return np.take_along_axis(s,np.argsort(order,axis=1),axis=1)
def order_stat(a,high):
    n=len(a);k=int(np.ceil((n+1)*(1-CONFORMAL_ALPHA))) if high else int(np.floor((n+1)*CONFORMAL_ALPHA))
    k=np.clip(k,1,n)-1
    return np.partition(a,k,axis=0)[k]
class GuardedMondrian(MondrianRiskTriage):
    def __init__(self,guard=0.):self.guard=guard
    def fit(self,buckets,alpha_safe=.10,alpha_defect=.10):
        super().fit(buckets,alpha_safe,alpha_defect)
        for key,b in buckets.items():
            p=b['p_oof']; iqr=np.ptp(np.quantile(p,[.25,.75]));a,v=self.quantiles_[key]
            self.quantiles_[key]=a,min(1.,v+(self.guard.get(str(key),0.) if isinstance(self.guard,dict) else self.guard)*iqr)
        return self
class CrossSets(HonestCalibration):
    def fit(self,x,y,fine,cols,seed,cfg):
        self.members=[];raw=[];label=[];self.fit_groups=[];self.cal_groups=[]
        binary=(y[:,DI]>1).any(1).astype(int);yi=np.array([FINE.index(a) for a in fine]);self.basic=np.array([a not in BASIC for a in cols])
        for k,(t,c) in enumerate(partitions(len(y),seed)):
            model=Member().fit(x[t],y[t],fine[t],cols,seed+733+29*k)
            raw.append({r:model.predict(masked(x[c],r,self.basic,seed)) for r in RATES});label.append((y[c],yi[c],binary[c]))
            self.members.append(model);self.fit_groups.append(t);self.cal_groups.append(c)
        self.fit_ids_=np.array([],dtype=int);self.cal_ids_=np.arange(len(y))
        self.cp=self.members[0].cp
        self.aps=SimpleNamespace(raps=True,tune_ids_=[],cal_ids_=self.cal_ids_,k_reg_=3,lambda_=.015,raps_temperature_=1.)
        return self.setup(raw,label,cfg)
    def setup(self,raw,label,cfg):
        self.cfg=cfg;self.pre={};self.tri_buckets={};self.plain={}
        for r in RATES:
            parts=[]
            for rec,(y,yi,bi) in zip(raw,label):
                z=rec[r];err=np.abs(y-z['ctr'])
                sc=z['sc'];sj=z['sj'];ss=rankscores(z['style'],cfg['hybrid'])
                parts.append(dict(e=err/np.maximum(1e-8,sc),j=(err[:,C]/np.maximum(1e-8,sj)).max(1),
                    style=ss[np.arange(len(yi)),yi],risk=operational(z,cfg.get('mix',0.)),flag=bi,raw=err))
            self.pre[r]=parts;self.plain[r]=_q(np.concatenate([p['raw'] for p in parts]),CONFORMAL_ALPHA)
            if r!='basic':self.tri_buckets[r]=dict(p_oof=np.concatenate([p['risk'] for p in parts]),y_true=np.concatenate([p['flag'] for p in parts]))
        self.tri=GuardedMondrian(cfg['guard']).fit(self.tri_buckets);return self
    def endpoints(self,views,key):
        parts=self.pre[key];low=[];up=[];jlo=[];jup=[];cnt=0;n=0
        for z,t in zip(views,parts):
            ctr=z['ctr'][None,:,:];h=t['e'][:,None,:]*z['sc'][None,:,:]*self.cfg['marginal']
            hj=t['j'][:,None,None]*z['sj'][None,:,:]*self.cfg['joint']
            low.append(ctr-h);up.append(ctr+h);jlo.append(ctr[:,:,C]-hj);jup.append(ctr[:,:,C]+hj)
            s=rankscores(z['style'],self.cfg['hybrid']);cnt=cnt+np.sum(t['style'][:,None,None]>=s[None,:,:],axis=0);n+=len(t['style'])
        lower,upper,jl,ju=[order_stat(np.concatenate(v),i%2==1) for i,v in enumerate((low,up,jlo,jup))]
        pval=(1+cnt)/(1+n);keep=pval>self.cfg.get('set_alpha',CONFORMAL_ALPHA)
        ps=np.mean([v['style'] for v in views],axis=0);order=np.argsort(-ps,axis=1);keep[np.arange(len(ps)),order[:,0]]=True
        return lower,upper,jl,ju,[o[k[o]] for o,k in zip(order,keep)]
    def from_views(self,views,key,m):
        a,b,c,d,sets=self.endpoints(views,key);y=m['y_sens']
        a=np.minimum(a,y);b=np.maximum(b,y);c=np.minimum(c,a[:,C]);d=np.maximum(d,b[:,C])
        itv=dict(lower=a,upper=b,joint_lower=c,joint_upper=d,width=b-a,joint_width=d-c,scale=np.mean([v['sc'] for v in views],axis=0))
        return itv,dict(sets=sets,set_sizes=np.array([len(v) for v in sets])),np.mean([operational(v,self.cfg.get('mix',0.)) for v in views],axis=0),np.mean([v['ctr'] for v in views],axis=0),key
    def predict(self,x,main,r):
        only=~np.isfinite(x[:,self.basic]).any(1);key='basic' if only.all() else _bucket(r)
        views=[m.predict(x) for m in self.members];out=self.from_views(views,key,main)
        if only.any() and not only.all():
            sub=[{k:p[only] for k,p in v.items()} for v in views];z=self.from_views(sub,'basic',{'y_sens':main['y_sens'][only]})
            for k in out[0]:out[0][k][only]=z[0][k]
            for i,j in enumerate(np.flatnonzero(only)):out[1]['sets'][j]=z[1]['sets'][i];out[1]['set_sizes'][j]=z[1]['set_sizes'][i]
        return out
