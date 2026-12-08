"""Multi-view training with each beer's total loss weight fixed at one."""
import numpy as np
from scipy.linalg import solve
from scipy.special import softmax
from sklearn.linear_model import Ridge,LogisticRegression
from sklearn.ensemble import ExtraTreesRegressor
from q2.r4_conditional import Conditional
from q2.r4_caldata import FINE,DI,BASIC
from shared.data_loader import generate_mcar_mask,apply_mask
class DropExpert:
    def features(self,x):
        c=self.c;z=c.rank(x)-c.mu;v=[]
        for row in z:
            s=np.isfinite(row);a=c.F[s];wa=a.T/c.d[s]
            fac=solve(np.eye(a.shape[1])+wa@a,wa@row[s],assume_a='pos')
            filled=c.F@fac;filled[s]=row[s];v.append(np.r_[filled*(.55+.40*c.panel+.40*c.b),fac, s[c.b].mean(),s[c.panel].mean(),s.mean()])
        return np.array(v)
    def fit(self,x,y,fi,cols,seed):
        self.c=Conditional().fit(x,y,fi,cols);parts=[]
        for r,m in [(0.,0),(.3,0),(.5,0),(.7,0),(.7,1),(.5,1),('basic',0)]:
            mask=(~np.isfinite(x)|~self.c.b if r=='basic' else generate_mcar_mask(~np.isfinite(x),r,m,extra_seed_offset=seed+411))
            parts.append(self.features(apply_mask(x,mask)))
        z=np.vstack(parts);w=np.full(len(z),1/len(parts));yi=np.array([FINE.index(f) for f in fi]);cl=np.eye(len(FINE))[yi];b=y[:,DI]>1.
        target=np.c_[y,b,b.any(1),cl];tt=np.tile(target,(len(parts),1));self.mu=target.mean(0)
        rng=np.random.default_rng(seed+193);self.O=rng.normal(size=(z.shape[1],256))/np.sqrt(z.shape[1]);self.b=rng.uniform(0,2*np.pi,256)
        a=self.basis(z);self.rr=Ridge(alpha=15.).fit(a,tt,sample_weight=w)
        self.et=ExtraTreesRegressor(n_estimators=90,min_samples_leaf=4,max_leaf_nodes=60,max_features=.55,n_jobs=1,random_state=seed).fit(z,tt,sample_weight=w)
        self.lr=LogisticRegression(C=.34,max_iter=400).fit(z,np.tile(yi,len(parts)),sample_weight=w)
        return self
    def basis(self,z):return np.c_[z,np.cos(2*z@self.O+self.b)]
    def predict(self,x):
        z=self.features(x);r=self.rr.predict(self.basis(z));t=self.et.predict(z);y=.62*r+.38*t
        p=np.zeros((len(x),len(FINE)));p[:,self.lr.classes_]=self.lr.predict_proba(z)
        st=.80*p+.20*t[:,56:]
        return dict(sens=y[:,:50],risk=np.clip(y[:,50:56],.002,.998),style=st)
