"""Predict directly from the observed subvector under train-only class means and shrunk covariance."""
import numpy as np
from scipy.linalg import eigh,solve
from scipy.special import softmax,ndtri
from q2.round3_heads import FINE,DI,BASIC
from q2.panel import PANEL44
class Conditional:
    def fit(self,x,y,fine,cols):
        self.k=[np.sort(a[np.isfinite(a)]) for a in x.T];self.b=np.isin(cols,BASIC);self.panel=np.isin(cols,PANEL44)
        u=np.nan_to_num(self.rank(x));self.mu=u.mean(0);u-=self.mu
        cov=np.cov(u,rowvar=False);l,v=eigh(cov);self.F=v[:,-22:]*np.sqrt(np.maximum(l[-22:]-.35,0)*.91)
        self.d=np.maximum(.31,np.diag(cov)-(self.F**2).sum(1))+.22;self.u=u
        yi=np.array([FINE.index(c) for c in fine]);cl=np.eye(len(FINE))[yi]
        b=y[:,DI]>1;self.labels=np.column_stack([y,b,b.any(1),cl]);self.mean=self.labels.mean(0)
        self.xy=u.T@(self.labels-self.mean)/len(u)
        count=cl.sum(0);self.pi=(count+.5)/(len(yi)+.5*len(FINE))
        self.cent=(cl.T@u)/(count[:,None]+3.)
        self.w=.18+.75*self.panel+1.15*self.b
        return self
    def rank(self,x):
        z=np.full_like(x,np.nan)
        for j,a in enumerate(self.k):
            ok=np.isfinite(x[:,j]);v=x[ok,j]
            z[ok,j]=ndtri((1+np.searchsorted(a,v,'left')+np.searchsorted(a,v,'right'))/(2*len(a)+2))
        return z
    def predict(self,x):
        z=self.rank(x)-self.mu;pred=[];pp=[];nb=[]
        for row in z:
            s=np.isfinite(row);a=self.F[s];iv=1/self.d[s]
            if not s.any():pred.append(self.mean);pp.append(self.pi);nb.append(self.mean);continue
            tmp=a.T*iv
            W=np.column_stack([row[s],self.cent[:,s].T])
            inv=iv[:,None]*(W-a@solve(np.eye(a.shape[1])+tmp@a,tmp@W,assume_a='pos'))
            p=self.mean+inv[:,0]@self.xy[s]
            score=(self.cent[:,s]@inv[:,0]-.5*(self.cent[:,s].T*inv[:,1:]).sum(0))
            prob=softmax(.70*score+np.log(self.pi))
            dist=((self.u[:,s]-row[s])**2)@(self.w[s]/self.w[s].sum())
            temp=max(.12,float(np.quantile(dist,.16)-dist.min())/2.0)
            weights=softmax(-dist/temp);nei=weights@self.labels
            pred.append(.76*p+.24*nei);pp.append(.80*prob+.20*nei[56:]);nb.append(nei)
        pred=np.array(pred);return dict(sens=pred[:,:50],risk=np.clip(pred[:,50:56],.002,.998),style=np.array(pp))
def apply_cond(o,c,w):
    z,r,component,p5=o;z=dict(z);s,t,d=w
    z['y_sens']=(1-s)*z['y_sens']+s*c['sens'];z['p_fine']=(1-t)*z['p_fine']+t*c['style']
    return z,(1-d)*r+d*c['risk'][:,5],component,(1-d)*p5+d*c['risk'][:,:5]
