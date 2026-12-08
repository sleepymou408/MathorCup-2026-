"""Fold-local task kernels and directly observed, untruncated defect-marker terms."""
import numpy as np
from scipy.linalg import eigh,solve
from scipy.special import ndtri,softmax,expit,logit
from sklearn.linear_model import Ridge,LogisticRegression
from shared.contract_config import LOG10_37,IDENTITY_33
from q2.round3_heads import FINE,DI,BASIC
from q2.panel import PANEL44

def gram(a,b,weights):
    w=weights/weights.sum();g=(a*w)@b.T
    d=np.maximum((a*a@w)[:,None]+(b*b@w)[None,:]-2*g,0.)
    return .53*g+.34*np.exp(-.7*d)+.13*np.exp(-2*d)
class TaskKernel:
    def fit(self,x,y,fine,columns):
        self.cols=list(columns);self.basic=np.isin(columns,BASIC)
        self.knots=[np.sort(a[np.isfinite(a)]) for a in x.T]
        self.q=np.nan_to_num(self.ranks(x))
        # Low-rank plus diagonal covariance, with a positive residual variance floor.
        cov=np.cov(self.q,rowvar=False);val,vec=eigh(cov); k=min(18,len(x)//7)
        noise=max(.12,float(np.median(val[-min(len(x),len(val)):-k])))
        self.L=vec[:,-k:]*np.sqrt(np.maximum(val[-k:]-noise,0)*.94)
        self.diag=np.maximum(.23,np.diag(cov)-(self.L**2).sum(1))
        fi=np.array([FINE.index(s) for s in fine]);cl=np.eye(len(FINE))[fi]
        faults=y[:,DI];ys=np.c_[faults,faults.max(1)]
        flags=(ys>1).astype(float);soft=expit((ys-1)/.35);soft+=flags.mean(0)-soft.mean(0)
        self.pi=np.maximum(.001,cl.mean(0));self.mods=[]
        panel=np.isin(columns,PANEL44);basic=self.basic
        for target,reg in [(y,.53),(cl,.49),(.45*flags+.55*soft,1.8)]:
            mu=target.mean(0);q=self.q
            cor=(q-q.mean(0)).T@(target-mu)/np.maximum(1e-9,len(q)*q.std(0)[:,None]*target.std(0))
            w=.014+np.mean(np.minimum(abs(cor),.75)**2,axis=1)
            ws=[w, .035+panel.astype(float),.008+basic.astype(float)]
            bank=[]
            for ww in ws:
                h=gram(q,q,ww);bank.append(solve(h+reg*np.eye(len(q)),target-mu,assume_a='pos'))
            self.mods.append((mu,ws,bank))
        self.mi=[columns.index(k) for k in ['DMS','X2.3.butanedione','X4VG','X.E..2.nonenal']]
        self.flags=flags.mean(0);self.fmu=ys.mean(0)
        self.floor=[];self.models=[]
        for j,ix in enumerate(self.mi):
            col=self.cols[ix]; v=x[:,ix].copy();finite=np.isfinite(v)
            eps=max(1e-8,.5*np.min(v[finite&(v>0)])) if col in IDENTITY_33 and np.any(finite&(v>0)) else 1e-8
            if col in IDENTITY_33:v=np.log10(np.maximum(0,v)+eps)
            med=float(np.nanmedian(v));q70,q90=np.nanquantile(v,[.70,.90]);sd=max(.075,float(np.nanstd(v)))
            self.floor.append((eps,med,q70,q90,sd))
            a=self.marker_features(x,j);pos=ys[:,j]>1
            lr=LogisticRegression(C=.45,max_iter=400).fit(a[finite],pos[finite]) if np.unique(pos[finite]).size==2 else None
            rr=Ridge(alpha=12).fit(a[finite],ys[finite,j]);self.models.append((lr,rr))
        return self
    def marker_features(self,x,j):
        idx=self.mi[j];u=x[:,idx].copy();eps,mu,q70,q90,sd=self.floor[j]
        if self.cols[idx] in IDENTITY_33:u=np.log10(np.maximum(0,u)+eps)
        u=np.where(np.isfinite(u),u,mu)
        return np.column_stack(((u-mu)/sd,np.maximum(0.,u-q70)/sd,np.maximum(0.,u-q90)/sd))
    def ranks(self,x):
        v=np.full_like(x,np.nan)
        for j,a in enumerate(self.knots):
            ok=np.isfinite(x[:,j]);u=x[ok,j]
            v[ok,j]=ndtri((1+np.searchsorted(a,u,'left')+np.searchsorted(a,u,'right'))/(2*len(a)+2))
        return v
    def predict(self,x):
        q=self.ranks(x);only=~np.isfinite(x[:,~self.basic]).any(1)
        for i,row in enumerate(q):
            s=np.isfinite(row);m=~s
            if m.any():
                a=self.L[s];w=a.T/self.diag[s]
                q[i,m]=self.L[m]@solve(np.eye(a.shape[1])+w@a,w@row[s],assume_a='pos')
        outs=[]
        for m,(mu,ws,bank) in enumerate(self.mods):
            z=[mu+gram(q,self.q,w)@b for w,b in zip(ws,bank)]
            p=.48*z[0]+.34*z[1]+.18*z[2]
            p[only]=.12*z[0][only]+.10*z[1][only]+.78*z[2][only]
            outs.append(p)
        sens,c,risk=outs
        direct=np.zeros((len(x),4));amp=np.zeros_like(direct)
        observed=np.isfinite(x[:,self.mi])
        for j,(lr,rr) in enumerate(self.models):
            a=self.marker_features(x,j);direct[:,j]=lr.predict_proba(a)[:,1] if lr is not None else self.flags[j];amp[:,j]=rr.predict(a)
        return dict(sens=sens,style=softmax(6.8*c/np.maximum(.49,self.pi**.25)+.30*np.log(self.pi),axis=1),
            risk=np.clip(risk,.002,.998),direct=direct,amp=amp,observed=observed,only=only)
def change(point,a,weights):
    z,r,c,p5=point;z=dict(z);only=a['only'];ws,wb,wc,wcb,wr,tail=weights
    s=np.where(only,wb,ws)[:,None];t=np.where(only,wcb,wc)[:,None]
    z['y_sens']=(1-s)*z['y_sens']+s*a['sens'];z['p_fine']=(1-t)*z['p_fine']+t*a['style']
    zm=z['y_sens'].copy();mix=tail*a['observed']
    zm[:,DI[:4]]=(1-mix)*zm[:,DI[:4]]+mix*a['amp'];z['y_sens']=zm
    pp=(1-wr)*p5+wr*a['risk'][:,:5]
    old=pp.copy();pp[:,:4]=(1-mix)*pp[:,:4]+mix*a['direct']
    # Adjust the union on the same original probability scale; don't count marker availability as a positive.
    rr=np.clip((1-wr)*r+wr*a['risk'][:,5]+.62*np.sum(pp-old,axis=1),.001,.999)
    return z,rr,c,pp
