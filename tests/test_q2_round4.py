import unittest
import numpy as np
from q2.r4_cal import CrossSets,GuardedMondrian,order_stat,rankscores,operational
from q2.r4_caldata import partitions
from q2.r4_heads import TaskKernel,change,FINE,DI
from q2.r4_conditional import Conditional
class Round4Boundaries(unittest.TestCase):
 def test_crossfit_unit_is_beer_including_loo(self):
    for n in [200,249]:
        f=partitions(n,41);o=np.concatenate([v for t,v in f])
        np.testing.assert_array_equal(np.sort(o),np.arange(n))
        for t,v in f:self.assertFalse(set(t)&set(v));self.assertEqual(len(set(t)|set(v)),n)
 def test_finite_sample_order_sign_and_dependence(self):
    a=np.arange(200.)[:,None,None]
    self.assertEqual(order_stat(a,True).item(),180.);self.assertEqual(order_stat(a,False).item(),19.)
 def test_raps_label_permutation_and_nonempty(self):
    a=np.array([[.69,.24,.07],[.10,.32,.58]]);j=[2,0,1];np.testing.assert_allclose(rankscores(a,0)[:,j],rankscores(a[:,j],0))
 def test_green_veto_never_creates_new_green(self):
    p=np.linspace(.01,.99,100);y=(np.arange(100)%3==0).astype(int);bh={r:dict(p_oof=p,y_true=y) for r in [0.,.3,.5,.7]}
    old=GuardedMondrian().fit(bh);new=GuardedMondrian({'0.0':.08}).fit(bh)
    for r in bh:
        a,b=[m.predict_triage(p,r)['triage']=='GREEN' for m in (old,new)]
        self.assertFalse(np.any(b&~a));self.assertTrue(np.array_equal(a,b) if r else new.quantiles_[r][1]>=old.quantiles_[r][1])
 def test_missing_marker_falls_back_and_excess_not_clipped(self):
    rng=np.random.default_rng(71);cols=['DMS','X2.3.butanedione','X4VG','X.E..2.nonenal','GFS','bitterness','glycerol','color.EBC.']
    x=rng.uniform(.1,1,(38,len(cols)));y=rng.normal(size=(38,50));f=np.array([FINE[i%3] for i in range(38)])
    model=TaskKernel().fit(x,y,f,cols);xq=x[:2].copy();xq[0,:4]=np.nan;xq[1,2]=4.
    a=model.predict(xq);self.assertFalse(a['observed'][0].any());self.assertGreater(model.marker_features(xq,2)[1,2],model.marker_features(x,2)[:,2].max())
    base=({'p_fine':np.full((2,22),1/22),'y_sens':y[:2]},np.array([.2,.3]),np.full(2,.2),np.full((2,5),.07))
    z,rr,_,p=change(base,a,[0,0,0,0,0,.22]);self.assertEqual(rr[0],.2);np.testing.assert_array_equal(p[0],base[3][0])
 def test_all_missing_conditional_returns_finite_priors(self):
    rng=np.random.default_rng(5);x=rng.normal(size=(32,8));y=rng.normal(size=(32,50));f=np.array([FINE[i%2] for i in range(32)])
    c=Conditional().fit(x,y,f,['GFS']+['m'+str(i) for i in range(7)]);a=c.predict(np.full((1,8),np.nan))
    self.assertAlmostEqual(a['style'].sum(),1.);self.assertTrue(np.isfinite(a['risk']).all());np.testing.assert_allclose(a['sens'][0],y.mean(0))
 def test_calibrated_bounds_include_reported_point(self):
    rng=np.random.default_rng(6);raw=[];lab=[];ev=[]
    for j in range(5):
        n=10;y=rng.normal(size=(n,50));p=np.full((n,22),1/22);ctr=np.zeros_like(y)
        v=dict(ctr=ctr,sc=np.ones_like(y),sj=np.ones((n,40)),style=p,risk=np.linspace(.1,.8,n))
        raw.append({r:v for r in [0.,.3,.5,.7,'basic']});lab.append((y,np.arange(n),np.arange(n)%2));ev.append(v)
    cfg=dict(marginal=1.,joint=1.,hybrid=0.,guard=0.);h=CrossSets().setup(raw,lab,cfg);pt=np.ones((10,50))*9
    it,ap,*_=h.from_views(ev,0.,{'y_sens':pt});self.assertTrue((it['upper']>=pt).all() and (it['lower']<=pt).all());self.assertTrue(min(ap['set_sizes'])>=1)
if __name__=='__main__':unittest.main()
