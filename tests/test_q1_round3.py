import unittest
import numpy as np
from q1.round3_cv import Transform,kernel_bank,raw,ROOT,fold
from q1.round3_trees import predict,additional_targets
from q1.round3_calibration import quantile
class Q1Isolation(unittest.TestCase):
    def test_per_query_and_fit_only_eps(self):
        x,_,c=raw();t=Transform().fit(x[:80],c)
        a=x[80:84].copy();ref=t.apply(a);a[1:]=np.nan
        for x1,x2 in zip(ref,t.apply(a)):np.testing.assert_allclose(x1[0],x2[0])
        for j,e in t.eps.items():
            p=x[:80,j];p=p[p>0];self.assertEqual(e,p.min()/2 if len(p) else 1.e-6)
    def test_heldout_sensory_and_aux_labels_do_not_change_predictions(self):
        x,y,c=raw();labels=additional_targets();t=np.arange(85);v=np.arange(85,90)
        p,_=fold(x,y,c,t,v,0);a=predict(x,y,labels,c,t,v,p,2027)
        yy=y.copy();ll=labels.copy();yy[v]+=99.;ll[v]-=700
        pp,_=fold(x,yy,c,t,v,0);b=predict(x,yy,ll,c,t,v,pp,2027)
        for k in p:np.testing.assert_array_equal(p[k],pp[k])
        for k in a:np.testing.assert_array_equal(a[k],b[k])
    def test_finite_sample_quantile(self):
        self.assertEqual(quantile(np.arange(70)[:,None]).item(),63)
        with self.assertRaises(ValueError):quantile(np.arange(4)[:,None])
    def test_forum_floor_is_not_numeric_zero(self):
        _,y,_=raw();v=y[:,7];self.assertEqual((v==v.min()).sum(),230);self.assertNotEqual(v.min(),0.)
