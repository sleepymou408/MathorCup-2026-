import unittest
import numpy as np
from q1.round4_model import Features,paths,predict
from q1.round3_cv import raw
class Round4Q1Tests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):cls.x,cls.y,cls.cols=raw()
 def test_query_extremes_do_not_modify_fit_winsorization(self):
    f=Features().fit(self.x[:80],self.cols);q=f.apply(self.x[81:82]);v=self.x[82:83].copy();v[:]=800
    q2=f.apply(np.vstack([self.x[81:82],v]));np.testing.assert_array_equal(q[0],q2[0][:1]);np.testing.assert_array_equal(q[1],q2[1][:1])
 def test_logged_ratio_uses_original_storage_units(self):
    f=Features().fit(self.x[:75],self.cols);u=f.tf.apply(self.x[:3])[0];np.testing.assert_allclose(f.ratios(u)[:,0],u[:,self.cols.index('GFS')]-u[:,self.cols.index('bitterness')])
 def test_smooth_targets_respect_training_floor(self):
    z=paths(self.x[:65],self.y[:65],self.x[80:83],self.cols)
    self.assertTrue(np.isfinite(z).all());self.assertTrue((z[:,:,3,:]>=self.y[:65].min(0)[None,:,None]-1e-12).all())
 def test_fitted_regularizers_do_not_depend_on_query_rows(self):
    a,w=predict(self.x[:75],self.y[:75],self.x[85:87],self.cols);b,v=predict(self.x[:75],self.y[:75],self.x[86:87],self.cols)
    np.testing.assert_array_equal(w,v);np.testing.assert_allclose(a[1],b[0],atol=1e-13)
if __name__=='__main__':unittest.main()
