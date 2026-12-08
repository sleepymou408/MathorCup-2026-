import unittest
from unittest.mock import patch
import numpy as np
from q2.round3_heads import ChemistryKernel, FINE
from q2.copula_imputer import NonparanormalCopulaImputer
from q2.r3_honest import policy_split,HonestCalibration
from q2.q1_recipe_cross_check import guard_profiles
from q2.eval_instrument_block_missing import BASIC
from q2.panel import PANEL44
from q2.r3_cache import capture
from shared.contract_config import DEFECT_5_SENSORY,SENS_50
from shared.data_loader import compute_fold_spearman_matrix
class Round3Boundaries(unittest.TestCase):
    def test_disjoint_ids_in_every_view(self):
        y=np.array([0]*155+[1]*45);a,b=policy_split(len(y),y,121)
        self.assertEqual((len(a),len(b)),(120,80));self.assertFalse(set(a)&set(b))
        for _ in [0,.3,.5,.7,'basic']:self.assertEqual(set(a)|set(b),set(range(len(y))))
    def test_auxiliary_constant_ties_empty_column_and_all_missing(self):
        rng=np.random.default_rng(4)
        cols=sorted(set(PANEL44)|set(BASIC)|{'unmeasured'})
        x=rng.normal(size=(35,len(cols)));x[:,0]=0;x[:,-1]=np.nan
        y=rng.normal(size=(35,50));fine=np.array(FINE*2)[:35]
        obj=ChemistryKernel().fit(x,y,fine,cols)
        a=x[:2].copy();a[0]=np.nan
        a[1,[c not in BASIC for c in cols]]=np.nan
        p=obj.predict(a)
        for k in p:
            self.assertTrue(np.isfinite(p[k]).all())
            np.testing.assert_allclose(obj.predict(a[::-1])[k],p[k][::-1])
        np.testing.assert_allclose(p['style'].sum(1),1)
        self.assertTrue(np.all((p['risk']>0)&(p['risk']<1)))
    def test_shrinkage_tuning_graph_excludes_validation(self):
        rng=np.random.default_rng(17);x=rng.normal(size=(68,13));seed=112
        ids=np.random.default_rng(seed).permutation(len(x));v=ids[len(x)//2:]
        seen=[]
        from q2.copula_imputer import spearman_to_gaussian_corr as converter
        def save(r):seen.append(r.copy());return converter(r)
        for a in (x,x.copy()):
            if seen:a[v]=rng.normal(size=a[v].shape)*30
            m=NonparanormalCopulaImputer(compute_fold_spearman_matrix(a),{},recompute_r_in_tune=True,random_state=seed)
            m.spectral=True
            with patch('q2.copula_imputer.spearman_to_gaussian_corr',side_effect=save):m.fit(a)
        np.testing.assert_array_equal(seen[1],seen[3]);self.assertGreater(np.max(abs(seen[0]-seen[2])),.01)
        np.testing.assert_allclose(np.diag(m.Sigma_),1);self.assertGreater(np.linalg.eigvalsh(m.Sigma_).min(),0.)
    def test_dev_cannot_capture_confirmation(self):
        with self.assertRaises(ValueError):capture(5,None)
    def test_scale_guards_for_wide_and_long_inputs(self):
        cols=['ethanol..v.v.','DMS','X2.3.butanedione','X4VG','X.E..2.nonenal','acetaldehyde']
        ref=np.array([[1.,2.,3.,4.,5.,6.]]*2)
        guard_profiles(ref,cols)
        for j in range(6):
            x=ref.copy();x[1,j]+=.001
            with self.assertRaises(ValueError):guard_profiles(x,cols)
        with self.assertRaises(ValueError):guard_profiles(np.column_stack([ref,[0.,1.]]),cols+['H2S'])
        x=ref.copy();x[0,2]=np.nan
        with self.assertRaises(ValueError):guard_profiles(x,cols)
    def test_proper_base_does_not_see_calibration_labels_or_graph(self):
        rng=np.random.default_rng(111)
        n=200;cols=['c'+str(k) for k in range(10)];x=rng.normal(size=(n,len(cols)));y=rng.normal(size=(n,50));fine=np.resize(FINE,n)
        j=[SENS_50.index(c) for c in DEFECT_5_SENSORY];truth=(y[:,j]>1).any(1)
        t,c=policy_split(n,truth,299);yp=y.copy();xp=x.copy()
        # Preserve the class-conditional sampling stratum while perturbing every calibration beer.
        yp[c,0]+=100;xp[c]+=100
        calls=[]
        class Stop(Exception):pass
        def capture_fit(a,b,*args):calls.append((a.copy(),b.copy()));raise Stop
        with patch('q2.r3_honest.make_bundle',side_effect=capture_fit):
            for xx,yy in ((x,y),(xp,yp)):
                with self.assertRaises(Stop):HonestCalibration().fit(xx,yy,fine,cols,299)
        for i in range(2):np.testing.assert_array_equal(calls[0][i],calls[1][i])
        np.testing.assert_array_equal(calls[0][0],x[t])
