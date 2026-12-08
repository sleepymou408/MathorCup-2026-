"""Regression checks for the Round 2 fold, calibration and intervention boundaries."""
import json
import unittest
from unittest.mock import patch

import numpy as np
from scipy.special import softmax

from q2.conformal_engine import APSStyleConformal, MaskConditionalConformalRegressor, MondrianRiskTriage
from q2.eval_instrument_block_missing import BASIC, instrument_masks
from q2.multitask_models import _fit_sensory_weights
from q2.round2_settings import style_calibrator, untempered_style_probs
from q2.union_risk import MARKERS, UnionRiskFusion, subs
from shared.contract_config import IDENTITY_33, SHARED_DIR


class Round2IsolationTests(unittest.TestCase):
    def test_raps_tuning_uses_disjoint_beers_for_all_rates(self):
        rng=np.random.default_rng(43)
        ids=np.arange(200)+511
        y=rng.integers(0,8,len(ids))
        b={}
        for r in (0.,.3,.5,.7):
            i=rng.permutation(len(ids));logits=rng.normal(size=(len(ids),8))
            logits[np.arange(len(i)),y[i]]+=.8
            b[r]=dict(probs=softmax(logits,axis=1),y_true_idx=y[i].copy(),sample_id=ids[i])
        old=style_calibrator(121).fit(b)
        self.assertFalse(set(old.tune_ids_)&set(old.cal_ids_))
        self.assertEqual(set(ids),set(old.tune_ids_)|set(old.cal_ids_))
        for vals in b.values():
            cal=np.isin(vals["sample_id"],old.cal_ids_)
            vals["y_true_idx"][cal]=(vals["y_true_idx"][cal]+3)%8
        changed=style_calibrator(121).fit(b)
        self.assertEqual((old.k_reg_,old.lambda_,old.raps_temperature_),
                         (changed.k_reg_,changed.lambda_,changed.raps_temperature_))
        b[0.]["sample_id"][1]=b[0.]["sample_id"][0]
        with self.assertRaises(ValueError):style_calibrator(121).fit(b)

    def test_raps_can_have_quantiles_above_one_and_aps_stays_compatible(self):
        p=np.tile([.6,.22,.10,.08],(60,1))
        b={0.:dict(probs=p,y_true_idx=np.full(60,3,dtype=int))}
        reg=APSStyleConformal(9,raps=True,grid=[(1,.6)],position=.5).fit(b)
        self.assertGreater(reg.q_aps[0.],1.)
        self.assertEqual(reg.predict_sets(p[:2],0.)["sets"],[[0,1,2,3]]*2)
        aps=APSStyleConformal(9).fit(b)
        self.assertLessEqual(aps.q_aps[0.],1.)
        logits=np.array([[.25,-1.4,1.7]])
        base=softmax(logits/1.7,axis=1)
        np.testing.assert_allclose(untempered_style_probs(base,1.7),softmax(logits,axis=1))

    def test_zero_expert_dispersion_recovers_reference_interval_and_shape_checks(self):
        rng=np.random.default_rng(2)
        pred=rng.uniform(size=(110,4))
        w=np.ones((4,231))/231
        buckets={}
        for r in (0.,.3,.5,.7):
            v=rng.uniform(size=(len(pred),231))*r
            buckets[r]=dict(y_true=pred+rng.normal(size=pred.shape),y_pred=pred,var_imp=v,
                            sd_ens=np.zeros_like(pred),sample_id=np.arange(len(pred)))
        old=MaskConditionalConformalRegressor(seed=3,use_intensity=True).fit(buckets,w,core_idx=[1,2])
        new=MaskConditionalConformalRegressor(seed=3,use_intensity=True,sd_penalty=.8).fit(buckets,w,core_idx=[1,2])
        for r,b in buckets.items():
            one=old.predict_intervals(pred,b["var_imp"],r)
            two=new.predict_intervals(pred,b["var_imp"],r,sd_ens=b["sd_ens"])
            np.testing.assert_allclose(one["width"],two["width"],atol=1.e-8)
            np.testing.assert_allclose(one["joint_width"],two["joint_width"],atol=1.e-8)
        with self.assertRaises(ValueError):
            new.predict_intervals(pred,buckets[0.]["var_imp"],0.,sd_ens=np.zeros((110,3)))

    def test_high_missingness_guard_preserves_quantiles_and_only_expands_sets(self):
        rng=np.random.default_rng(7)
        prob=rng.dirichlet(np.ones(6),size=100)
        bins={r:dict(probs=prob,y_true_idx=np.arange(100)%6) for r in (0.,.3,.5,.7)}
        args=dict(raps=True,position=.5,prediction_position=.20,grid=[(3,.03)])
        old=APSStyleConformal(17,**args).fit(bins)
        new=APSStyleConformal(17,high_rate_position=.10,**args).fit(bins)
        self.assertEqual(old.q_aps,new.q_aps)
        for r in (0.,.3,.5):self.assertEqual(old.predict_sets(prob,r)["sets"],new.predict_sets(prob,r)["sets"])
        for a,b in zip(old.predict_sets(prob,.7)["sets"],new.predict_sets(prob,.7)["sets"]):
            self.assertTrue(set(a).issubset(b))

    def test_scale_id_split_stays_disjoint_across_reordered_masks(self):
        rng=np.random.default_rng(4)
        ids=np.arange(200)+500
        p=rng.normal(size=(200,3));w=np.ones((3,231))/231
        data={}
        for r in (0.,.3,.5,.7):
            order=rng.permutation(len(ids))
            data[r]=dict(y_true=p[order],y_pred=np.zeros_like(p),var_imp=np.zeros((200,231)),
                         sd_ens=np.zeros_like(p),sample_id=ids[order])
        cp=MaskConditionalConformalRegressor(seed=19,use_intensity=True,sd_penalty=.8).fit(data,w,core_idx=[0,2])
        self.assertEqual((len(cp.scale_ids_),len(cp.quantile_ids_)),(66,134))
        self.assertFalse(set(cp.scale_ids_)&set(cp.quantile_ids_))
        self.assertEqual(set(cp.scale_ids_)|set(cp.quantile_ids_),set(ids))
        self.assertEqual(list(cp.n_cal_.values()),[134]*4)

    def test_risk_oof_never_scores_training_beer_in_its_own_group(self):
        n=80;truth=np.arange(n)%4==0
        cols=MARKERS
        buckets={r:dict(p_def5=np.ones((n,5))*.1) for r in (0.,.3,.5,.7)}
        model=UnionRiskFusion(seed=11)
        def fake_fit(b,y,ids,ix,seed):
            return set(ids)
        def fake_predict(trained,b,ids):
            self.assertFalse(set(ids)&trained)
            return np.full(len(ids),len(trained)/n),None,None
        with patch.object(model,"_fit_block",side_effect=fake_fit),patch.object(model,"_predict",side_effect=fake_predict):
            model.fit(buckets,truth,cols)
        for score in model.oof_.values():np.testing.assert_allclose(score,.8)
        for tr,va in subs(np.arange(n),truth,41):
            self.assertFalse(set(tr)&set(va))
            self.assertEqual(set(tr)|set(va),set(range(n)))

    def test_a3_inner_graph_receives_only_the_actual_inner_training_rows(self):
        from q2 import multitask_models as models
        from shared.data_loader import (load_raw_dataset,get_or_create_splits,
                                         compute_fold_spearman_matrix,compute_louvain_from_matrix)
        from shared.contract_config import GLOBAL_SEED
        from sklearn.model_selection import StratifiedKFold
        from threadpoolctl import threadpool_limits
        ds=load_raw_dataset()
        fold=get_or_create_splits(ds.y_fine,ds.beer_ids)[0]
        tr=np.asarray(fold["train_idx"])
        inner,_=next(StratifiedKFold(5,shuffle=True,random_state=GLOBAL_SEED+77).split(
            tr,ds.y_coarse[tr]))
        self.assertEqual(len(inner),160)
        corr=compute_fold_spearman_matrix(ds.X_raw[tr])
        graph=compute_louvain_from_matrix(corr,ds.chem_cols,threshold=.4,seed=GLOBAL_SEED)
        class StopAtInnerGraph(Exception):pass
        def capture(x):
            np.testing.assert_array_equal(x,ds.X_raw[tr[inner]])
            raise StopAtInnerGraph
        with threadpool_limits(limits=1),patch.object(models,"compute_fold_spearman_matrix",side_effect=capture):
            with self.assertRaises(StopAtInnerGraph):
                models.fit_fold_pipeline(ds.X_raw[tr],ds.M_orig[tr],ds.Y_sens.to_numpy()[tr],
                    ds.y_fine[tr],ds.Y_defect_5[tr],ds.chem_cols,sorted(set(ds.y_fine)),
                    sorted(set(ds.y_coarse)),corr,graph,mode="A3",seed=GLOBAL_SEED)

    def test_instrument_masks_use_fixed_exogenous_columns(self):
        graph=json.loads((SHARED_DIR/"louvain_communities_231.json").read_text(encoding="utf-8"))
        names=[None]*231
        for g in graph["communities"]:
            for i,col in zip(g["indices"],g["columns"]):names[i]=col
        # Named isolates are in the same fixed taxonomy.
        for i,name in zip(graph["isolated_indices"],graph["isolated_columns"]):
            names[i]=name
        cols=names
        self.assertNotIn(None,cols)
        m=instrument_masks(cols,graph)
        self.assertEqual([int(v.sum()) for v in m.values()],[216,25,24,33])
        self.assertEqual({n for n,k in zip(cols,m["Basic_Lab_Only"]) if not k},set(BASIC))
        self.assertEqual({n for n,k in zip(cols,m["Drop_GCMS_Identity33"]) if k},set(IDENTITY_33))
        self.assertFalse(np.any(m["Drop_Esters_Community"]&m["Drop_Hops_Terpenes_Community"]))

    def test_extended_expert_weights_are_valid_for_all_fifty_dimensions(self):
        rng=np.random.default_rng(31)
        y=rng.normal(size=(55,50));p=y[:,:,None]+rng.normal(size=(55,50,8))
        p[:,49,7]=y[:,49]
        w=_fit_sensory_weights(p,y)
        self.assertEqual(w.shape,(50,8))
        self.assertTrue((w>=-1.e-10).all())
        np.testing.assert_allclose(w.sum(1),1.,atol=1.e-8)
        self.assertEqual(w[49].argmax(),7)


if __name__=="__main__": unittest.main()

