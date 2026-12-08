"""Regression checks for the local Q2 branch. No access to official workbooks."""
import unittest

import numpy as np

from shared.contract_config import IDENTITY_33
from shared.data_loader import FoldPreprocessor, LOD_GLOBAL_FLOOR, generate_mcar_mask
from q2.multitask_models import _fit_sensory_weights
from q2.conformal_engine import MaskConditionalConformalRegressor


class Q2OvernightTests(unittest.TestCase):
    def test_lod_uses_training_floor_and_only_visible_cells(self):
        x = np.ones((8, len(IDENTITY_33)))
        x[:, 0] = [2, 2, 2, 2, 2, 3, 4, 5]
        x[:, 1] = np.arange(8)
        fp = FoldPreprocessor(IDENTITY_33).fit(x)
        test = np.full((8, x.shape[1]), 8.)
        test[:3, 0] = [2, 1, np.nan]
        test[0, 1] = LOD_GLOBAL_FLOOR
        mask = fp.detect_lod_mask(test)
        self.assertEqual(mask[:, 0].tolist(), [True] + [False] * 7)
        self.assertEqual(mask[:, 1].tolist(), [True] + [False] * 7)
        np.testing.assert_array_equal(mask[::-1], fp.detect_lod_mask(test[::-1]))

    def test_contract_mask_matches_independent_full_row_generation(self):
        orig = np.zeros((250, 231), dtype=bool)
        orig[5, 0] = True
        rows = [9, 5, 213]
        for rep in range(5):
            for rate in (0., .3, .5, .7):
                rng = np.random.default_rng(202600 + 100 * rep + round(100 * rate))
                expected = orig | (rng.random(orig.shape) < rate)
                np.testing.assert_array_equal(generate_mcar_mask(orig, rate, rep)[rows], expected[rows])

    def test_target_weights_are_convex_and_target_specific(self):
        rng = np.random.default_rng(31)
        y = rng.normal(size=(100, 2))
        preds = y[:, :, None] + rng.normal(size=(100, 2, 4))
        preds[:, 0, 0] = y[:, 0]
        preds[:, 1, 3] = y[:, 1]
        weights = _fit_sensory_weights(preds, y)
        np.testing.assert_allclose(weights.sum(1), 1, atol=1e-8)
        self.assertTrue((weights >= 0).all())
        self.assertEqual(weights.argmax(1).tolist(), [0, 3])
        six = np.concatenate([preds, y[:, :, None] + rng.normal(size=(100, 2, 2))], axis=2)
        six[:, 1, 5] = y[:, 1]
        wide = _fit_sensory_weights(six, y)
        self.assertEqual(wide.shape, (2, 6))
        np.testing.assert_allclose(wide.sum(1), 1, atol=1e-8)
        self.assertTrue((wide >= 0).all())

    def test_new_scale_preserves_legacy_interface_and_noncore_scale(self):
        rng = np.random.default_rng(10)
        ids = np.arange(90)
        pred = rng.uniform(-1, 2, (len(ids), 3))
        weights = np.ones((3, 231)) / 231
        oof = {}
        for r in (0., .3, .5, .7):
            var = rng.uniform(0, r, (len(ids), 231))
            err = rng.normal(size=pred.shape) * (.1 + .8 * np.maximum(pred, 0))
            oof[r] = dict(y_true=pred + err, y_pred=pred, var_imp=var, sample_id=ids)
        base = MaskConditionalConformalRegressor().fit(oof, weights, core_idx=[0, 1])
        dual = MaskConditionalConformalRegressor(use_intensity=True).fit(oof, weights, core_idx=[0, 1])
        for r, b in oof.items():
            a = base.predict_intervals(pred, b["var_imp"], r)
            z = dual.predict_intervals(pred, b["var_imp"], r)
            np.testing.assert_allclose(a["scale"][:, 2], z["scale"][:, 2])
            self.assertTrue((z["joint_width"] >= z["width"][:, :2]).all())
        self.assertTrue((dual.intensity_coef_[:2] > 0).all())


if __name__ == "__main__":
    unittest.main()

