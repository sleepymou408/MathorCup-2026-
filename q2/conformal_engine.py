"""Mask-conditional OOF calibration. A single test prediction cannot implement CV+.

For a split-conformal guarantee, use exchangeable calibration/test units and a
base predictor, feature weights and scale fixed independently of calibration.
Repeated masks of a beer are dependent. Supply sample_id per row if the same
beers occur across rates in different orders; otherwise row positions are IDs.
"""
from decimal import Decimal, ROUND_CEILING

import numpy as np
from scipy.optimize import nnls
from scipy.stats import spearmanr

RATES = (0.0, 0.3, 0.5, 0.7)
EPS = 1e-6


def _arr(x, ndim, nonnegative=False):
    a = np.asarray(x, dtype=float)
    if (a.ndim != ndim or not a.size or not np.isfinite(a).all()
            or (nonnegative and np.any(a < 0))):
        raise ValueError("Invalid shape, nonfinite value or negative weight/variance")
    return a


def _bucket(rate):
    if not np.isfinite(rate) or not 0 <= rate <= 1:
        raise ValueError("Missing rate must lie in [0, 1]")
    return min(RATES, key=lambda r: round(abs(r - rate), 14))


def _rank(n, alpha):
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")
    rank = (n + 1) * (1 - Decimal(str(alpha)))
    return int(rank.to_integral_value(rounding=ROUND_CEILING))


def _q(scores, alpha, bound=None):
    n = len(scores)
    k = _rank(n, alpha)
    if k > n:
        if bound is None:
            raise ValueError(f"No finite distribution-free quantile for n={n}, alpha={alpha}")
        return float(bound)
    return np.partition(scores, k - 1, axis=0)[k - 1]


def _indices(x, d):
    a = np.asarray(x)
    if (a.ndim != 1 or not a.size or a.dtype.kind not in "iu" or a.min() < 0
            or a.max() >= d or len(set(a)) != len(a)):
        raise ValueError("Invalid core column indices")
    return a.copy()


def _weights(x):
    w = _arr(x, 2, True)
    if w.shape[1] != 231 or not np.allclose(w.sum(1), 1, rtol=1e-6, atol=1e-8):
        raise ValueError("Expected 231 nonnegative weights summing to one per row")
    return w.copy()


class MaskConditionalConformalRegressor:
    def __init__(self, mode="local", seed=2026, *, use_intensity=False):
        if mode not in ("plain", "local"):
            raise ValueError("Unknown mode")
        self.mode, self.seed = mode, seed
        self.use_intensity = use_intensity

    def fit(self, oof_by_rate, W_feat, alpha=0.10, core_idx=None):
        """Reserve roughly one third of distinct IDs for NNLS, the rest for both CP methods."""
        w = _weights(W_feat)
        d = len(w)
        core = _indices(range(min(40, d)) if core_idx is None else core_idx, d)
        rs, us, rates, ids, predictions = [], [], [], [], []
        for rate, b in oof_by_rate.items():
            y, p = _arr(b["y_true"], 2), _arr(b["y_pred"], 2)
            v = _arr(b["var_imp"], 2, True)
            if y.shape != p.shape or y.shape[1] != d or v.shape != (len(y), 231):
                raise ValueError("Misaligned regression OOF arrays")
            keys = np.asarray(b.get("sample_id", np.arange(len(y))))
            if keys.shape != (len(y),):
                raise ValueError("Expected one sample_id per row")
            ids.extend(keys.tolist())
            if self.use_intensity:
                predictions.append(p)
            rs.append(abs(y - p))
            us.append(np.sqrt(v @ w.T))
            rates.extend([_bucket(rate)] * len(y))
        if not rs:
            raise ValueError("Empty OOF mapping")
        r, u, rates = np.vstack(rs), np.vstack(us), np.asarray(rates)
        _, inv = np.unique(ids, return_inverse=True)
        n = inv.max() + 1
        perm = np.random.default_rng(self.seed).permutation(n)
        tune = np.isin(inv, perm[:n // 3])
        a, k = np.ones(d), np.zeros(d)
        self.intensity_coef_ = np.zeros(d)
        intensity = np.maximum(np.vstack(predictions), 0.0) if self.use_intensity else None
        a_joint, k_joint = a.copy(), k.copy()
        if self.mode == "local" and tune.any():
            for j in range(d):
                x, target = u[tune, j], r[tune, j]
                if np.ptp(x) <= 1e-12:
                    a[j] = max(EPS, target.mean())
                else:
                    # Lower-bounded intercept via a = EPS + a_nonnegative.
                    coef, _ = nnls(np.column_stack((np.ones(len(x)), x)), target - EPS)
                    a[j], k[j] = EPS + coef[0], coef[1]
                a_joint[j], k_joint[j] = a[j], k[j]
                if self.use_intensity and j in core:
                    # Stronger predicted sensations can have larger absolute panel errors.
                    design = np.column_stack((np.ones(len(x)), x, intensity[tune, j]))
                    coef, _ = nnls(design, target - EPS)
                    a[j], k[j], self.intensity_coef_[j] = EPS + coef[0], coef[1], coef[2]
        self.joint_coef_ = a_joint, k_joint
        cal = ~tune
        plain = _q(r[cal], alpha)
        if self.mode == "plain":
            joint = _q(r[cal][:, core].max(1), alpha)
            qs = {b: (plain, joint) for b in RATES}
        else:
            scale = a + k * u
            if self.use_intensity:
                scale = scale + self.intensity_coef_ * intensity
            score = r / scale
            joint_scores = r / (a_joint + k_joint * u)
            qs = {}
            for b in np.unique(rates):
                rows = cal & (rates == b)
                try:
                    qs[b] = (_q(score[rows], alpha), _q(joint_scores[rows][:, core].max(1), alpha))
                except ValueError as exc:
                    raise ValueError(f"Missing-rate bucket {b}: {exc}") from exc
        self.W_feat_, self.core_idx_, self.q_plain_ = w, core, plain
        self.sigma0_, self.kappa_, self.quantiles_ = a, k, qs
        self.n_cal_ = {b: int((cal & (rates == b)).sum()) for b in RATES}
        return self

    def predict_intervals(self, y_pred, var_imp, miss_rate):
        p, v = _arr(y_pred, 2), _arr(var_imp, 2, True)
        if p.shape[1] != len(self.W_feat_) or v.shape != (len(p), 231):
            raise ValueError("Misaligned prediction arrays")
        b = _bucket(miss_rate)
        if b not in self.quantiles_:
            raise ValueError(f"No calibration rows in bucket {b}")
        q, joint = self.quantiles_[b]
        uncertainty = np.sqrt(v @ self.W_feat_.T)
        s = self.sigma0_ + self.kappa_ * uncertainty
        if self.use_intensity:
            s = s + self.intensity_coef_ * np.maximum(p, 0.0)
        aj, kj = self.joint_coef_
        sj = aj + kj * uncertainty
        h, hj = s * q, sj[:, self.core_idx_] * joint
        hj = np.maximum(hj, h[:, self.core_idx_])
        c = p[:, self.core_idx_]
        return dict(lower=p-h, upper=p+h, scale=s, width=2*h, joint_lower=c-hj,
                    joint_upper=c+hj, joint_width=2*hj)

    def evaluate(self, y_true, y_pred, var_imp, miss_rate, core_idx):
        z = self.predict_intervals(y_pred, var_imp, miss_rate)
        y, p = _arr(y_true, 2), _arr(y_pred, 2)
        if y.shape != p.shape:
            raise ValueError("Truth and predictions must align")
        c = self.core_idx_
        if core_idx is not None and not np.array_equal(c, _indices(core_idx, p.shape[1])):
            raise ValueError("Use the fitted core column order")
        covered = (z["lower"] <= y) & (y <= z["upper"])
        jc = (z["joint_lower"] <= y[:, c]) & (y[:, c] <= z["joint_upper"])
        widths, errors = z["width"][:, c].ravel(), abs(y[:, c] - p[:, c]).ravel()
        rho = spearmanr(widths, errors).statistic if np.ptp(widths) and np.ptp(errors) else 0.
        return dict(marginal_coverage_core40=float(covered[:, c].mean()),
                    marginal_coverage_full50=float(covered.mean()),
                    joint_coverage_core40=float(jc.all(1).mean()),
                    mean_piw_core40=float(widths.mean()), mean_piw_full50=float(z["width"].mean()),
                    mean_joint_piw_core40=float(z["joint_width"].mean()),
                    width_error_spearman_core40=float(rho),
                    plain_cp_coverage_core40=float((abs(y-p)[:, c] <= self.q_plain_[c]).mean()),
                    plain_cp_piw_core40=float(2*self.q_plain_[c].mean()))


def _labels(y, n, classes):
    y = np.asarray(y)
    if y.shape != (n,) or y.dtype.kind not in "fiub" or not np.isin(y, np.arange(classes)).all():
        raise ValueError("Invalid class indices")
    return y.astype(int)


def _ordered(probs):
    p = _arr(probs, 2, True)
    if np.any(p > 1) or not np.allclose(p.sum(1), 1, atol=1e-7, rtol=1e-6):
        raise ValueError("Expected a probability simplex")
    p = np.clip(p, EPS, 1-EPS)
    p /= p.sum(1, keepdims=True)
    order = np.argsort(-p, axis=1, kind="stable")
    mass = np.take_along_axis(p, order, axis=1)
    before = np.column_stack((np.zeros(len(p)), np.cumsum(mass[:, :-1], axis=1)))
    return order, before, mass


class APSStyleConformal:
    """Randomized calibration score; deterministic sets retain the crossing class."""
    def __init__(self, seed=2026):
        self.seed = seed

    def fit(self, oof_by_rate, alpha=0.10):
        if not oof_by_rate:
            raise ValueError("Empty APS OOF mapping")
        rng = np.random.default_rng(self.seed)
        bins = {r: [] for r in RATES}
        classes = None
        for rate, b in sorted(oof_by_rate.items()):
            order, before, mass = _ordered(b["probs"])
            n, c = order.shape
            if classes is not None and c != classes:
                raise ValueError("Class counts differ between buckets")
            classes = c
            y = _labels(b["y_true_idx"], n, c)
            pos = (order == y[:, None]).argmax(1)
            i = np.arange(n)
            bins[_bucket(rate)].extend(np.minimum(1., before[i, pos] + rng.random(n)*mass[i, pos]))
        self.q_aps = {r: float(_q(s, alpha, 1.)) for r, s in bins.items()}
        self.n_classes_, self.rng_ = classes, rng
        return self

    def predict_sets(self, probs, miss_rate, randomized=False):
        order, before, mass = _ordered(probs)
        if order.shape[1] != self.n_classes_:
            raise ValueError("Unexpected class count")
        q = self.q_aps[_bucket(miss_rate)]
        u = self.rng_.random((len(order), 1)) if randomized else 0.
        keep = np.minimum(1., before + u*mass) <= q
        keep[:, 0] = True
        return dict(sets=[o[k].tolist() for o, k in zip(order, keep)],
                    set_sizes=keep.sum(1), q_hat=q)

    def evaluate(self, y_true_idx, probs, miss_rate):
        z = self.predict_sets(probs, miss_rate)
        y = _labels(y_true_idx, len(z["sets"]), self.n_classes_)
        return dict(coverage=float(np.mean([a in s for a, s in zip(y, z["sets"])])),
                    mean_set_size=float(z["set_sizes"].mean()),
                    singleton_rate=float((z["set_sizes"] == 1).mean()))


def _risk(x):
    p = _arr(x, 1)
    if np.any((p < 0) | (p > 1)):
        raise ValueError("Risk outside [0, 1]")
    return np.clip(p, EPS, 1-EPS)


class MondrianRiskTriage:
    """OOF keys p_oof and y_true (aliases probs and y_oof)."""
    def fit(self, oof_by_rate, alpha_safe=0.10, alpha_defect=0.10):
        if not oof_by_rate:
            raise ValueError("Empty triage OOF mapping")
        bins = {r: ([], []) for r in RATES}
        for rate, b in oof_by_rate.items():
            p = _risk(b.get("p_oof", b.get("probs")))
            y = _labels(b.get("y_true", b.get("y_oof")), len(p), 2)
            s0, s1 = bins[_bucket(rate)]
            s0.extend(p[y == 0])
            s1.extend(1 - p[y == 1])
        self.quantiles_ = {r: (_q(a, alpha_safe, 1.), _q(b, alpha_defect, 1.))
                           for r, (a, b) in bins.items()}
        return self

    def predict_triage(self, probs, miss_rate):
        p = _risk(probs)
        q0, q1 = self.quantiles_[_bucket(miss_rate)]
        safe, defect = p <= q0, 1-p <= q1
        mask = np.column_stack((safe, defect))
        return dict(triage=np.select([safe & ~defect, defect & ~safe], ["GREEN", "RED"],
                                     default="YELLOW"),
                    sets=[np.flatnonzero(m).tolist() for m in mask])

    def evaluate(self, y_true, probs, miss_rate):
        z = self.predict_triage(probs, miss_rate)
        y = _labels(y_true, len(z["sets"]), 2)
        g, r = z["triage"] == "GREEN", z["triage"] == "RED"
        return dict(green_rate=float(g.mean()), red_rate=float(r.mean()),
                    yellow_rate=float((~g & ~r).mean()),
                    green_fnr=float(g[y == 1].mean()) if y.any() else None,
                    red_precision=float(y[r].mean()) if r.any() else None,
                    overall_coverage=float(np.mean([a in s for a, s in zip(y, z["sets"])])))


def recommend_top_retest_compounds(missing_mask_row, var_imp_row, W_sens, chem_cols,
                                   w_defect=None, top_k=3):
    """Pass target rows of W_sens. Optional defect weights add one target's importance."""
    m, v = np.asarray(missing_mask_row), _arr(var_imp_row, 1, True)
    w = _arr(W_sens, 2, True).sum(0)
    if (m.shape != v.shape or w.shape != v.shape or len(chem_cols) != len(v)
            or not np.isin(m, [0, 1]).all() or not isinstance(top_k, (int, np.integer))
            or top_k < 0):
        raise ValueError("Invalid mask, feature alignment or top_k")
    if w_defect is not None:
        extra = _arr(w_defect, 1, True)
        if extra.shape != w.shape:
            raise ValueError("Invalid defect weight shape")
        w += extra
    candidates = np.flatnonzero(m)
    score = w*v
    best = candidates[np.argsort(-score[candidates], kind="stable")[:top_k]]
    return [dict(rank=k, compound=chem_cols[j], col_idx=int(j), imp_var=float(v[j]),
                 importance_weight=float(w[j]), uncertainty_reduction_score=float(score[j]))
            for k, j in enumerate(best, 1)]


if __name__ == "__main__":
    rng = np.random.default_rng(2026)
    w = rng.dirichlet(np.ones(231), 50)
    def batch(r, n):
        v = rng.uniform(size=(n, 231)) * r
        y = rng.normal(size=(n, 50)) * (.1 + np.sqrt(v @ w.T))
        return dict(y_true=y, y_pred=y*0, var_imp=v)
    oof = {r: batch(r, 90) for r in RATES}
    core = np.arange(49, 9, -1)
    model = MaskConditionalConformalRegressor().fit(oof, w, core_idx=core)
    plain = MaskConditionalConformalRegressor("plain").fit(oof, w, core_idx=core)
    for r in RATES:
        b = batch(r, 23)
        z = model.predict_intervals(b["y_pred"], b["var_imp"], r)
        assert z["joint_width"].shape == (23, 40)
        assert np.all(z["joint_width"] >= z["width"][:, core])
        m = model.evaluate(**b, miss_rate=r, core_idx=core)
        base = plain.evaluate(**b, miss_rate=r, core_idx=core)
        assert np.isclose(m["plain_cp_piw_core40"], base["mean_piw_core40"])
        assert np.isfinite(list(m.values())).all()
    probs = rng.dirichlet(np.ones(22), 90)
    aps = APSStyleConformal().fit({0.: dict(probs=probs, y_true_idx=probs.argmax(1))})
    assert aps.evaluate(probs.argmax(1), probs, 0.)["coverage"] == 1.
    assert min(aps.predict_sets(probs, 0., True)["set_sizes"]) >= 1
    tri = MondrianRiskTriage().fit({0.: dict(y_true=[0]*12+[1]*12, p_oof=[.2]*12+[.8]*12)})
    assert tri.predict_triage([.1, .5, .9], 0.)["triage"].tolist() == ["GREEN","YELLOW","RED"]
    assert tri.predict_triage([.5], .7)["sets"] == [[0, 1]]
    names = [str(i) for i in range(231)]
    top = recommend_top_retest_compounds(np.arange(231)<2, np.ones(231), w, names)
    assert {e["col_idx"] for e in top} == {0, 1}
    print("Regression / APS / Mondrian / retest self-test passed")
