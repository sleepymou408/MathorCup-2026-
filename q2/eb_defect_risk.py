"""Five-defect risk. Inputs are in dms, diacetyl, X4vg, t2n, stale_hops order."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import ndtr
from sklearn.metrics import roc_auc_score

EPS = 1e-6


def _matrix(x, cols):
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or x.shape[1] != cols or not x.size or not np.isfinite(x).all():
        raise ValueError(f"Expected a finite nonempty matrix with {cols} columns")
    return x


def _probs(x, cols=5):
    x = _matrix(x, cols)
    if np.any((x < 0) | (x > 1)):
        raise ValueError("Probabilities outside [0, 1]")
    return x


def _clip(p):
    return np.clip(p, EPS, 1 - EPS)


def _union(p):
    return _clip(-np.expm1(np.log1p(-_clip(p)).sum(axis=1)))


class GeneralizedNoisyOR:
    """L2 is applied to the mean Bernoulli negative log likelihood."""
    def __init__(self, l2=0.01):
        if not np.isfinite(l2) or l2 < 0:
            raise ValueError("l2 must be finite and nonnegative")
        self.l2 = l2

    def fit(self, P_oof, y_union_oof):
        h = -np.log1p(-_clip(_probs(P_oof)))
        y = np.asarray(y_union_oof)
        if y.shape != (len(h),) or not np.isin(y, [0, 1]).all():
            raise ValueError("Expected one binary union label per row")

        def objective(g):
            t = h @ g
            p = -np.expm1(-t)
            loss = np.mean((1 - y) * t - y * np.log(p))
            grad = h.T @ (1 - y / p) / len(y)
            return loss + self.l2 * np.sum((g - 1)**2), grad + 2 * self.l2 * (g - 1)

        opt = minimize(objective, np.ones(5), jac=True, method="L-BFGS-B",
                       bounds=[(0.05, 5.0)] * 5)
        if not opt.success:
            raise RuntimeError(opt.message)
        self.gamma_ = opt.x
        return self

    def _hazard(self, P):
        return -np.log1p(-_clip(_probs(P))) * self.gamma_

    def predict_proba(self, P_test):
        return _clip(-np.expm1(-self._hazard(P_test).sum(axis=1)))

    def attribute_contributions(self, P_test):
        h = self._hazard(P_test)
        return h / h.sum(axis=1, keepdims=True)


def _strength(Y, group, parent, manual):
    """Nested unbalanced one-way ANOVA, sums of squares pooled over dimensions."""
    if manual is not None:
        if not np.isfinite(manual) or not 2 <= manual <= 20:
            raise ValueError("Prior strength must be in [2, 20]")
        return float(manual)
    within = between = effective = 0.0
    df_w = df_b = 0
    for p in np.unique(parent):
        yp, gp = Y[parent == p], group[parent == p]
        ns = []
        for g in np.unique(gp):
            a = yp[gp == g]
            ns.append(len(a))
            within += np.square(a - a.mean(0)).sum()
            between += len(a) * np.square(a.mean(0) - yp.mean(0)).sum()
        effective += len(yp) - np.dot(ns, ns) / len(yp)
        df_b += len(ns) - 1
        df_w += len(yp) - len(ns)
    if not df_w or not df_b or effective <= 0:
        return 20.0
    noise = within / df_w
    signal = (between - df_b * noise) / effective
    return float(np.clip(noise / signal, 2, 20)) if signal > 0 else 20.0


class HierarchicalEBStyleThreshold:
    def __init__(self, z0=1.5, match_global_rate=False, m1=None, m2=None):
        self.z0, self.match_global_rate = z0, match_global_rate
        self.m1, self.m2 = m1, m2

    def fit(self, Y_def_train, y_fine_train, fine_to_coarse, fine_classes,
            z0=None, match_tau=1.0):
        Y = _matrix(Y_def_train, 5)
        labels = np.asarray(y_fine_train)
        classes = list(fine_classes)
        if (labels.shape != (len(Y),) or len(set(classes)) != len(classes)
                or not np.isin(labels, classes).all() or not np.isfinite(match_tau)):
            raise ValueError("Check style labels, class order and match_tau")
        index = {g: i for i, g in enumerate(classes)}
        fi = np.array([index[g] for g in labels])
        _, parent = np.unique([fine_to_coarse[g] for g in classes], return_inverse=True)
        ci = parent[fi]
        m1 = _strength(Y, ci, np.zeros_like(ci), self.m1)
        m2 = _strength(Y, fi, ci, self.m2)
        glob = Y.mean(0)
        coarse = np.empty((parent.max() + 1, 5))
        ss = np.zeros(5)
        for c in range(len(coarse)):
            v = Y[ci == c]
            coarse[c] = (v.sum(0) + m1 * glob) / (len(v) + m1)
            if len(v):
                ss += np.square(v - v.mean(0)).sum(0)
        sd = np.maximum(0.15, np.sqrt(ss / max(1, len(Y) - len(np.unique(ci)))))
        mu = np.array([(Y[fi == i].sum(0) + m2 * coarse[c]) / ((fi == i).sum() + m2)
                       for i, c in enumerate(parent)])
        z = float(self.z0 if z0 is None else z0)
        if not np.isfinite(z):
            raise ValueError("z0 must be finite")
        if self.match_global_rate and z0 is None:
            # Match the binary UNION count. Ties may make an exact match impossible.
            t = np.unique(((Y - mu[fi]) / sd).max(1))
            candidates = np.r_[t[0] - 1, t[:-1] + np.diff(t) / 2, t[-1] + 1, z]
            target = (Y > match_tau).any(1).sum()
            def key(a):
                count = (Y > mu[fi] + a * sd).any(1).sum()
                return abs(count - target), abs(a - z)
            z = float(min(candidates, key=key))
        self.m1_, self.m2_, self.sigma_, self.z0_ = m1, m2, sd, z
        self.fine_classes_, self.index_ = tuple(classes), index
        self.mu_eb_, self.tau_matrix_ = mu, mu + z * sd
        self.train_union_rate_ = float((Y > self.tau_matrix_[fi]).any(1).mean())
        self.target_union_rate_ = float((Y > match_tau).any(1).mean())
        return self

    def predict_exceedance(self, P_style_fine, Y_def_hat, S_def_hat):
        w = _probs(P_style_fine, len(self.fine_classes_))
        y, s = _matrix(Y_def_hat, 5), _matrix(S_def_hat, 5)
        if (len(w) != len(y) or y.shape != s.shape or np.any(s <= 0)
                or not np.allclose(w.sum(1), 1, atol=1e-7, rtol=1e-6)):
            raise ValueError("Check row alignment, simplex and positive scales")
        with np.errstate(over="ignore"):
            tail = ndtr((y[:, None] - self.tau_matrix_) / s[:, None])
        p = _clip(np.einsum("ng,ngk->nk", w / w.sum(1, keepdims=True), tail))
        return dict(p_per_defect=p, p_union=_union(p), tau_matrix=self.tau_matrix_.copy(),
                    mu_eb=self.mu_eb_.copy(), z0=self.z0_)

    def evaluate_false_positive_reduction(self, Y_def_true, y_fine_true,
            p_uniform_per_defect, p_eb_per_defect, defect_names,
            focus_styles=("Wheat", "Tripel", "Strong ale", "Dubbel")):
        """Both predictors share each reference. FPR uses p >= 0.5. Undefined = None."""
        y = _matrix(Y_def_true, 5)
        styles = np.asarray(y_fine_true)
        pu, pe = map(_probs, (p_uniform_per_defect, p_eb_per_defect))
        if pu.shape != y.shape or pe.shape != y.shape or styles.shape != (len(y),):
            raise ValueError("Misaligned evaluation inputs")
        if len(defect_names) != 5 or len(set(defect_names)) != 5:
            raise ValueError("Expected five distinct defect names in matrix order")
        k = list(defect_names).index("X4vg")
        focus = np.isin(styles, focus_styles)
        idx = [self.index_[g] for g in styles]

        def compare(truth):
            neg = focus & ~truth[:, k]
            union = truth.any(1)
            out = {"n_focus_negative": int(neg.sum())}
            for name, p in (("uniform", pu), ("eb", pe)):
                u = _union(p)
                out[name] = dict(x4vg_fpr=float((p[neg, k] >= .5).mean()) if neg.any() else None,
                                 union_brier=float(np.mean((u - union)**2)),
                                 union_auc=float(roc_auc_score(union, u)) if union.any() and not union.all() else None)
            out["x4vg_fpr_reduction"] = (out["uniform"]["x4vg_fpr"] - out["eb"]["x4vg_fpr"]
                                          if neg.any() else None)
            return out
        return {"uniform_reference": compare(y > 1.0),
                "style_reference": compare(y > self.tau_matrix_[idx])}


if __name__ == "__main__":
    rng = np.random.default_rng(2026)
    names = ["Wheat", "Tripel"] + [f"g{i}" for i in range(20)]
    groups = {g: i % 7 for i, g in enumerate(names)}
    labels = np.repeat(names[:-1], np.arange(2, 23))
    y = rng.normal(size=(len(labels), 5))
    eb = HierarchicalEBStyleThreshold(match_global_rate=True).fit(y, labels, groups, names)
    p = rng.uniform(size=(len(y), 5))
    model = GeneralizedNoisyOR().fit(p, (y > 1).any(1))
    assert np.allclose(model.attribute_contributions([[0]*5, [1]*5]).sum(1), 1)
    w = rng.dirichlet(np.ones(22), 13)
    pred = eb.predict_exceedance(w, np.zeros((13, 5)), np.ones((13, 5)))
    assert np.allclose(pred["p_per_defect"], _clip(w @ ndtr(-eb.tau_matrix_)))
    const = HierarchicalEBStyleThreshold().fit(y*0, labels, groups, names)
    assert np.allclose(const.tau_matrix_, 1.5 * .15)
    metrics = eb.evaluate_false_positive_reduction(y[:13], labels[:13], p[:13],
        pred["p_per_defect"], ["dms", "diacetyl", "X4vg", "t2n", "stale_hops"])
    assert 0 <= metrics["uniform_reference"]["eb"]["union_brier"] <= 1
    print("EB / Noisy-OR self-test passed")
