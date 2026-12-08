"""Cross-fitted five-defect probabilities and a direct-union comparison.

All masks belonging to one training beer share its group. The optional direct
head is evaluated as an alternative to operational Mondrian triage.
"""
import numpy as np
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from q2.eb_defect_risk import GeneralizedNoisyOR
from shared.contract_config import DEFECT_5_SENSORY, SENS_50

DI = [SENS_50.index(name) for name in DEFECT_5_SENSORY]
MARKERS = (
    "DMS", "X2.3.butanedione", "X4VG", "X.E..2.nonenal", "linalool", "geraniol",
    "alpha.humulene", "E.caryophyllene", "X1.alpha.terpineol", "citronellol",
    "SO2.mg.L.", "H2S", "MeSH", "color.EBC.", "ethanol..v.v.", "bitterness",
)
RISK_RATES = (0.0, 0.5)


def subs(ids, y, seed, n=3):
    cv = StratifiedKFold(n, shuffle=True, random_state=seed)
    return [(ids[t], ids[v]) for t, v in cv.split(ids, y[ids])]


class SparseDefectExperts:
    """Five elastic-net logistic heads with a concentration marker for each fault."""

    def __init__(self, marker_idx, seed):
        self.marker_idx = marker_idx
        self.seed = seed

    def design(self, bucket, ids, k):
        z = np.clip(bucket["x_risk"][ids], -4, 4)
        # The final fault has no unique physical anchor. Linalool is a hop proxy.
        return np.column_stack((z[:, self.marker_idx[k]], z[:, self.marker_idx], 0.24 * z))

    def fit(self, buckets, ids):
        self.fits = []
        for k in range(5):
            labels = buckets[0.0]["y_def5_true"][ids, k]
            prior = float(labels.mean())
            model = None
            if min(labels.sum(), len(ids) - labels.sum()) >= 3:
                x = np.vstack([self.design(buckets[r], ids, k) for r in RISK_RATES])
                model = LogisticRegression(
                    solver="saga", l1_ratio=0.35, C=0.45 / len(RISK_RATES),
                    max_iter=400, tol=0.002, random_state=self.seed + k,
                ).fit(x, np.tile(labels, len(RISK_RATES)))
            self.fits.append((model, prior))
        return self

    def predict(self, bucket, ids):
        extra = []
        for k, (model, prior) in enumerate(self.fits):
            p = (model.predict_proba(self.design(bucket, ids, k))[:, 1]
                 if model is not None else np.full(len(ids), prior))
            extra.append(p)
        return np.clip(0.45 * np.column_stack(extra) + 0.55 * bucket["p_def5"][ids], 1e-6, 1-1e-6)


class DirectUnion:
    """Regularized comparator over OOF faults, potency summaries, style and chemistry."""

    def __init__(self, marker_idx, seed):
        self.marker_idx, self.seed = marker_idx, seed

    def design(self, b, ids):
        raw = b["y_sens_pred_raw"] if "y_sens_pred_raw" in b else b["y_sens_raw"]
        ys = raw[ids][:, DI]
        ordered = np.sort(ys, axis=1)
        p = np.clip(b["p_def5"][ids], 1e-5, 1 - 1e-5)
        chemistry = np.clip(b["x_risk"][ids], -4, 4)[:, self.marker_idx]
        return np.column_stack((logit(p), ys, ys.mean(1), ordered[:, -1],
                                ordered[:, -2:].mean(1), b["p_coarse"][ids], chemistry))

    def fit(self, buckets, y, ids):
        x = np.vstack([self.design(buckets[r], ids) for r in RISK_RATES])
        self.scaler = StandardScaler().fit(x)
        self.weights = np.ones(x.shape[1])
        self.weights[13:] = 0.16
        x = self.scaler.transform(x) * self.weights
        self.lr = LogisticRegression(C=0.075 / len(RISK_RATES), max_iter=500,
                                     random_state=self.seed).fit(x, np.tile(y[ids], len(RISK_RATES)))
        return self

    def predict(self, b, ids):
        x = self.scaler.transform(self.design(b, ids)) * self.weights
        return self.lr.predict_proba(x)[:, 1]


class UnionRiskFusion:
    """Fit the component heads and optional fusion weights exclusively on training IDs."""

    def __init__(self, mode="fault_en", seed=2026):
        if mode not in ("fault_en", "fault_fusion"):
            raise ValueError("Unknown union model")
        self.mode, self.seed = mode, seed

    def _fit_block(self, bs, y, ids, ix, seed):
        folds = subs(ids, y, seed)
        full = SparseDefectExperts(ix, seed).fit(bs, ids)
        p5 = {r: b["p_def5"].copy() for r, b in bs.items()}
        for train, val in folds:
            model = SparseDefectExperts(ix, seed).fit(bs, train)
            for r, b in bs.items():
                p5[r][val] = model.predict(b, val)

        def noisy(index):
            x = np.vstack([p5[r][index] for r in RISK_RATES])
            return GeneralizedNoisyOR(l2=0.05).fit(x, np.tile(y[index], len(RISK_RATES)))

        nor = noisy(ids)
        if self.mode == "fault_en":
            return nor, None, full, 0.0

        direct = DirectUnion(ix, seed).fit(bs, y, ids)
        base_scores, direct_scores, truth = [], [], []
        for train, val in folds:
            nor_cv = noisy(train)
            direct_cv = DirectUnion(ix, seed).fit(bs, y, train)
            for r, b in bs.items():
                base_scores.extend(nor_cv.predict_proba(p5[r][val]))
                direct_scores.extend(direct_cv.predict(b, val))
                truth.extend(y[val])
        base_scores, direct_scores, truth = map(np.asarray, (base_scores, direct_scores, truth))

        def loss(weight):
            p = (1 - weight) * base_scores + weight * direct_scores
            return np.mean((truth - p) ** 2) + 0.08 * (1 - roc_auc_score(truth, p))

        weight = min((0.0, 0.15, 0.3, 0.5, 0.75, 0.9), key=loss)
        return nor, direct, full, weight

    @staticmethod
    def _predict(models, b, ids):
        nor, direct, experts, weight = models
        p5 = experts.predict(b, ids)
        component = nor.predict_proba(p5)
        risk = component if direct is None else (1-weight)*component + weight*direct.predict(b, ids)
        return risk, component, p5

    def fit(self, bs, y, columns, calibrate_triage=True):
        y = np.asarray(y, dtype=int)
        ids = np.arange(len(y))
        ix = [list(columns).index(c) for c in MARKERS]
        self.models_ = self._fit_block(bs, y, ids, ix, self.seed)
        self.oof_ = {}
        if calibrate_triage:
            self.oof_ = {r: np.zeros(len(y)) for r in bs}
            for train, val in subs(ids, y, self.seed + 37, 5):
                nested = self._fit_block(bs, y, train, ix, self.seed + 3)
                for r, b in bs.items():
                    self.oof_[r][val] = self._predict(nested, b, val)[0]
        return self

    def predict(self, bucket):
        return self._predict(self.models_, bucket, np.arange(len(bucket["p_def5"])))

