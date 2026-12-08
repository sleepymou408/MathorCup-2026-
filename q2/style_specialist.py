"""Parent-shrunk style prototypes on calibrated chemistry and observed channels."""
import numpy as np
from scipy.linalg import solve
from scipy.special import softmax
from sklearn.covariance import LedoitWolf

from q2.panel import PANEL44


class _Prototype:
    def __init__(self, parents, indices, augmented):
        self.parents = np.asarray(parents)
        self.ix = indices
        self.augmented = augmented

    def fit(self, ranks, coarse, fine):
        z = ranks[:, self.ix]
        n, d = z.shape
        n_parent = int(self.parents.max()) + 1
        parent = np.stack([z[coarse == g].mean(0) if (coarse == g).any() else z.mean(0)
                           for g in range(n_parent)])
        count = np.bincount(fine, minlength=len(self.parents))
        pseudo = 6.0 if self.augmented else 3.0
        self.means = np.stack([(z[fine == k].sum(0) + pseudo*parent[g]) / (count[k]+pseudo)
                               for k, g in enumerate(self.parents)])
        self.logprior = np.log((count+1)/(n+len(self.parents)))
        sigma = LedoitWolf().fit(z-self.means[fine]).covariance_
        self.diagonal = np.diag(np.maximum(np.diag(sigma), 1e-4))
        self.cov = 0.90*sigma + 0.10*self.diagonal + 1e-5*np.eye(d)
        self.linear = []
        for cov in (self.cov, 0.45*self.cov + 0.55*self.diagonal):
            coef = solve(cov, self.means.T, assume_a="pos")
            self.linear.append((coef, -0.5*np.sum(coef.T*self.means, axis=1)))
        return self

    def predict(self, ranks, rate, observed=None):
        z = ranks[:, self.ix]
        if observed is None:
            logits = [z@coef + bias for coef, bias in self.linear]
            return softmax(((1-rate)*logits[0]+rate*logits[1])/2 + self.logprior, axis=1)
        logits = []
        for row, seen, r in zip(z, observed[:, self.ix], rate[:, 0]):
            if not seen.any():
                logits.append(self.logprior)
                continue
            group = np.ix_(seen, seen)
            cov = (1-0.55*r)*self.cov[group] + 0.55*r*self.diagonal[group]
            mu = self.means[:, seen]
            coef = solve(cov, mu.T, assume_a="pos")
            logits.append((row[seen]@coef - 0.5*np.sum(mu*coef.T, axis=1))/2 + self.logprior)
        return softmax(np.stack(logits), axis=1)


class StyleSpecialist:
    """Use the 44-marker panel at low missingness and observed-channel distances at high missingness."""

    def __init__(self, n_fine, parents, rank_width, seed, augmented, chem_cols):
        if n_fine != len(parents):
            raise ValueError("Fine-class and parent order do not align")
        self.p = rank_width
        self.panel = _Prototype(parents, [chem_cols.index(c) for c in PANEL44], augmented)
        self.observed = _Prototype(parents, np.arange(rank_width), augmented)

    def fit(self, x, coarse, fine):
        ranks = x[:, -self.p:]
        self.panel.fit(ranks, coarse, fine)
        self.observed.fit(ranks, coarse, fine)
        return self

    def predict(self, x, rate=None, observed=None):
        ranks = x[:, -self.p:]
        rate = np.zeros(len(x)) if rate is None else np.asarray(rate)
        weight = np.clip(rate, 0.0, 1.0)[:, None]
        a = self.panel.predict(ranks, weight)
        b = self.observed.predict(ranks, weight, observed)
        return (1-weight)*a + weight*b

