"""
Modality 2 Engine: Nonparanormal Gaussian Copula Imputer with analytical conditional
variance propagation and Louvain community observed-only summary features.

Mathematical foundation:
- Marginal ECDF normal-score transform: z_j = Phi^{-1}(Winsorized-ECDF_j(x_j))
- Spearman-to-Gaussian correlation map: [R_G]_{uv} = 2 * sin(pi/6 * [R_S]_{uv})
- Nearest PSD projection + fold-internal shrinkage: Sigma_lam = (1 - lam) R_G^+ + lam I
- Exact conditional inference for unobserved set U given observed set O:
    z_hat_U = Sigma_{UO} Sigma_{OO}^{-1} z_O
    var_U   = diag(Sigma_{UU} - Sigma_{UO} Sigma_{OO}^{-1} Sigma_{OU}) in [0, 1]
    x_hat_U = F_hat_U^{-1}(Phi(z_hat_U))
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.stats import norm, rankdata


@dataclass
class CopulaImputeResult:
    X_imp: np.ndarray          # (n, p) imputed in preprocessed feature scale (observed untouched)
    Z_imp: np.ndarray          # (n, p) imputed normal-score latent space
    var_imp: np.ndarray        # (n, p) conditional latent variance in [0, 1] (0 for observed)
    comm_features: np.ndarray  # (n, 2*K + 3) community observed means, coverages, global diagnostics
    comm_feature_names: List[str]


def _nearest_psd_corr(R: np.ndarray, min_eig: float = 1e-4) -> np.ndarray:
    """Project symmetric matrix R onto PSD correlation cone with unit diagonal."""
    R_sym = 0.5 * (R + R.T)
    eigvals, eigvecs = np.linalg.eigh(R_sym)
    eigvals_clipped = np.maximum(eigvals, min_eig)
    R_psd = (eigvecs * eigvals_clipped) @ eigvecs.T
    d = np.sqrt(np.maximum(np.diag(R_psd), 1e-12))
    R_psd = R_psd / np.outer(d, d)
    R_psd = 0.5 * (R_psd + R_psd.T)
    np.fill_diagonal(R_psd, 1.0)
    return R_psd


def spearman_to_gaussian_corr(R_spearman: np.ndarray) -> np.ndarray:
    """Convert Spearman rank correlation matrix to PSD Gaussian Copula correlation matrix."""
    R_clean = np.where(np.isfinite(R_spearman), R_spearman, 0.0)
    R_clean = np.clip(0.5 * (R_clean + R_clean.T), -1.0, 1.0)
    np.fill_diagonal(R_clean, 1.0)
    R_g = 2.0 * np.sin((np.pi / 6.0) * R_clean)
    np.fill_diagonal(R_g, 1.0)
    return _nearest_psd_corr(R_g, min_eig=1e-4)


class NonparanormalCopulaImputer:
    """
    Fold-internal Nonparanormal Gaussian Copula imputer with analytical variance & Louvain features.
    """

    def __init__(
        self,
        R_spearman: np.ndarray,
        louvain_info: Dict,
        lambda_grid: Sequence[float] = (0.05, 0.10, 0.15, 0.20, 0.25, 0.35),
        tune_mask_rate: float = 0.40,
        recompute_r_in_tune: bool = False,
        random_state: int = 2026,
    ):
        self.spectral = False
        self.R_spearman = np.array(R_spearman, dtype=np.float64, copy=True)
        self.louvain_info = louvain_info
        self.lambda_grid = tuple(float(x) for x in lambda_grid)
        self.tune_mask_rate = float(tune_mask_rate)
        self.recompute_r_in_tune = bool(recompute_r_in_tune)
        self.random_state = int(random_state)

        self.R_g_psd_: Optional[np.ndarray] = None
        self.best_lambda_: float = 0.10
        self.Sigma_: Optional[np.ndarray] = None
        self.x_knots_: List[np.ndarray] = []
        self.z_knots_: List[np.ndarray] = []
        self.col_medians_: Optional[np.ndarray] = None
        self.col_means_: Optional[np.ndarray] = None
        self.col_stds_: Optional[np.ndarray] = None

    def regularize(self,r):
        if not self.spectral:return r
        # Fixed low-rank plus diagonal covariance reduces sampling noise at n < p.
        e,v=np.linalg.eigh(r)
        k=min(16,len(e))
        low=(v[:,-k:]*np.maximum(e[-k:]-.75,0.))@v[:,-k:].T
        low+=np.diag(np.maximum(.02,1-np.diag(low)))
        sd=np.sqrt(np.diag(low)); low/=np.outer(sd,sd)
        return .35*r+.65*low

    def _fit_marginals(self, X_train: np.ndarray) -> None:
        n, p = X_train.shape
        self.x_knots_ = []
        self.z_knots_ = []
        self.col_medians_ = np.zeros(p, dtype=np.float64)
        self.col_means_ = np.zeros(p, dtype=np.float64)
        self.col_stds_ = np.ones(p, dtype=np.float64)

        for j in range(p):
            col = X_train[:, j]
            obs = col[np.isfinite(col)]
            if obs.size == 0:
                self.x_knots_.append(np.array([0.0]))
                self.z_knots_.append(np.array([0.0]))
                continue
            self.col_medians_[j] = float(np.median(obs))
            self.col_means_[j] = float(np.mean(obs))
            sd = float(np.std(obs))
            self.col_stds_[j] = sd if sd > 1e-8 else 1.0

            m = obs.size
            # Winsorized Nonparanormal truncation delta_n (Liu et al. 2009)
            delta = 1.0 / (4.0 * (m ** 0.25) * np.sqrt(np.pi * np.log(max(m, 3))))
            delta = float(np.clip(delta, 1.0 / (2.0 * m + 2.0), 0.05))

            ranks = rankdata(obs, method="average")
            u = (ranks - 0.5) / m
            u = np.clip(u, delta, 1.0 - delta)
            z = norm.ppf(u)

            # Deduplicate x values by averaging z at identical x (critical for LOD floors!)
            uniq_x, inv = np.unique(obs, return_inverse=True)
            uniq_z = np.zeros_like(uniq_x, dtype=np.float64)
            counts = np.bincount(inv)
            np.add.at(uniq_z, inv, z)
            uniq_z /= counts

            self.x_knots_.append(uniq_x)
            self.z_knots_.append(uniq_z)

    def _to_normal_scores(self, X: np.ndarray) -> np.ndarray:
        n, p = X.shape
        Z = np.full((n, p), np.nan, dtype=np.float64)
        for j in range(p):
            col = X[:, j]
            obs = np.isfinite(col)
            if not np.any(obs):
                continue
            xk = self.x_knots_[j]
            zk = self.z_knots_[j]
            if xk.size == 1:
                Z[obs, j] = 0.0
            else:
                Z[obs, j] = np.interp(col[obs], xk, zk)
        return Z

    def _from_normal_scores(self, Z: np.ndarray) -> np.ndarray:
        n, p = Z.shape
        X_rec = np.zeros((n, p), dtype=np.float64)
        for j in range(p):
            xk = self.x_knots_[j]
            zk = self.z_knots_[j]
            if xk.size == 1:
                X_rec[:, j] = xk[0]
            else:
                # zk is strictly non-decreasing because xk is strictly increasing
                X_rec[:, j] = np.interp(Z[:, j], zk, xk)
        return X_rec

    @staticmethod
    def _conditional_infer(
        Z_obs: np.ndarray, Sigma: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Exact Gaussian conditional mean and marginal variance per sample."""
        n, p = Z_obs.shape
        Z_imp = np.array(Z_obs, dtype=np.float64, copy=True)
        var_imp = np.zeros((n, p), dtype=np.float64)

        for i in range(n):
            row = Z_obs[i]
            miss = np.isnan(row)
            n_miss = int(np.sum(miss))
            if n_miss == 0:
                continue
            obs_idx = np.where(~miss)[0]
            miss_idx = np.where(miss)[0]
            if obs_idx.size == 0:
                Z_imp[i, miss_idx] = 0.0
                var_imp[i, miss_idx] = 1.0
                continue

            S_oo = Sigma[np.ix_(obs_idx, obs_idx)]
            S_ou = Sigma[np.ix_(obs_idx, miss_idx)]
            c, lower = cho_factor(S_oo, lower=True, check_finite=False)
            A = cho_solve((c, lower), S_ou, check_finite=False)  # shape (|O|, |U|)
            Z_imp[i, miss_idx] = A.T @ row[obs_idx]
            # diag(S_uu - S_uo S_oo^{-1} S_ou) = 1 - sum_k A[k, :] * S_ou[k, :]
            explained = np.einsum("ij,ij->j", A, S_ou)
            var_imp[i, miss_idx] = np.clip(1.0 - explained, 0.0, 1.0)

        return Z_imp, var_imp

    def _tune_shrinkage(self, Z_train: np.ndarray, X_train=None) -> float:
        """
        Select optimal shrinkage lambda strictly inside the training fold.
        When `recompute_r_in_tune=True` (A3 zero-leakage mode), splits Z_train into
        internal fit/val halves and re-estimates Spearman R on the fit half so lambda
        never overfits the rank-deficient n<p sample correlation matrix.
        """
        if len(self.lambda_grid) == 1:
            return self.lambda_grid[0]

        rng = np.random.default_rng(self.random_state)
        n, p = Z_train.shape
        eye = np.eye(p, dtype=np.float64)

        if self.recompute_r_in_tune and n >= 40:
            perm = rng.permutation(n)
            mid = n // 2
            tr_idx, va_idx = perm[:mid], perm[mid:]
            # Ranks on the tuning half are independent of validation extrema and
            # invariant to the monotone IDENTITY_33 scale chosen by the enclosing fit.
            from scipy.special import ndtri
            if X_train is None: raise ValueError("Strict tuning requires measurements")
            sub = X_train[tr_idx]
            Z_tr_half = sub
            Z_val = np.full_like(X_train[va_idx], np.nan)
            for j, ref in enumerate(sub.T):
                knots = np.sort(ref[np.isfinite(ref)])
                if not len(knots): continue
                v = X_train[va_idx,j]; ok = np.isfinite(v)
                a, b = (np.searchsorted(knots, v[ok], side=side) for side in ("left","right"))
                Z_val[ok,j] = ndtri((a+b+1)/(2*len(knots)+2))
            # Fast rank correlation on fit half (normal scores preserve ranks!)
            import pandas as pd
            R_half = pd.DataFrame(Z_tr_half).corr(method="spearman").to_numpy(dtype=np.float64)
            R_base = self.regularize(spearman_to_gaussian_corr(R_half))
        else:
            sub_idx = np.arange(n) if n <= 120 else rng.choice(n, size=120, replace=False)
            Z_val = Z_train[sub_idx]
            R_base = self.R_g_psd_

        obs_val = np.isfinite(Z_val)
        art_mask = obs_val & (rng.random(Z_val.shape) < self.tune_mask_rate)
        if int(np.sum(art_mask)) < 20:
            return self.lambda_grid[min(2, len(self.lambda_grid) - 1)]

        Z_masked = Z_val.copy()
        Z_masked[art_mask] = np.nan

        best_lam = self.lambda_grid[0]
        best_mse = float("inf")

        for lam in self.lambda_grid:
            Sigma = (1.0 - lam) * R_base + lam * eye
            Z_hat, _ = self._conditional_infer(Z_masked, Sigma)
            mse = float(np.mean((Z_hat[art_mask] - Z_val[art_mask]) ** 2))
            if mse < best_mse:
                best_mse = mse
                best_lam = lam
        return best_lam

    def fit(self, X_train: np.ndarray) -> "NonparanormalCopulaImputer":
        self._fit_marginals(X_train)
        self.R_g_psd_ = self.regularize(spearman_to_gaussian_corr(self.R_spearman))
        Z_train = self._to_normal_scores(X_train)
        self.best_lambda_ = self._tune_shrinkage(Z_train, X_train)
        p = X_train.shape[1]
        self.Sigma_ = (1.0 - self.best_lambda_) * self.R_g_psd_ + self.best_lambda_ * np.eye(p)
        return self

    def transform(
        self, X: np.ndarray, C_lod: Optional[np.ndarray] = None
    ) -> CopulaImputeResult:
        """
        Impute missing values, compute exact conditional latent variance,
        and build Louvain community observed-only summary + coverage features.
        """
        if self.Sigma_ is None:
            raise RuntimeError("Call fit() before transform().")
        n, p = X.shape
        miss_mask = np.isnan(X)
        Z_obs = self._to_normal_scores(X)
        Z_imp, var_imp = self._conditional_infer(Z_obs, self.Sigma_)

        # Map imputed latent values back to feature scale; keep observed values exact
        X_rec = self._from_normal_scores(Z_imp)
        X_imp = np.where(miss_mask, X_rec, X)

        # Build Louvain community summary features
        communities = self.louvain_info["communities"]
        K = len(communities)
        Z_std_obs = (X - self.col_means_) / self.col_stds_
        Z_std_imp = (X_imp - self.col_means_) / self.col_stds_

        comm_feats = np.zeros((n, 2 * K + 3), dtype=np.float64)
        comm_names: List[str] = []

        for k, comm in enumerate(communities):
            idx = np.asarray(comm["indices"], dtype=int)
            cid = comm["community_id"]
            comm_names.extend([f"{cid}_obs_mean", f"{cid}_coverage"])
            obs_block = ~miss_mask[:, idx]
            cov = obs_block.mean(axis=1)
            comm_feats[:, 2 * k + 1] = cov

            # Observed-only standardized mean; fall back to Copula-imputed mean if 0 observed in community
            obs_vals = np.where(obs_block, Z_std_obs[:, idx], 0.0)
            obs_cnt = obs_block.sum(axis=1)
            imp_mean = Z_std_imp[:, idx].mean(axis=1)
            obs_mean = np.where(obs_cnt > 0, obs_vals.sum(axis=1) / np.maximum(obs_cnt, 1), imp_mean)
            comm_feats[:, 2 * k] = obs_mean

        # Global missingness & uncertainty diagnostics
        miss_rate = miss_mask.mean(axis=1)
        mean_var = var_imp.mean(axis=1)
        if C_lod is not None:
            obs_and_lod = (~miss_mask) & C_lod
            obs_cnt_all = np.maximum((~miss_mask).sum(axis=1), 1)
            lod_rate = obs_and_lod.sum(axis=1) / obs_cnt_all
        else:
            lod_rate = np.zeros(n, dtype=np.float64)

        comm_feats[:, 2 * K] = miss_rate
        comm_feats[:, 2 * K + 1] = mean_var
        comm_feats[:, 2 * K + 2] = lod_rate
        comm_names.extend(["global_miss_rate", "global_mean_imp_var", "global_obs_lod_rate"])

        return CopulaImputeResult(
            X_imp=X_imp,
            Z_imp=Z_imp,
            var_imp=var_imp,
            comm_features=comm_feats,
            comm_feature_names=comm_names,
        )
