"""Fold-trained multitask models for TriModal-BrewGuard Lite.

Clean and masked-view backbones use only outer training beers. Fold-trained
44-marker SVRs and six rubric-specific trees join the six original sensory
members. Each target has a grouped-OOF convex blend. A separate operating
faults head preserves the deployed triage score independently of ranking.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, ndtr, softmax
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import LogisticRegression, Ridge, RidgeCV
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from shared.contract_config import (
    COARSE_MAP_Q2_22,
    CORE_40,
    DEFECT_5_SENSORY,
    GLOBAL_SEED,
    RUBRIC_BLOCKS,
    RUBRIC_PARENT_CHILD,
    SENS_50,
)
from shared.data_loader import (FoldPreprocessor, apply_mask, generate_mcar_mask,
                                compute_fold_spearman_matrix, compute_louvain_from_matrix)
from q2.sensory_specialists import EXPERTS, SensorySpecialists
from q2.copula_imputer import CopulaImputeResult, NonparanormalCopulaImputer
from q2.optional_residual_mae import CopulaResidualMAEImputer, PureTabularMAEImputer


def _safe_log_probs(P: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    P_clip = np.clip(P, eps, 1.0 - eps)
    P_clip = P_clip / P_clip.sum(axis=1, keepdims=True)
    return np.log(P_clip)


def _fit_temperature(logits: np.ndarray, y_idx: np.ndarray) -> float:
    """Fit scalar temperature T > 0 on OOF logits to minimize NLL."""
    def nll(log_t: np.ndarray) -> float:
        t = float(np.exp(log_t[0]))
        probs = softmax(logits / t, axis=1)
        p_true = np.clip(probs[np.arange(len(y_idx)), y_idx], 1e-12, 1.0)
        return float(-np.mean(np.log(p_true))) + 1e-3 * float(log_t[0] ** 2)

    res = minimize(nll, x0=np.array([0.0]), bounds=[(-1.5, 2.0)], method="L-BFGS-B")
    return float(np.exp(res.x[0])) if res.success else 1.0


def _routing_weight(miss_rate: np.ndarray) -> np.ndarray:
    """Smooth routing weight beta(m) in [0, 0.85]: 0 at m~0, rising smoothly to 0.85 at m=0.7."""
    m = np.asarray(miss_rate, dtype=np.float64)
    return np.clip((m - 0.02) / 0.68 * 0.85, 0.0, 0.85)


class HierarchicalStyleClassifier:
    """
    Task 1: 7 Coarse -> 22 Fine Hierarchical Style Classifier with Temperature Scaling.
    """

    def __init__(
        self,
        fine_classes: Sequence[str],
        coarse_classes: Sequence[str],
        fine_to_coarse: Dict[str, str] = COARSE_MAP_Q2_22,
        random_state: int = GLOBAL_SEED,
        hierarchical: bool = True,
        reg_c: float = 0.25,
        n_estimators: int = 180,
        augmented: bool = False,
        chem_cols=None,
        rank_width: int = 0,
    ):
        self.fine_classes = list(fine_classes)
        self.coarse_classes = list(coarse_classes)
        self.fine_to_coarse = dict(fine_to_coarse)
        self.random_state = int(random_state)
        self.rank_width = rank_width
        self.chem_cols = chem_cols
        self.augmented = augmented
        self.hierarchical = bool(hierarchical)
        self.reg_c = float(reg_c)
        self.n_estimators = int(n_estimators)

        self.fine_to_idx = {c: i for i, c in enumerate(self.fine_classes)}
        self.coarse_to_idx = {c: i for i, c in enumerate(self.coarse_classes)}
        self.fine_parent_idx = np.array(
            [self.coarse_to_idx[self.fine_to_coarse[f]] for f in self.fine_classes], dtype=int
        )

        self.coarse_lr_: Optional[LogisticRegression] = None
        self.coarse_et_: Optional[ExtraTreesClassifier] = None
        self.fine_lr_: Optional[LogisticRegression] = None
        self.fine_et_: Optional[ExtraTreesClassifier] = None
        self.temperature_: float = 1.0

    def _encode(self, y_fine: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        yf = np.array([self.fine_to_idx[s] for s in y_fine], dtype=int)
        yc = np.array([self.coarse_to_idx[self.fine_to_coarse[s]] for s in y_fine], dtype=int)
        return yc, yf

    @staticmethod
    def _align_proba(model, X: np.ndarray, n_classes: int) -> np.ndarray:
        raw = model.predict_proba(X)
        out = np.full((X.shape[0], n_classes), 1e-6, dtype=np.float64)
        for col_i, cls_idx in enumerate(model.classes_):
            out[:, int(cls_idx)] = raw[:, col_i]
        out /= out.sum(axis=1, keepdims=True)
        return out

    def fit(self, X: np.ndarray, y_fine: np.ndarray) -> "HierarchicalStyleClassifier":
        yc, yf = self._encode(y_fine)
        self.specialist_ = None
        if self.rank_width and self.hierarchical:
            from q2.style_specialist import StyleSpecialist
            self.specialist_ = StyleSpecialist(len(self.fine_classes), self.fine_parent_idx,
                self.rank_width, self.random_state, self.augmented, self.chem_cols).fit(X,yc,yf)
        self.fine_lr_ = LogisticRegression(
            C=self.reg_c, max_iter=1000, random_state=self.random_state
        ).fit(X, yf)

        self.fine_et_ = ExtraTreesClassifier(
            n_estimators=self.n_estimators,
            max_features=0.25,
            min_samples_leaf=2,
            n_jobs=1,
            random_state=self.random_state,
        ).fit(X, yf)

        if self.hierarchical:
            self.coarse_lr_ = LogisticRegression(
                C=self.reg_c * 1.4, max_iter=1000, random_state=self.random_state
            ).fit(X, yc)

            self.coarse_et_ = ExtraTreesClassifier(
                n_estimators=max(60, int(self.n_estimators * 0.85)),
                max_features=0.25,
                min_samples_leaf=2,
                n_jobs=1,
                random_state=self.random_state,
            ).fit(X, yc)
        return self

    def _raw_fine_probs(self, X: np.ndarray, rate=None, observed=None) -> Tuple[np.ndarray, np.ndarray]:
        n_fine = len(self.fine_classes)
        n_coarse = len(self.coarse_classes)
        extra = self.specialist_.predict(X,rate,observed) if self.specialist_ is not None else None
        p_fine_lr = self._align_proba(self.fine_lr_, X, n_fine)
        p_fine_et = self._align_proba(self.fine_et_, X, n_fine)
        p_fine_direct = 0.65 * p_fine_lr + 0.35 * p_fine_et

        if extra is not None:
            p_fine_direct = 0.68*p_fine_direct + 0.32*extra

        if not self.hierarchical:
            p_coarse = np.zeros((X.shape[0], n_coarse), dtype=np.float64)
            for f_i, c_i in enumerate(self.fine_parent_idx):
                p_coarse[:, c_i] += p_fine_direct[:, f_i]
            return p_coarse, p_fine_direct

        p_coarse_lr = self._align_proba(self.coarse_lr_, X, n_coarse)
        p_coarse_et = self._align_proba(self.coarse_et_, X, n_coarse)
        p_coarse = 0.65 * p_coarse_lr + 0.35 * p_coarse_et

        p_hier = np.zeros_like(p_fine_direct)
        for c_i in range(n_coarse):
            members = np.where(self.fine_parent_idx == c_i)[0]
            sub = p_fine_direct[:, members]
            sub_sum = np.maximum(sub.sum(axis=1, keepdims=True), 1e-12)
            p_hier[:, members] = p_coarse[:, [c_i]] * (sub / sub_sum)

        p_fine = 0.60 * p_hier + 0.40 * p_fine_direct
        p_fine = np.clip(p_fine, 1e-6, 1.0)
        p_fine /= p_fine.sum(axis=1, keepdims=True)
        return p_coarse, p_fine

    def predict_proba(self, X: np.ndarray, rate=None, observed=None) -> Tuple[np.ndarray, np.ndarray]:
        p_coarse, p_fine_raw = self._raw_fine_probs(X,rate,observed)
        logits = _safe_log_probs(p_fine_raw)
        p_fine = softmax(logits / self.temperature_, axis=1)
        p_coarse_cal = np.zeros_like(p_coarse)
        for f_i, c_i in enumerate(self.fine_parent_idx):
            p_coarse_cal[:, c_i] += p_fine[:, f_i]
        return p_coarse_cal, p_fine


class RubricCrossOutputCorrector:
    """
    Modality 3: 3.xlsx 6->24 Parent-Child Gating & 6-Semantic-Block Closed-Form OOF Ridge Correction.
    Strictly fitted on inner OOF predictions with GCV-validated damping.
    """

    def __init__(
        self,
        sens_cols: Sequence[str] = SENS_50,
        alphas: Sequence[float] = (50.0, 150.0, 400.0, 1000.0, 2500.0),
    ):
        self.sens_cols = list(sens_cols)
        self.col_to_idx = {c: i for i, c in enumerate(self.sens_cols)}
        self.alphas = tuple(float(a) for a in alphas)
        self.block_models_: Dict[str, Tuple[List[int], RidgeCV, float]] = {}

    def _build_block_design(self, Y_hat: np.ndarray, block_name: str, block_idx: List[int]) -> np.ndarray:
        extras = [Y_hat[:, block_idx]]
        if block_name in ("malt_10", "hops_10", "esters_10"):
            for parent_col, child_cols in RUBRIC_PARENT_CHILD.items():
                if parent_col in RUBRIC_BLOCKS[block_name]:
                    p_idx = self.col_to_idx[parent_col]
                    gate = expit(2.0 * Y_hat[:, [p_idx]])
                    c_idxs = [self.col_to_idx[c] for c in child_cols]
                    extras.append(gate * Y_hat[:, c_idxs])
        return np.hstack(extras)

    def fit(self, Y_oof_pred: np.ndarray, Y_true: np.ndarray, *, blocks=None) -> "RubricCrossOutputCorrector":
        E_oof = Y_true - Y_oof_pred
        self.block_models_ = {}
        for bname, cols in RUBRIC_BLOCKS.items():
            if blocks is not None and bname not in blocks:
                continue
            b_idx = [self.col_to_idx[c] for c in cols]
            D = self._build_block_design(Y_oof_pred, bname, b_idx)
            E_b = E_oof[:, b_idx]
            model = RidgeCV(alphas=self.alphas, store_cv_results=True).fit(D, E_b)
            base_mse = float(np.mean(E_b ** 2))
            best_a_idx = int(np.argmin(np.mean(model.cv_results_, axis=(0, 1))))
            gcv_mse = float(np.mean(model.cv_results_[:, :, best_a_idx]))
            if gcv_mse < 0.995 * base_mse:
                eta = min(0.85, max(0.25, (base_mse - gcv_mse) / (base_mse * 0.08 + 1e-8)))
            else:
                eta = 0.0
            self.block_models_[bname] = (b_idx, model, float(eta))
        return self

    def transform(self, Y_pred: np.ndarray) -> np.ndarray:
        Y_corr = np.array(Y_pred, dtype=np.float64, copy=True)
        for bname, (b_idx, model, eta) in self.block_models_.items():
            if eta <= 0.0:
                continue
            D = self._build_block_design(Y_pred, bname, b_idx)
            Y_corr[:, b_idx] += eta * model.predict(D)
        return Y_corr


class SensoryMultiOutputEngine:
    """
    Task 2: Low-Variance 50-dim Multi-Output Sensory Predictor.
    Combines RidgeCV + RBF KernelRidge + low-subsampling ExtraTrees + 5D PCA Latent predictor.
    Supports fixed-alpha mode for multi-copy augmented training (eliminating duplicate-row GCV under-regularization).
    """

    def __init__(
        self,
        n_chem: int = 231,
        random_state: int = GLOBAL_SEED,
        rank_width: int = 0,
        chem_cols=None,
        use_rank_experts: bool = False,
        fixed_ridge_alpha: Optional[float] = None,
        krr_alpha: float = 1.2,
        n_estimators: int = 160,
    ):
        self.n_chem = int(n_chem)
        self.random_state = int(random_state)
        self.rank_width = rank_width
        self.chem_cols = chem_cols
        self.use_rank_experts = use_rank_experts
        self.fixed_ridge_alpha = fixed_ridge_alpha
        self.krr_alpha = float(krr_alpha)
        self.n_estimators = int(n_estimators)

        self.ridge_ = None
        self.krr_: Optional[KernelRidge] = None
        self.et_: Optional[ExtraTreesRegressor] = None
        self.pca_: Optional[PCA] = None
        self.latent_ridge_ = None
        self.best_alpha_: float = 100.0
        self.W_sens_: Optional[np.ndarray] = None  # shape (50, 231), rows sum to 1

    def fit(self, X: np.ndarray, Y: np.ndarray) -> "SensoryMultiOutputEngine":
        self.base_width_ = X.shape[1] - self.rank_width
        if self.use_rank_experts:
            self.specialists_ = SensorySpecialists(self.chem_cols, self.n_estimators, self.random_state,
                                                  2 if self.fixed_ridge_alpha is not None else 1).fit(X, Y)
            rank = X[:, -self.rank_width:]
            self.rank_mean_ = Y.mean(axis=0)
            self.rank_kernel_ = KernelRidge(kernel="cosine", alpha=self.krr_alpha).fit(rank, Y - self.rank_mean_)
            self.dual_ridge_ = Ridge(alpha=2 * len(X)).fit(X, Y)
        X = X[:, :self.base_width_]
        if self.fixed_ridge_alpha is None:
            self.ridge_ = RidgeCV(alphas=np.logspace(1.0, 4.0, 16)).fit(X, Y)
            self.best_alpha_ = float(self.ridge_.alpha_)
        else:
            self.best_alpha_ = float(self.fixed_ridge_alpha)
            self.ridge_ = Ridge(alpha=self.best_alpha_).fit(X, Y)

        X_chem = X[:, : self.n_chem]
        gamma = 1.0 / (2.0 * self.n_chem)
        self.krr_ = KernelRidge(alpha=self.krr_alpha, kernel="rbf", gamma=gamma).fit(X_chem, Y)

        self.et_ = ExtraTreesRegressor(
            n_estimators=self.n_estimators,
            max_features=0.25,
            min_samples_leaf=2,
            n_jobs=1,
            random_state=self.random_state,
        ).fit(X, Y)

        n_comp = min(5, Y.shape[1], max(1, Y.shape[0] - 1))
        self.pca_ = PCA(n_components=n_comp, random_state=self.random_state)
        L_tr = self.pca_.fit_transform(Y)
        if self.fixed_ridge_alpha is None:
            self.latent_ridge_ = RidgeCV(alphas=np.logspace(1.0, 4.0, 16)).fit(X, L_tr)
        else:
            self.latent_ridge_ = Ridge(alpha=self.best_alpha_).fit(X, L_tr)

        coef_chem = np.abs(self.ridge_.coef_[:, : self.n_chem])
        ridge_norm = coef_chem / np.maximum(coef_chem.sum(axis=1, keepdims=True), 1e-12)
        et_imp = self.et_.feature_importances_[: self.n_chem]
        et_imp = et_imp / max(float(et_imp.sum()), 1e-12)
        W = 0.70 * ridge_norm + 0.30 * et_imp[None, :]
        W = np.maximum(W, 1e-8)
        self.W_sens_ = W / W.sum(axis=1, keepdims=True)
        return self

    def predict_members(self, X: np.ndarray) -> np.ndarray:
        """Return ridge, RBF, tree and latent predictions, then optional dual/rank predictions."""
        extra = ()
        if self.use_rank_experts:
            extra = (self.dual_ridge_.predict(X),
                     self.rank_mean_ + self.rank_kernel_.predict(X[:, -self.rank_width:])) + self.specialists_.predict(X)
        X = X[:, :self.base_width_]
        return np.stack((
            self.ridge_.predict(X), self.krr_.predict(X[:, :self.n_chem]),
            self.et_.predict(X), self.pca_.inverse_transform(self.latent_ridge_.predict(X))
        ) + extra, axis=-1)

    def predict(self, X: np.ndarray, miss_rate_per_sample=None) -> np.ndarray:
        return self.combine_members(self.predict_members(X), miss_rate_per_sample)

    @staticmethod
    def combine_members(members: np.ndarray, miss_rate_per_sample=None) -> np.ndarray:
        p_ridge, p_krr, p_et, p_lat = members[:, :, :4].transpose(2, 0, 1)
        if miss_rate_per_sample is None:
            return 0.35 * p_ridge + 0.25 * p_krr + 0.25 * p_et + 0.15 * p_lat

        r = np.clip(np.asarray(miss_rate_per_sample, dtype=np.float64), 0.0, 0.85)[:, None]
        w_et = np.clip(0.26 - 0.14 * r, 0.12, 0.26)
        w_lat = np.clip(0.14 + 0.08 * r, 0.14, 0.22)
        w_krr = np.full_like(r, 0.25)
        w_ridge = 1.0 - (w_et + w_lat + w_krr)
        return w_ridge * p_ridge + w_krr * p_krr + w_et * p_et + w_lat * p_lat


def _fit_sensory_weights(members: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Fit one shrunken simplex per target on OOF errors; mix smooth MAE into the Core-40 loss."""
    prior = np.array([0.35, 0.25, 0.25, 0.15])
    if members.shape[-1] >= 6:
        prior = np.r_[0.85 * prior, 0.10, 0.05]
    n_extra = members.shape[-1] - len(prior)
    if n_extra:
        prior = np.r_[.82 * prior, np.full(n_extra, .18/n_extra)]
    weights = []
    for j in range(targets.shape[1]):
        errors = members[:, j] - targets[:, j, None]
        gram = errors.T @ errors / len(errors)
        penalty = 0.05 * max(1e-6, np.mean(np.diag(gram)))
        # Combine MSE with a differentiable absolute-error term in the same units.
        ref=max(np.sqrt(np.mean(np.diag(gram))),1e-4)
        smooth=.12*ref
        share=.5 if targets.shape[1]==len(SENS_50) and SENS_50[j] in CORE_40 else 0.
        def loss(w):
            e=errors@w; h=np.sqrt(e*e+smooth*smooth)
            return (1-share)*w@gram@w+share*ref*h.mean()+penalty*np.sum((w-prior)**2)
        def gradient(w):
            e=errors@w
            return 2*(1-share)*(gram@w)+share*ref*(errors.T@(e/np.sqrt(e*e+smooth*smooth)))/len(e)+2*penalty*(w-prior)
        res = minimize(loss, prior,
            jac=gradient,
            method="SLSQP", bounds=[(0, 1)] * len(prior),
            constraints=[dict(type="eq", fun=lambda w: w.sum() - 1)],
            options={"ftol": 1e-9},
        )
        weights.append(res.x if res.success else prior)
    return np.stack(weights)


class DefectRiskBaseModels:
    """
    Task 3 Base Models: 5 calibrated single-defect risk estimators
    for ['dms', 'diacetyl', 'X4vg', 't2n', 'stale_hops'].

    Uses low-variance strong-L2 LogisticRegression (C=0.08) across all 231 standardized
    chemical features blended with analytical continuous-to-exceedance probability
    Phi((y_hat_k - tau) / sigma_k) from Task 2's continuous sensory predictions.
    """

    def __init__(self, n_chem: int = 231, tau: float = 1.0, random_state: int = GLOBAL_SEED):
        self.n_chem = int(n_chem)
        self.tau = float(tau)
        self.random_state = int(random_state)

        self.lr_models_: List[Optional[LogisticRegression]] = []
        self.sens_sigma_: np.ndarray = np.full(5, 0.5, dtype=np.float64)
        self.priors_: List[float] = []
        self.w_defect_: Optional[np.ndarray] = None  # shape (231,), sums to 1

    def fit(
        self,
        X: np.ndarray,
        Y_def5: np.ndarray,
        Y_sens_def_true: np.ndarray,
        Y_sens_def_hat: Optional[np.ndarray] = None,
    ) -> "DefectRiskBaseModels":
        self.lr_models_ = []
        self.priors_ = []
        self.sens_sigma_ = np.full(Y_def5.shape[1], 0.5, dtype=np.float64)
        imp_accum = np.zeros(self.n_chem, dtype=np.float64)

        X_chem = X[:, : self.n_chem]
        for k in range(Y_def5.shape[1]):
            yk = Y_def5[:, k].astype(int)
            prior = float(np.clip(np.mean(yk), 1e-4, 1.0 - 1e-4))
            self.priors_.append(prior)

            if Y_sens_def_hat is not None:
                resid = Y_sens_def_true[:, k] - Y_sens_def_hat[:, k]
                self.sens_sigma_[k] = max(0.20, float(np.sqrt(np.mean(resid ** 2))))
            else:
                self.sens_sigma_[k] = max(0.25, float(np.std(Y_sens_def_true[:, k])))

            if len(np.unique(yk)) < 2 or int(np.sum(yk)) < 2:
                self.lr_models_.append(None)
                continue

            lr = LogisticRegression(C=0.08, max_iter=1000, random_state=self.random_state + k).fit(X_chem, yk)
            self.lr_models_.append(lr)
            imp_accum += np.abs(lr.coef_[0])

        if float(imp_accum.sum()) > 1e-12:
            self.w_defect_ = imp_accum / imp_accum.sum()
        else:
            self.w_defect_ = np.full(self.n_chem, 1.0 / self.n_chem, dtype=np.float64)
        return self

    def predict_proba(
        self, X: np.ndarray, Y_sens_def_hat: Optional[np.ndarray] = None, *, sigma=None
    ) -> np.ndarray:
        n = X.shape[0]
        K = len(self.priors_)
        P = np.zeros((n, K), dtype=np.float64)
        X_chem = X[:, : self.n_chem]
        for k in range(K):
            lr = self.lr_models_[k]
            p_chem = lr.predict_proba(X_chem)[:, 1] if lr is not None else np.full(n, self.priors_[k])
            if Y_sens_def_hat is not None:
                p_cont = ndtr((Y_sens_def_hat[:, k] - self.tau) / (self.sens_sigma_[k] if sigma is None else sigma[k]))
                P[:, k] = 0.50 * p_chem + 0.50 * p_cont
            else:
                P[:, k] = p_chem
        return np.clip(P, 1e-6, 1.0 - 1e-6)


class DefectProbabilityCalibration:
    """Shrink five OOF logistic calibrations toward the original probabilities."""

    @staticmethod
    def design(p, y, k):
        return np.column_stack([np.log(p[:, k] / (1 - p[:, k])), y[:, k]])

    def fit(self, buckets, targets, ids, def_idx):
        self.models = []
        for k in range(len(def_idx)):
            x = np.vstack([
                self.design(b["p_def5"][ids], b["y_sens_pred_raw"][ids][:, def_idx], k)
                for b in buckets.values()
            ])
            y = np.tile(targets[ids, k], len(buckets))
            scaler = StandardScaler().fit(x)
            model = (LogisticRegression(C=0.03, max_iter=1000).fit(scaler.transform(x), y)
                     if len(np.unique(y)) > 1 else None)
            self.models.append((scaler, model))
        return self

    def transform(self, p, y):
        out = p.copy()
        for k, (scaler, model) in enumerate(self.models):
            if model is not None:
                x = scaler.transform(self.design(p, y, k))
                out[:, k] = 0.5 * p[:, k] + 0.5 * model.predict_proba(x)[:, 1]
        return out


@dataclass
class FoldModelBundle:
    preprocessor: FoldPreprocessor
    imputer: Optional[NonparanormalCopulaImputer]
    comm_scaler: Optional[StandardScaler]
    style_clean: HierarchicalStyleClassifier
    style_aug: Optional[HierarchicalStyleClassifier]
    sensory_clean: SensoryMultiOutputEngine
    sensory_aug: Optional[SensoryMultiOutputEngine]
    rubric_corrector: Optional[RubricCrossOutputCorrector]
    defect_models: DefectRiskBaseModels
    W_sens: np.ndarray          # (50, 231)
    w_defect: np.ndarray        # (231,)
    inner_oof_by_rate: Dict[float, Dict]
    risk_calibration: Optional[DefectProbabilityCalibration]
    blend_weights: Optional[np.ndarray]
    operating_corrector: Optional[RubricCrossOutputCorrector]
    operating_sigma: Optional[np.ndarray]
    mode: str                   # "B0", "A1", "Full", "A3"


def _featurize(
    X_raw_masked: np.ndarray,
    fp: FoldPreprocessor,
    imputer: Optional[NonparanormalCopulaImputer],
    comm_scaler: Optional[StandardScaler],
    use_comm_features: bool,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return standardized feature matrix, var_imp (n, 231), and per-sample miss_rate (n,)."""
    X_t = fp.transform(X_raw_masked)
    miss_mask = np.isnan(X_t)
    miss_rate = miss_mask.mean(axis=1)

    if imputer is None:
        X_imp = fp.median_impute(X_t)
        Z_std = fp.standardize(X_imp)
        var_imp = miss_mask.astype(np.float64)
        return Z_std, var_imp, miss_rate

    res: CopulaImputeResult = imputer.transform(X_t, C_lod=fp.detect_lod_mask(X_raw_masked))
    Z_std = fp.standardize(res.X_imp)
    if use_comm_features:
        cf = comm_scaler.transform(res.comm_features) if comm_scaler is not None else res.comm_features
        # Mild down-weight on summary features so 231 chemical features remain primary
        X_feat = np.hstack([Z_std, 0.5 * cf])
        if not isinstance(imputer, PureTabularMAEImputer):
            X_feat = np.column_stack((X_feat, res.Z_imp))
    else:
        X_feat = Z_std
    return X_feat, res.var_imp, miss_rate


def _build_missing_views(
    X_raw_tr: np.ndarray,
    M_orig_tr: np.ndarray,
    fp: FoldPreprocessor,
    imputer: Optional[NonparanormalCopulaImputer],
    comm_scaler: Optional[StandardScaler],
    aug_rates: Sequence[float],
    use_comm_features: bool,
    seed_offset: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build multi-rate augmented views strictly from training rows."""
    feats, miss_rates, src_rows = [], [], []
    n = X_raw_tr.shape[0]
    for r_i, rate in enumerate(aug_rates):
        if rate <= 0.0:
            X_m = X_raw_tr
        else:
            m = generate_mcar_mask(M_orig_tr, rate=rate, repeat_idx=0, extra_seed_offset=seed_offset + r_i * 19)
            X_m = apply_mask(X_raw_tr, m)
        Xf, _, mr = _featurize(X_m, fp, imputer, comm_scaler, use_comm_features)
        feats.append(Xf)
        miss_rates.append(mr)
        src_rows.append(np.arange(n, dtype=int))
    return np.vstack(feats), np.concatenate(miss_rates), np.concatenate(src_rows)


def _predict_dual_regime(
    style_clean: HierarchicalStyleClassifier,
    style_aug: Optional[HierarchicalStyleClassifier],
    sensory_clean: SensoryMultiOutputEngine,
    sensory_aug: Optional[SensoryMultiOutputEngine],
    X_feat: np.ndarray,
    miss_rate: np.ndarray,
    observed=None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Route predictions smoothly between clean and missing-augmented backbones using sample miss_rate."""
    pc_c, pf_c = style_clean.predict_proba(X_feat,miss_rate,observed)
    members_c = sensory_clean.predict_members(X_feat)
    ys_c = sensory_clean.combine_members(members_c, miss_rate)

    if style_aug is None or sensory_aug is None:
        return pc_c, pf_c, ys_c, members_c

    pc_a, pf_a = style_aug.predict_proba(X_feat,miss_rate,observed)
    members_a = sensory_aug.predict_members(X_feat)
    ys_a = sensory_aug.combine_members(members_a, miss_rate)
    beta = _routing_weight(miss_rate)[:, None]

    # Blend in log-probability space for sharp, well-calibrated probabilities
    pf_blend = softmax(
        (1.0 - beta) * _safe_log_probs(pf_c) + beta * _safe_log_probs(pf_a), axis=1
    )
    pc_blend = np.zeros_like(pc_c)
    for f_i, c_i in enumerate(style_clean.fine_parent_idx):
        pc_blend[:, c_i] += pf_blend[:, f_i]

    ys_blend = (1.0 - beta) * ys_c + beta * ys_a
    return pc_blend, pf_blend, ys_blend, (1 - beta[:, :, None]) * members_c + beta[:, :, None] * members_a


def fit_fold_pipeline(
    X_raw_tr: np.ndarray,
    M_orig_tr: np.ndarray,
    Y_sens_tr: np.ndarray,
    y_fine_tr: np.ndarray,
    Y_def5_tr: np.ndarray,
    chem_cols: List[str],
    fine_classes: List[str],
    coarse_classes: List[str],
    R_spearman: np.ndarray,
    louvain_info: Dict,
    mode: str = "Full",
    eval_rates: Sequence[float] = (0.0, 0.3, 0.5, 0.7),
    seed: int = GLOBAL_SEED,
    build_inner_oof: bool = True,
    spectral: bool = False,
) -> FoldModelBundle:
    """
    Strictly fold-internal training of TriModal-BrewGuard Lite or ablations:
      - "B0":          Median imputation, no augmentation, non-hierarchical style, no rubric
      - "Tabular_MAE": Pure PyTorch Masked Autoencoder (no 2.csv prior) + multi-rate augmentation
      - "A1":          Nonparanormal Copula (2.csv) + 9-community features + multi-rate augmentation + hierarchical style
      - "Full":        A1 + Modality 3 3.xlsx rubric OOF Ridge gating + full inner OOF for Noisy-OR/EB/Conformal
      - "A3":          Full with strictly fold-internal recomputed R_spearman & Louvain graph (zero-leakage control)
      - "Full_ResMAE": Full with Copula + 1-layer PyTorch Residual Bottleneck MAE imputer
    """
    use_copula_prior = mode in ("A1", "Full", "A3", "Full_ResMAE")
    use_imputer = mode in ("A1", "Full", "A3", "Full_ResMAE", "Tabular_MAE")
    use_aug = mode in ("A1", "Full", "A3", "Full_ResMAE", "Tabular_MAE")
    use_rubric = mode in ("Full", "A3", "Full_ResMAE")
    use_hier = mode in ("A1", "Full", "A3", "Full_ResMAE")
    aug_rates = (0.30, 0.60)
    def5_idx = [SENS_50.index(c) for c in DEFECT_5_SENSORY]

    rank_width = len(chem_cols) if use_copula_prior else 0

    # 1. Outer-fold preprocessor, imputer, and community feature scaler
    fp = FoldPreprocessor(chem_cols).fit(X_raw_tr)
    X_tr_t = fp.transform(X_raw_tr)
    imputer = None
    comm_scaler: Optional[StandardScaler] = None
    if use_imputer:
        if mode == "Full_ResMAE":
            imputer = CopulaResidualMAEImputer(
                R_spearman=R_spearman,
                louvain_info=louvain_info,
                random_state=seed,
            ).fit_raw(X_raw_tr,chem_cols)
        elif mode == "Tabular_MAE":
            imputer = PureTabularMAEImputer(
                louvain_info=louvain_info,
                random_state=seed,
            ).fit_raw(X_raw_tr,chem_cols)
        else:
            imputer = NonparanormalCopulaImputer(
                R_spearman=R_spearman,
                louvain_info=louvain_info,
                recompute_r_in_tune=True,
                random_state=seed,
            )
            imputer.spectral=spectral
            imputer.fit(X_tr_t)
        # Fit StandardScaler on community features spanning 0% and 50% missingness
        res0 = imputer.transform(X_tr_t, C_lod=fp.detect_lod_mask(X_raw_tr))
        m50_sc = generate_mcar_mask(M_orig_tr, rate=0.5, repeat_idx=0, extra_seed_offset=seed + 11)
        res50 = imputer.transform(fp.transform(apply_mask(X_raw_tr, m50_sc)), C_lod=fp.detect_lod_mask(apply_mask(X_raw_tr, m50_sc)))
        comm_scaler = StandardScaler().fit(np.vstack([res0.comm_features, res50.comm_features]))
    use_copula = use_imputer

    # 2. Inner 5-fold CV strictly inside training 200 samples
    n_tr = X_raw_tr.shape[0]
    inner_oof_by_rate: Dict[float, Dict] = {}

    if build_inner_oof:
        y_coarse_tr = np.array([COARSE_MAP_Q2_22[s] for s in y_fine_tr], dtype=object)
        inner_skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed + 77)

        for r in eval_rates:
            inner_oof_by_rate[r] = {
                "y_sens_true": Y_sens_tr.copy(),
                "y_sens_pred_raw": np.zeros_like(Y_sens_tr),
                "y_sens_pred": np.zeros_like(Y_sens_tr),
                "y_fine_true": y_fine_tr.copy(),
                "members": np.zeros((n_tr, Y_sens_tr.shape[1], 6 + len(EXPERTS) if rank_width else 4)),
                "p_fine_raw": np.zeros((n_tr, len(fine_classes)), dtype=np.float64),
                "p_fine": np.zeros((n_tr, len(fine_classes)), dtype=np.float64),
                "y_def5_true": Y_def5_tr.copy(),
                "p_def5": np.zeros((n_tr, len(DEFECT_5_SENSORY)), dtype=np.float64),
                "var_imp": np.zeros((n_tr, len(chem_cols)), dtype=np.float64),
                "x_risk": np.zeros((n_tr,len(chem_cols))),
                "p_coarse": np.zeros((n_tr,len(coarse_classes))),
                "miss_mask": np.zeros((n_tr, len(chem_cols)), dtype=bool),
            }

        for infold_i, (itr, iva) in enumerate(inner_skf.split(np.zeros(n_tr), y_coarse_tr)):
            fp_in = FoldPreprocessor(chem_cols).fit(X_raw_tr[itr])
            imp_in: Optional[NonparanormalCopulaImputer] = None
            sc_in: Optional[StandardScaler] = None
            if use_copula:
                # Outer-test isolation also holds at every OOF boundary. In A3,
                # neither a validation beer nor its ranks enter the inner graph.
                inner_R,inner_graph=R_spearman,louvain_info
                if use_copula:
                    inner_R=compute_fold_spearman_matrix(X_raw_tr[itr])
                    inner_graph=compute_louvain_from_matrix(inner_R,chem_cols,threshold=.40,seed=seed+infold_i)
                if mode == "Full_ResMAE":
                    imp_in = CopulaResidualMAEImputer(
                        R_spearman=inner_R,
                        louvain_info=inner_graph,
                        random_state=seed + infold_i,
                    ).fit_raw(X_raw_tr[itr],chem_cols)
                elif mode == "Tabular_MAE":
                    imp_in = PureTabularMAEImputer(
                        louvain_info=inner_graph,
                        random_state=seed + infold_i,
                    ).fit_raw(X_raw_tr[itr],chem_cols)
                else:
                    imp_in = NonparanormalCopulaImputer(
                        R_spearman=inner_R,
                        louvain_info=inner_graph,
                        recompute_r_in_tune=True,
                        random_state=seed + infold_i,
                    )
                    imp_in.spectral=spectral
                    imp_in.fit(fp_in.transform(X_raw_tr[itr]))
                r0_in = imp_in.transform(fp_in.transform(X_raw_tr[itr]), C_lod=fp_in.detect_lod_mask(X_raw_tr[itr]))
                m50_in = generate_mcar_mask(M_orig_tr[itr], rate=0.5, repeat_idx=0, extra_seed_offset=seed + 23 + infold_i)
                r50_in = imp_in.transform(fp_in.transform(apply_mask(X_raw_tr[itr], m50_in)), C_lod=fp_in.detect_lod_mask(apply_mask(X_raw_tr[itr], m50_in)))
                sc_in = StandardScaler().fit(np.vstack([r0_in.comm_features, r50_in.comm_features]))

            # Clean inner backbone (unique itr beers; lighter n_estimators=80 for fast OOF)
            X_in_clean, _, mr_in_clean = _featurize(X_raw_tr[itr], fp_in, imp_in, sc_in, use_copula)
            sm_in_c = HierarchicalStyleClassifier(
                fine_classes, coarse_classes, chem_cols=chem_cols, rank_width=rank_width, random_state=seed + infold_i,
                hierarchical=use_hier, reg_c=0.25, n_estimators=80
            ).fit(X_in_clean, y_fine_tr[itr])
            sens_in_c = SensoryMultiOutputEngine(
                chem_cols=chem_cols, use_rank_experts=build_inner_oof and use_copula_prior,
                rank_width=rank_width, n_chem=len(chem_cols), random_state=seed + infold_i, n_estimators=80
            ).fit(X_in_clean, Y_sens_tr[itr])

            # Augmented inner backbone (30% + 60% views, scaled alpha to avoid duplicate GCV)
            sm_in_a = None
            sens_in_a = None
            if use_aug:
                X_in_aug, _, src_in = _build_missing_views(
                    X_raw_tr[itr], M_orig_tr[itr], fp_in, imp_in, sc_in,
                    aug_rates=aug_rates, use_comm_features=use_copula, seed_offset=seed + 500 + infold_i * 31
                )
                n_copies = len(aug_rates)
                sm_in_a = HierarchicalStyleClassifier(
                    fine_classes, coarse_classes, chem_cols=chem_cols, rank_width=rank_width, random_state=seed + 100 + infold_i,
                    hierarchical=use_hier, augmented=True, reg_c=0.25 / n_copies, n_estimators=80
                ).fit(X_in_aug, y_fine_tr[itr][src_in])
                sens_in_a = SensoryMultiOutputEngine(
                    chem_cols=chem_cols, use_rank_experts=build_inner_oof and use_copula_prior,
                    rank_width=rank_width, n_chem=len(chem_cols),
                    random_state=seed + 100 + infold_i,
                    fixed_ridge_alpha=sens_in_c.best_alpha_ * n_copies * 1.25,
                    krr_alpha=1.2 * n_copies,
                    n_estimators=80,
                ).fit(X_in_aug, Y_sens_tr[itr][src_in])

            # Inner Defect model
            Y_in_def_hat = sens_in_c.predict(X_in_clean, mr_in_clean)[:, def5_idx]
            def_in = DefectRiskBaseModels(n_chem=len(chem_cols), random_state=seed + infold_i).fit(
                X_in_clean, Y_def5_tr[itr], Y_sens_tr[itr][:, def5_idx], Y_sens_def_hat=Y_in_def_hat
            )

            for r in eval_rates:
                if r <= 0.0:
                    m_va = M_orig_tr[iva].copy()
                    X_va_m = X_raw_tr[iva]
                else:
                    m_va = generate_mcar_mask(
                        M_orig_tr[iva], rate=r, repeat_idx=0, extra_seed_offset=seed + 9000 + infold_i * 13
                    )
                    X_va_m = apply_mask(X_raw_tr[iva], m_va)

                X_va_feat, var_va, mr_va = _featurize(X_va_m, fp_in, imp_in, sc_in, use_copula)
                pc_va, pf_va, ys_va, members = _predict_dual_regime(sm_in_c, sm_in_a, sens_in_c, sens_in_a, X_va_feat, mr_va, ~m_va)
                pd5_va = def_in.predict_proba(X_va_feat, Y_sens_def_hat=ys_va[:, def5_idx])

                bucket = inner_oof_by_rate[r]
                bucket["p_fine_raw"][iva] = pf_va
                bucket["y_sens_pred_raw"][iva] = ys_va
                bucket["p_def5"][iva] = pd5_va
                bucket["x_risk"][iva] = X_va_feat[:, -len(chem_cols):]
                bucket["p_coarse"][iva] = pc_va
                bucket["members"][iva] = members
                bucket["var_imp"][iva] = var_va
                bucket["miss_mask"][iva] = m_va

    blend_weights = None
    if build_inner_oof:
        for b in inner_oof_by_rate.values():
            b["oper_raw"] = b["y_sens_pred_raw"].copy()
        core = np.arange(len(SENS_50))
        def fit_weights(ids):
            members = np.concatenate([b["members"][ids][:, core] for b in inner_oof_by_rate.values()])
            targets = np.tile(Y_sens_tr[ids][:, core], (len(inner_oof_by_rate), 1))
            return _fit_sensory_weights(members, targets)

        blend_weights = fit_weights(np.arange(n_tr))
        # Each beer and all four masks stay together at the stacking stage.
        for it, iv in inner_skf.split(np.zeros(n_tr), y_coarse_tr):
            weights = fit_weights(it)
            for b in inner_oof_by_rate.values():
                b["y_sens_pred_raw"][np.ix_(iv, core)] = (b["members"][iv][:, core] * weights).sum(axis=2)
        for b in inner_oof_by_rate.values():
            b["sd_ens"] = b["members"][:,:,:6].std(axis=2)
            del b["members"]

    risk_calibration = None
    if build_inner_oof:
        risk_calibration = DefectProbabilityCalibration().fit(
            inner_oof_by_rate, Y_def5_tr, np.arange(n_tr), def5_idx
        )
        # Preserve the original OOF probabilities until all held-out beers are scored.
        updates = {r: b["p_def5"].copy() for r, b in inner_oof_by_rate.items()}
        for it, iv in inner_skf.split(np.zeros(n_tr), y_coarse_tr):
            model = DefectProbabilityCalibration().fit(inner_oof_by_rate, Y_def5_tr, it, def5_idx)
            for r, b in inner_oof_by_rate.items():
                updates[r][iv] = model.transform(b["p_def5"][iv], b["y_sens_pred_raw"][iv][:, def5_idx])
        for r, b in inner_oof_by_rate.items():
            b["p_def5_base"] = b["p_def5"]
            b["p_def5"] = updates[r]

    # 3. Fit Modality 3 Rubric Corrector strictly on unique 200-sample inner OOF (0% view -> zero duplicate GCV bias)
    rubric_corrector: Optional[RubricCrossOutputCorrector] = None
    if use_rubric and build_inner_oof:
        rubric_corrector = RubricCrossOutputCorrector(SENS_50).fit(
            inner_oof_by_rate[0.0]["y_sens_pred_raw"],
            inner_oof_by_rate[0.0]["y_sens_true"],
        )

    operating_corrector = None
    operating_sigma = None
    if use_rubric and build_inner_oof:
        # Reconstruct exactly the pre-expansion faults head for operational triage.
        # All six fault dimensions were outside Core-40 in the released comparator.
        operating_corrector = RubricCrossOutputCorrector(SENS_50).fit(
            inner_oof_by_rate[0.0]["oper_raw"],Y_sens_tr,blocks=("faults_6",))
        rates=[r for r in (0.,.5) if r in inner_oof_by_rate]
        err=np.vstack([Y_sens_tr[:,def5_idx] -
             operating_corrector.transform(inner_oof_by_rate[r]["oper_raw"])[:,def5_idx] for r in rates])
        operating_sigma=np.maximum(.20,np.sqrt(np.mean(err**2,axis=0)))
        for b in inner_oof_by_rate.values(): b.pop("oper_raw",None)

    # Temperature calibration & calibrated inner OOF for Conformal engine
    temp_cal = 1.0
    if build_inner_oof:
        fine_to_idx = {c: i for i, c in enumerate(fine_classes)}
        yf_tr_idx = np.array([fine_to_idx[s] for s in y_fine_tr], dtype=int)
        temp_cal = _fit_temperature(_safe_log_probs(inner_oof_by_rate[0.0]["p_fine_raw"]), yf_tr_idx)
        # Final heads fit all OOF training beers. Their calibration predictions
        # use copies fitted without the validation beer or its alternate masks.
        for it,iv in inner_skf.split(np.zeros(n_tr),y_coarse_tr):
            t_sub=_fit_temperature(_safe_log_probs(inner_oof_by_rate[0.]["p_fine_raw"][it]),yf_tr_idx[it])
            reg_sub=(RubricCrossOutputCorrector(SENS_50).fit(
                inner_oof_by_rate[0.]["y_sens_pred_raw"][it],Y_sens_tr[it]) if rubric_corrector else None)
            for r,b in inner_oof_by_rate.items():
                b["p_fine"][iv]=softmax(_safe_log_probs(b["p_fine_raw"][iv])/t_sub,axis=1)
                raw=b["y_sens_pred_raw"][iv]
                b["y_sens_pred"][iv]=reg_sub.transform(raw) if reg_sub is not None else raw
                for c,label in enumerate(coarse_classes):
                    jj=[j for j,name in enumerate(fine_classes) if COARSE_MAP_Q2_22[name]==label]
                    b["p_coarse"][iv,c]=b["p_fine"][iv][:,jj].sum(axis=1)

    # 4. Fit Final Outer-Fold Models (Clean backbone + Augmented backbone)
    X_clean_tr, _, _ = _featurize(X_raw_tr, fp, imputer, comm_scaler, use_copula)
    style_clean = HierarchicalStyleClassifier(
        fine_classes, coarse_classes, chem_cols=chem_cols, rank_width=rank_width, random_state=seed, hierarchical=use_hier, reg_c=0.25
    ).fit(X_clean_tr, y_fine_tr)
    style_clean.temperature_ = temp_cal

    sensory_clean = SensoryMultiOutputEngine(
        chem_cols=chem_cols, use_rank_experts=build_inner_oof and use_copula_prior,
        rank_width=rank_width, n_chem=len(chem_cols), random_state=seed
    ).fit(X_clean_tr, Y_sens_tr)

    style_aug = None
    sensory_aug = None
    if use_aug:
        X_aug_tr, _, src_aug = _build_missing_views(
            X_raw_tr, M_orig_tr, fp, imputer, comm_scaler,
            aug_rates=aug_rates, use_comm_features=use_copula, seed_offset=seed + 100
        )
        n_copies = len(aug_rates)
        style_aug = HierarchicalStyleClassifier(
            fine_classes, coarse_classes, chem_cols=chem_cols, rank_width=rank_width, random_state=seed + 200,
            hierarchical=use_hier, augmented=True, reg_c=0.25 / n_copies
        ).fit(X_aug_tr, y_fine_tr[src_aug])
        style_aug.temperature_ = temp_cal

        sensory_aug = SensoryMultiOutputEngine(
            chem_cols=chem_cols, use_rank_experts=build_inner_oof and use_copula_prior,
            rank_width=rank_width, n_chem=len(chem_cols),
            random_state=seed + 200,
            fixed_ridge_alpha=sensory_clean.best_alpha_ * n_copies * 1.25,
            krr_alpha=1.2 * n_copies,
        ).fit(X_aug_tr, Y_sens_tr[src_aug])

    # Fit DefectRiskBaseModels using outer clean (+ optional 50% aug) and inner OOF sensory score
    if build_inner_oof:
        Y_def_oof_hat = inner_oof_by_rate[0.0]["y_sens_pred"][:, def5_idx]
        if use_aug and 0.5 in inner_oof_by_rate:
            m50 = generate_mcar_mask(M_orig_tr, rate=0.5, repeat_idx=0, extra_seed_offset=seed + 333)
            X_m50_tr, _, _ = _featurize(apply_mask(X_raw_tr, m50), fp, imputer, comm_scaler, use_copula)
            X_def_fit = np.vstack([X_clean_tr, X_m50_tr])
            Y_def5_fit = np.vstack([Y_def5_tr, Y_def5_tr])
            Y_sens_def_true_fit = np.vstack([Y_sens_tr[:, def5_idx], Y_sens_tr[:, def5_idx]])
            Y_sdef_fit = np.vstack([Y_def_oof_hat, inner_oof_by_rate[0.5]["y_sens_pred"][:, def5_idx]])
        else:
            X_def_fit = X_clean_tr
            Y_def5_fit = Y_def5_tr
            Y_sens_def_true_fit = Y_sens_tr[:, def5_idx]
            Y_sdef_fit = Y_def_oof_hat
        defect_models = DefectRiskBaseModels(n_chem=len(chem_cols), random_state=seed).fit(
            X_def_fit, Y_def5_fit, Y_sens_def_true_fit, Y_sens_def_hat=Y_sdef_fit
        )
    else:
        defect_models = DefectRiskBaseModels(n_chem=len(chem_cols), random_state=seed).fit(
            X_clean_tr, Y_def5_tr, Y_sens_tr[:, def5_idx], Y_sens_def_hat=None
        )

    W_sens = (
        0.5 * (sensory_clean.W_sens_ + sensory_aug.W_sens_)
        if sensory_aug is not None
        else sensory_clean.W_sens_
    )
    W_sens = W_sens / W_sens.sum(axis=1, keepdims=True)

    return FoldModelBundle(
        preprocessor=fp,
        imputer=imputer,
        comm_scaler=comm_scaler,
        style_clean=style_clean,
        style_aug=style_aug,
        sensory_clean=sensory_clean,
        sensory_aug=sensory_aug,
        rubric_corrector=rubric_corrector,
        defect_models=defect_models,
        W_sens=W_sens,
        w_defect=defect_models.w_defect_,
        inner_oof_by_rate=inner_oof_by_rate,
        risk_calibration=risk_calibration,
        blend_weights=blend_weights,
        operating_corrector=operating_corrector, operating_sigma=operating_sigma,
        mode=mode,
    )


def predict_fold_bundle(
    bundle: FoldModelBundle,
    X_raw_te_masked: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Run end-to-end Tasks 1-3 inference on a (possibly masked) test set."""
    use_comm = bundle.imputer is not None
    X_feat, var_imp, miss_rate = _featurize(
        X_raw_te_masked, bundle.preprocessor, bundle.imputer, bundle.comm_scaler, use_comm
    )
    p_coarse, p_fine, y_sens_raw, members = _predict_dual_regime(
        bundle.style_clean, bundle.style_aug, bundle.sensory_clean, bundle.sensory_aug, X_feat, miss_rate, np.isfinite(X_raw_te_masked)
    )
    operating_sens = (bundle.operating_corrector.transform(y_sens_raw) if bundle.operating_corrector is not None else None)
    if bundle.blend_weights is not None:
        idx = np.arange(len(SENS_50))
        y_sens_raw[:, idx] = (members[:, idx] * bundle.blend_weights).sum(axis=2)
    if bundle.rubric_corrector is not None:
        y_sens = bundle.rubric_corrector.transform(y_sens_raw)
    else:
        y_sens = y_sens_raw

    def5_idx = [SENS_50.index(c) for c in DEFECT_5_SENSORY]
    p_def5 = bundle.defect_models.predict_proba(X_feat, Y_sens_def_hat=y_sens[:, def5_idx])
    p_def5_base = (bundle.defect_models.predict_proba(X_feat, Y_sens_def_hat=operating_sens[:,def5_idx], sigma=bundle.operating_sigma)
                   if operating_sens is not None else p_def5)
    if bundle.risk_calibration is not None:
        p_def5 = bundle.risk_calibration.transform(p_def5, y_sens_raw[:, def5_idx])
    return {
        "x_risk": X_feat[:, -len(bundle.preprocessor.chem_cols):],
        "sd_ens": members[:,:,:6].std(axis=2),
        "p_coarse": p_coarse,
        "p_fine": p_fine,
        "y_sens_raw": y_sens_raw,
        "y_sens": y_sens,
        "p_def5": p_def5,
        "p_def5_base": p_def5_base,
        "var_imp": var_imp,
        "miss_rate": miss_rate,
    }
