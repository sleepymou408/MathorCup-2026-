"""Optional Fold-local imputers and an independent, descriptive Kaggle sanity check.

Both imputers accept the NaN-preserving output of FoldPreprocessor.transform.
Only the supplied correlation prior may originate outside the training fold.
"""
from __future__ import annotations

import copy
import json
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from scipy.linalg import cho_factor, cho_solve
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits
from torch import nn
from torch.optim.adamw import adamw

from q2.copula_imputer import CopulaImputeResult, NonparanormalCopulaImputer
from shared.contract_config import DATA_DIR, GLOBAL_SEED, OUTPUT_Q2_DIR
from shared.data_loader import (
    BeerDataset, FoldPreprocessor, generate_mcar_mask, get_or_create_louvain_communities,
    get_or_create_splits, load_raw_dataset,
)


@contextmanager
def _single_thread():
    """Small CPU matrices are faster on one thread. Restore caller settings."""
    old = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with threadpool_limits(limits=1, user_api="blas"):
            yield
    finally:
        torch.set_num_threads(old)


def _matrix(X, p=None):
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2 or X.shape[1] == 0 or (p is not None and X.shape[1] != p):
        raise ValueError("Expected a two-dimensional sample-by-feature matrix of matching width.")
    if np.isinf(X).any():
        raise ValueError("Use NaN for missing values. Infinite inputs are unsupported.")
    return X


def _scale(X):
    obs = ~np.isnan(X)
    n = np.maximum(obs.sum(axis=0), 1)
    mean = np.nansum(X, axis=0) / n
    sd = np.sqrt(np.nansum((X - mean) ** 2, axis=0) / n)
    return mean, np.where(sd > 1e-8, sd, 1.0)


def _features(X, imp, var, info, mean, sd, lod):
    """Match the core imputer: use imputed means only for zero-coverage groups."""
    obs = ~np.isnan(X)
    cols, names = [], []
    z = (imp - mean) / sd
    for group in info["communities"]:
        ix, cid = group["indices"], group["community_id"]
        seen = obs[:, ix]
        count = seen.sum(axis=1)
        vals = z[:, ix]
        avg = np.where(count, np.where(seen, vals, 0).sum(axis=1) / np.maximum(count, 1),
                       vals.mean(axis=1))
        cols.extend([avg, seen.mean(axis=1)])
        names.extend([f"{cid}_obs_mean", f"{cid}_coverage"])
    lod_rate = np.zeros(len(X))
    if lod is not None:
        lod = np.asarray(lod, dtype=bool)
        if lod.shape != X.shape:
            raise ValueError("C_lod must match X.shape")
        lod_rate = (lod & obs).sum(axis=1) / np.maximum(obs.sum(axis=1), 1)
    cols.extend([(~obs).mean(axis=1), var.mean(axis=1), lod_rate])
    names.extend(["global_miss_rate", "global_mean_imp_var", "global_obs_lod_rate"])
    return np.column_stack(cols), names


def _network(p, dim):
    net = nn.Sequential(nn.Linear(2 * p, dim), nn.LayerNorm(dim), nn.SiLU(),
                        nn.Dropout(0.25), nn.Linear(dim, p))
    nn.init.zeros_(net[-1].weight)
    nn.init.zeros_(net[-1].bias)
    return net


def _base(z, missing, sigma):
    """Exact latent conditional mean. Training never needs conditional variances."""
    base = np.where(missing, 0., z)
    if sigma is not None:
        for i, mask in enumerate(missing):
            if mask.any() and not mask.all():
                o, u = np.flatnonzero(~mask), np.flatnonzero(mask)
                factor = cho_factor(sigma[np.ix_(o, o)], lower=True, check_finite=False)
                coeff = cho_solve(factor, z[i, o], check_finite=False)
                base[i, u] = sigma[np.ix_(u, o)] @ coeff
    return base


def _inputs(base, miss):
    return torch.from_numpy(np.concatenate([base, miss], axis=1).astype(np.float32))


class _MaskedAE:
    def __init__(self, louvain_info, bottleneck_dim=32, random_state=GLOBAL_SEED,
                 max_epochs=80, patience=12, lr=0.003):
        self.louvain_info = louvain_info
        self.bottleneck_dim = bottleneck_dim
        self.random_state = random_state
        self.max_epochs = max_epochs
        self.patience = patience
        self.lr = lr
        if min(bottleneck_dim, max_epochs, patience) < 1 or lr <= 0:
            raise ValueError("Network width, epoch count, patience and learning rate must be positive.")

    def _split(self, X):
        if len(X) < 2:
            raise ValueError("Need at least two training rows for inner validation.")
        rng = np.random.default_rng(self.random_state)
        order = rng.permutation(len(X))
        cut = min(len(X)-1, max(1, int(0.8 * len(X))))
        return X[order[:cut]], X[order[cut:]], rng

    def fit_raw(self,x,cols):
        # Refit the scale on the early-stopping training IDs, including eps_j.
        ids,_,_=self._split(np.arange(len(x)))
        local=FoldPreprocessor(cols).fit(x[ids])
        self.early_input_=local.transform(x)
        full=FoldPreprocessor(cols).fit(x)
        return self.fit(full.transform(x))

    def _train(self, zt, zv, sigma, rng):
        residual = sigma is not None
        grid = (0., .25, .5, .75, 1.) if residual else (1.,)
        val_hidden = (rng.random(zv.shape) < .5) & np.isfinite(zv)
        mv = val_hidden | np.isnan(zv)
        bv = _base(zv, mv, sigma)
        xv = _inputs(bv, mv)
        # Errors in float64. Keep a single fixed validation draw for every checkpoint and alpha.
        error0 = (bv - zv)[val_hidden]
        self.val_baseline_mse_ = float(np.mean(error0 ** 2)) if error0.size else None
        self.val_mse_by_alpha_ = {}
        self.alpha_res_ = 0. if residual else 1.
        self.n_epochs_ = 0
        self.best_epoch_ = 0
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(self.random_state)
            self.net_ = _network(zt.shape[1], self.bottleneck_dim)
            if not error0.size or not np.isfinite(zt).any():
                self.net_.eval()
                self.val_mse_ = self.val_baseline_mse_
                return
            # Use PyTorch's eager AdamW kernel directly. The generic optimizer
            # shell imports the compiler on first use, costly for short CPU folds.
            params = list(self.net_.parameters())
            first = [torch.zeros_like(p) for p in params]
            second = [torch.zeros_like(p) for p in params]
            steps = [torch.zeros(()) for _ in params]
            best = np.inf
            best_state = None
            for epoch in range(1, self.max_epochs + 1):
                self.net_.train()
                hidden = (rng.random(zt.shape) < rng.uniform(.2, .7)) & np.isfinite(zt)
                miss = hidden | np.isnan(zt)
                bt = _base(zt, miss, sigma)
                xt = _inputs(bt, miss)
                # For pure MAE bt=0 wherever scored. Original NaNs are never targets.
                target = torch.tensor(np.nan_to_num(zt - bt), dtype=torch.float32)
                for ids in np.array_split(rng.permutation(len(zt)), (len(zt) + 31) // 32):
                    h = torch.from_numpy(hidden[ids])
                    if h.any():
                        pred = self.net_(xt[ids])
                        loss = (pred[h] - target[ids][h]).square().mean()
                        self.net_.zero_grad(set_to_none=True)
                        loss.backward()
                        with torch.no_grad():
                            adamw(params, [p.grad for p in params], first, second, [], steps,
                                  foreach=False, amsgrad=False, beta1=.9, beta2=.999,
                                  lr=self.lr, weight_decay=1e-2, eps=1e-8, maximize=False)
                self.net_.eval()
                with torch.no_grad():
                    delta = self.net_(xv).numpy()[val_hidden].astype(np.float64)
                scores = {a: float(np.mean((error0 + a * delta) ** 2)) for a in grid}
                alpha = min(grid, key=scores.get)  # increasing grid breaks ties in favour of zero
                self.n_epochs_ = epoch
                if scores[alpha] < best:
                    best, self.best_epoch_, self.alpha_res_ = scores[alpha], epoch, alpha
                    self.val_mse_by_alpha_ = scores
                    best_state = copy.deepcopy(self.net_.state_dict())
                if epoch - self.best_epoch_ >= self.patience:
                    break
            self.net_.load_state_dict(best_state)
            self.net_.eval()
            self.val_mse_ = best


class CopulaResidualMAEImputer(_MaskedAE):
    """Select network and alpha using inner-fit marginals, then refit the base on X_train.

    The grid guarantee is for the fixed inner validation latent MSE only. Alpha=0
    delegates inference to the ordinary full-training-fold Copula without modification.
    Extra keyword options are forwarded to NonparanormalCopulaImputer.
    """
    def __init__(self, R_spearman, louvain_info, bottleneck_dim=32, random_state=GLOBAL_SEED,
                 max_epochs=80, patience=12, lr=0.003, **copula_options):
        super().__init__(louvain_info, bottleneck_dim, random_state, max_epochs, patience, lr)
        self.R_spearman = np.asarray(R_spearman)
        self.copula_options = copula_options

    def fit(self, X_train: np.ndarray) -> CopulaResidualMAEImputer:
        X = _matrix(X_train)
        if self.R_spearman.shape != (X.shape[1], X.shape[1]):
            raise ValueError("R_spearman dimensions must match X_train")
        tr, va, rng = self._split(getattr(self,"early_input_",X))
        with _single_thread():
            from shared.data_loader import compute_fold_spearman_matrix
            cop = NonparanormalCopulaImputer(compute_fold_spearman_matrix(tr), self.louvain_info,
                                             random_state=self.random_state, recompute_r_in_tune=True, **self.copula_options)
            cop.fit(tr)
            self._train(cop._to_normal_scores(tr), cop._to_normal_scores(va), cop.Sigma_, rng)
            self.copula_ = NonparanormalCopulaImputer(self.R_spearman,self.louvain_info,random_state=self.random_state,recompute_r_in_tune=True,**self.copula_options).fit(X)
            self.best_lambda_ = self.copula_.best_lambda_
        return self

    def transform(self, X: np.ndarray, C_lod: np.ndarray | None = None) -> CopulaImputeResult:
        if not hasattr(self, "copula_"):
            raise RuntimeError("Call fit() before transform().")
        X = _matrix(X, self.R_spearman.shape[0])
        if C_lod is not None and np.shape(C_lod) != X.shape:
            raise ValueError("C_lod must match X.shape")
        cop = self.copula_
        with _single_thread(), torch.no_grad():
            result = cop.transform(X, C_lod)
            miss = np.isnan(X)
            if self.alpha_res_ and miss.any():
                delta = self.net_(_inputs(result.Z_imp, miss)).numpy()
                result.Z_imp[miss] += self.alpha_res_ * delta[miss].astype(np.float64)
                result.X_imp[miss] = cop._from_normal_scores(result.Z_imp)[miss]
                result.comm_features, result.comm_feature_names = _features(
                    X, result.X_imp, result.var_imp, self.louvain_info,
                    cop.col_means_, cop.col_stds_, C_lod)
            return result


class PureTabularMAEImputer(_MaskedAE):
    """Zero-fill standardized observations. No correlation matrix enters training."""
    def fit(self, X_train: np.ndarray) -> PureTabularMAEImputer:
        X = _matrix(X_train)
        tr, va, rng = self._split(getattr(self,"early_input_",X))
        mean, sd = _scale(tr)
        with _single_thread():
            self._train((tr - mean) / sd, (va - mean) / sd, None, rng)
        self.mean_, self.sd_ = mean, sd
        self.feature_mean_, self.feature_sd_ = _scale(X)
        return self

    def transform(self, X: np.ndarray, C_lod: np.ndarray | None = None) -> CopulaImputeResult:
        if not hasattr(self, "mean_"):
            raise RuntimeError("Call fit() before transform().")
        X = _matrix(X, len(self.mean_))
        miss = np.isnan(X)
        z = np.where(miss, 0., (X - self.mean_) / self.sd_)
        with _single_thread(), torch.no_grad():
            z[miss] = self.net_(_inputs(z, miss)).numpy()[miss]
        imp = np.where(miss, z * self.sd_ + self.mean_, X)
        var = miss.astype(float)
        features, names = _features(X, imp, var, self.louvain_info, self.feature_mean_,
                                    self.feature_sd_, C_lod)
        return CopulaImputeResult(imp, z, var, features, names)


def _rho(x, y):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    use = np.isfinite(x) & np.isfinite(y)
    n = int(use.sum())
    if n < 3 or np.unique(x[use]).size < 2 or np.unique(y[use]).size < 2:
        return dict(n=n, rho=None, p=None)
    r, p = spearmanr(x[use], y[use])
    return dict(n=n, rho=float(r), p=float(p))


def run_kaggle_external_sanity_check(ds: BeerDataset, kaggle_csv_path: Path | None = None,
                                     out_json_path: Path | None = None) -> dict:
    """Compare 2 x 8 marginal associations. Rows from the two sources are never pooled."""
    path = Path(kaggle_csv_path) if kaggle_csv_path is not None else DATA_DIR / "beer_data_set.csv"
    df = pd.read_csv(path, encoding="utf-8-sig")
    cols = {c.strip().casefold(): c for c in df.columns}

    def resolve(*aliases):
        for alias in aliases:
            if alias.casefold() in cols:
                return cols[alias.casefold()]
        raise ValueError(f"Missing Kaggle column {aliases}. Available columns: {list(df.columns)}")

    def num(col):
        return pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)

    abv, lo, hi = map(resolve, ("ABV", "Min IBU", "Max IBU"))
    axes = dict(zip(("alcohol", "bitternes", "sweetness", "body", "A_hops_all", "A_malt_all",
                     "A_esters_all", "overall"),
                    [resolve(c) for c in ("Alcohol", "Bitter", "Sweet", "Body", "Hoppy", "Malty",
                                          "Fruits")] + [resolve("review_overall", "Ave Rating")]))
    rows = []
    for chem, local, external in (("ABV", "ethanol..v.v.", num(abv)),
                                  ("IBU", "bitterness", (num(lo) + num(hi)) / 2)):
        x = ds.X_raw[:, ds.chem_cols.index(local)]
        for axis, col in axes.items():
            rows.append(dict(predictor=chem, local_column=local, axis=axis, kaggle_axis=col,
                             contest=_rho(x, ds.Y_sens[axis]), kaggle=_rho(external, num(col))))
    valid = [r for r in rows if all(r[k]["rho"] is not None for k in ("contest", "kaggle"))]
    a, b = (np.array([r[k]["rho"] for r in valid]) for k in ("contest", "kaggle"))
    agree = int(np.sum(np.sign(a) == np.sign(b)))
    report = dict(kaggle_file=path.name, kaggle_columns=list(df.columns), kaggle_n=len(df),
                  contest_n=len(ds.X_raw), kaggle_abv=abv, kaggle_ibu_midpoint=[lo, hi],
                  pairs=rows, comparable_pairs=len(valid), agreeing_pairs=agree,
                  sign_agreement_rate=agree/len(valid) if valid else None, vector_spearman=_rho(a, b),
                  interpretation="Separate datasets. Fruits is a proxy for ester aroma. "
                  "Pairwise p values are two-sided and unadjusted (0 indicates numerical "
                  "underflow). The vector comparison "
                  "is descriptive because its axis pairs share variables.")
    if out_json_path is not None:
        out = Path(out_json_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                       encoding="utf-8")
    return report


def _main():
    ds = load_raw_dataset()
    split = get_or_create_splits(ds.y_fine, ds.beer_ids)[0]
    tr, te = split["train_idx"], split["test_idx"]
    prep = FoldPreprocessor(ds.chem_cols).fit(ds.X_raw[tr])
    X, truth = prep.transform(ds.X_raw[tr]), prep.transform(ds.X_raw[te])
    mask = generate_mcar_mask(ds.M_orig[te], rate=.5, repeat_idx=0)
    hidden = mask & ~ds.M_orig[te]
    test = np.where(mask, np.nan, truth)
    lod = ds.C_lod[te]
    info = get_or_create_louvain_communities(ds.R2_spearman, ds.chem_cols)
    print(f"{split['split_id']}, train/test={len(tr)}/{len(te)}, hidden={hidden.sum()}, "
          f"original NA={ds.M_orig[te].sum()} (excluded)")
    print("method                std_RMSE    fit_s  transform_s")
    models = [("Median", None), ("PureTabularMAE", PureTabularMAEImputer(info)),
              ("NonparanormalCopula", NonparanormalCopulaImputer(ds.R2_spearman, info)),
              ("CopulaResidualMAE", CopulaResidualMAEImputer(ds.R2_spearman, info))]
    with _single_thread():
        for name, model in models:
            start = perf_counter()
            if model is not None:
                model.fit(X)
            fitted = perf_counter()
            if model is None:
                imp = prep.median_impute(test)
            else:
                result = model.transform(test, lod)
                imp = result.X_imp
            end = perf_counter()
            assert np.array_equal(imp[~mask], truth[~mask]) and np.isfinite(imp).all()
            rmse = np.sqrt(np.mean((((imp - truth) / prep.std_)[hidden]) ** 2))
            fit_time = " shared" if model is None else f"{fitted-start:7.4f}"
            print(f"{name:20s}  {rmse:.6f}  {fit_time}  {end-fitted:7.4f}")
            if isinstance(model, PureTabularMAEImputer):
                assert np.array_equal(result.var_imp, mask.astype(float))
            if isinstance(model, NonparanormalCopulaImputer):
                base_result = result
            if isinstance(model, CopulaResidualMAEImputer):
                print(f"alpha={model.alpha_res_}, epochs={model.n_epochs_}, "
                      f"inner validation MSE by alpha={model.val_mse_by_alpha_}")
                assert model.val_mse_ <= model.val_baseline_mse_
                np.testing.assert_array_equal(result.var_imp, base_result.var_imp)
                assert result.comm_feature_names == base_result.comm_feature_names
                if model.alpha_res_ == 0:
                    for field in ("X_imp", "Z_imp", "comm_features"):
                        np.testing.assert_array_equal(getattr(result, field), getattr(base_result, field))
    report = run_kaggle_external_sanity_check(ds, out_json_path=OUTPUT_Q2_DIR / "q2_kaggle_sanity_check.json")
    print("predictor/axis           contest(rho,p)           kaggle(rho,p)")
    for r in report["pairs"]:
        print(f"{r['predictor']:3s} {r['axis']:16s} "
              + "    ".join(f"{r[k]['rho']:+.4f}, {r[k]['p']:.3g}" for k in ("contest", "kaggle")))
    print(f"agreement={report['agreeing_pairs']}/{report['comparable_pairs']}, "
          f"vector Spearman={report['vector_spearman']}")


if __name__ == "__main__":
    _main()
