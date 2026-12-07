"""
Unified data loader, dual-mask builder, fold-internal preprocessor, CV splits,
Louvain community partitioning, and deterministic MCAR masking for MathorCup 2026 Track A Semifinal.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import networkx as nx
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.model_selection import RepeatedStratifiedKFold

from .contract_config import (
    COARSE_MAP_Q2_22,
    CORE_40,
    CV_N_REPEATS,
    CV_N_SPLITS,
    DATA_DIR,
    DEFECT_5_SENSORY,
    DEFECT_CHEM_THRESHOLDS,
    DEFECT_MAIN_TAU,
    GLOBAL_SEED,
    IDENTITY_33,
    LOD_GLOBAL_FLOOR,
    LOG10_37,
    MISSING_DIACETYL_BEERS,
    SENS_50,
    SHARED_DIR,
    mcar_mask_seed,
)


@dataclass
class BeerDataset:
    beer_ids: np.ndarray              # shape (250,) int, sorted ascending 1..250
    chem_cols: List[str]              # length 231, exact original 1.csv order
    X_raw: np.ndarray                 # shape (250, 231) float64, NaN for original missing
    M_orig: np.ndarray                # shape (250, 231) bool, True where originally NA (73 cells)
    C_lod: np.ndarray                 # shape (250, 231) bool, True where at LOD floor
    R2_spearman: np.ndarray           # shape (231, 231) float64 from 2.csv
    Y_sens: pd.DataFrame              # shape (250, 50) aligned to beer_ids, columns SENS_50
    y_fine: np.ndarray                # shape (250,) str, 22 fine styles
    y_coarse: np.ndarray              # shape (250,) str, 7 coarse styles (COARSE_MAP_Q2_22)
    Y_defect_5: np.ndarray            # shape (250, 5) int (0/1) at DEFECT_MAIN_TAU
    y_defect_union: np.ndarray        # shape (250,) int (0/1) at DEFECT_MAIN_TAU
    meta_df: pd.DataFrame             # beer, beer_name (if present), tasting_category_fine, coarse_style


def _detect_lod_mask(X_raw: np.ndarray, min_freq: int = 5, tol: float = 1e-6) -> np.ndarray:
    """Detect left-censored LOD floor entries per column."""
    n, p = X_raw.shape
    C_lod = np.zeros((n, p), dtype=bool)
    for j in range(p):
        col = X_raw[:, j]
        valid = col[~np.isnan(col)]
        if valid.size == 0:
            continue
        col_min = float(np.min(valid))
        at_min = (~np.isnan(col)) & (np.abs(col - col_min) <= tol)
        if int(np.sum(at_min)) >= min_freq:
            C_lod[:, j] = at_min
        else:
            at_global = (~np.isnan(col)) & (np.abs(col - LOD_GLOBAL_FLOOR) <= tol)
            if int(np.sum(at_global)) > 0:
                C_lod[:, j] = at_global
    return C_lod


def _load_2csv_matrix(path: Path, expected_p: int = 231) -> np.ndarray:
    """Load 2.csv (231x231 Spearman correlation matrix) robustly."""
    df2 = pd.read_csv(path)
    # If first column is row labels (non-numeric), drop it
    if df2.shape[1] == expected_p + 1:
        R = df2.iloc[:, 1:].to_numpy(dtype=np.float64)
    elif df2.shape[1] == expected_p:
        R = df2.to_numpy(dtype=np.float64)
    else:
        raise ValueError(f"Unexpected 2.csv shape: {df2.shape}")
    if R.shape != (expected_p, expected_p):
        raise ValueError(f"Expected ({expected_p},{expected_p}) in 2.csv, got {R.shape}")
    # Ensure exact symmetry and unit diagonal
    R = 0.5 * (R + R.T)
    np.fill_diagonal(R, 1.0)
    return R


def load_raw_dataset(data_dir: Path = DATA_DIR, verify_spearman: bool = True) -> BeerDataset:
    """Load and verify 1.csv, 2.csv, 4.csv aligned strictly on integer primary key `beer`."""
    df1 = pd.read_csv(data_dir / "1.csv")
    df4 = pd.read_csv(data_dir / "4.csv")

    if "beer" not in df1.columns or "beer" not in df4.columns:
        raise KeyError("Both 1.csv and 4.csv must contain integer key column `beer`.")

    df1["beer"] = df1["beer"].astype(int)
    df4["beer"] = df4["beer"].astype(int)
    df1 = df1.sort_values("beer").reset_index(drop=True)
    df4 = df4.sort_values("beer").reset_index(drop=True)

    if not np.array_equal(df1["beer"].to_numpy(), df4["beer"].to_numpy()):
        raise ValueError("Primary key `beer` mismatch between 1.csv and 4.csv!")

    # Identify chemical columns in exact original positional order
    meta_candidates = {"beer", "beer_id", "beer_name", "tasting_category_fine"}
    chem_cols = [c for c in df1.columns if c not in meta_candidates]
    if len(chem_cols) != 231:
        raise ValueError(f"Expected 231 chemical columns in 1.csv, found {len(chem_cols)}")

    # Verify locked column sets are exact subsets
    missing_log10 = set(LOG10_37) - set(chem_cols)
    missing_ident = set(IDENTITY_33) - set(chem_cols)
    if missing_log10 or missing_ident:
        raise ValueError(f"Missing contract columns: log10={missing_log10}, identity={missing_ident}")

    X_raw = df1[chem_cols].to_numpy(dtype=np.float64)
    M_orig = np.isnan(X_raw)
    C_lod = _detect_lod_mask(X_raw)

    R2 = _load_2csv_matrix(data_dir / "2.csv", expected_p=len(chem_cols))

    if verify_spearman:
        # Pairwise Spearman (matching pandas corr(method='spearman'))
        R_calc = df1[chem_cols].corr(method="spearman").to_numpy(dtype=np.float64)
        max_diff = float(np.nanmax(np.abs(R_calc - R2)))
        if max_diff > 1e-10:
            raise AssertionError(
                f"Positional Spearman alignment check failed: max_diff={max_diff:.3e}"
            )

    # Align sensory matrix
    missing_sens = set(SENS_50) - set(df4.columns)
    if missing_sens:
        raise ValueError(f"Missing sensory columns in 4.csv: {missing_sens}")
    Y_sens = df4[SENS_50].astype(np.float64).copy()
    if Y_sens.isna().any().any():
        raise ValueError("Unexpected NaN found in 4.csv sensory matrix!")

    # Fine & coarse styles
    style_col = "tasting_category_fine"
    y_fine = df4[style_col].astype(str).to_numpy()
    unknown_styles = set(y_fine) - set(COARSE_MAP_Q2_22.keys())
    if unknown_styles:
        raise ValueError(f"Unmapped fine styles: {unknown_styles}")
    y_coarse = np.array([COARSE_MAP_Q2_22[s] for s in y_fine], dtype=object)

    # Primary defect labels (tau = 1.0)
    Y_defect_5, y_defect_union = get_defect_labels(Y_sens, tau=DEFECT_MAIN_TAU)

    meta_cols = [c for c in ["beer", "beer_id", "beer_name", "tasting_category_fine"] if c in df1.columns]
    meta_df = df1[meta_cols].copy()
    meta_df["tasting_category_fine"] = y_fine
    meta_df["coarse_style"] = y_coarse

    return BeerDataset(
        beer_ids=df1["beer"].to_numpy(dtype=int),
        chem_cols=chem_cols,
        X_raw=X_raw,
        M_orig=M_orig,
        C_lod=C_lod,
        R2_spearman=R2,
        Y_sens=Y_sens,
        y_fine=y_fine,
        y_coarse=y_coarse,
        Y_defect_5=Y_defect_5,
        y_defect_union=y_defect_union,
        meta_df=meta_df,
    )


def get_defect_labels(Y_sens: pd.DataFrame, tau: float = DEFECT_MAIN_TAU) -> Tuple[np.ndarray, np.ndarray]:
    """Return 5-column binary defect matrix and union binary label at threshold tau."""
    Y_def5 = (Y_sens[DEFECT_5_SENSORY].to_numpy(dtype=np.float64) > tau).astype(int)
    y_union = (Y_def5.max(axis=1) > 0).astype(int)
    return Y_def5, y_union


class FoldPreprocessor:
    """
    Strictly fold-internal preprocessor:
    - Applies monotonic rank-preserving compression log10(max(x, 0) + eps_j) to IDENTITY_33,
      where eps_j = 0.5 * min(x_train_obs[x_train_obs > 0]).
    - Computes observed-only training mean, std, and median for downstream models/baselines.
    - Leaves NaN entries intact so imputers operate on true missingness.
    """

    def __init__(self, chem_cols: List[str]):
        self.chem_cols = list(chem_cols)
        self.identity_idx = [self.chem_cols.index(c) for c in IDENTITY_33]
        self.eps_map_: Dict[int, float] = {}
        self.mean_: Optional[np.ndarray] = None
        self.std_: Optional[np.ndarray] = None
        self.median_: Optional[np.ndarray] = None

    def fit(self, X_train_raw: np.ndarray) -> "FoldPreprocessor":
        X = np.array(X_train_raw, dtype=np.float64, copy=True)
        # A column plateau is learned from observed training cells only.
        self.lod_floor_ = np.full(X.shape[1], LOD_GLOBAL_FLOOR)
        for j, col in enumerate(X.T):
            observed = col[np.isfinite(col)]
            if observed.size and np.sum(np.abs(observed - observed.min()) <= 1e-6) >= 5:
                self.lod_floor_[j] = observed.min()
        self.eps_map_ = {}
        for j in self.identity_idx:
            obs = X[:, j]
            obs = obs[~np.isnan(obs)]
            pos = obs[obs > 0.0]
            eps = 0.5 * float(np.min(pos)) if pos.size > 0 else 1e-6
            self.eps_map_[j] = max(eps, 1e-12)
        X_t = self.transform(X)
        self.mean_ = np.nanmean(X_t, axis=0)
        self.std_ = np.nanstd(X_t, axis=0)
        self.std_ = np.where((np.isnan(self.std_)) | (self.std_ < 1e-8), 1.0, self.std_)
        self.median_ = np.nanmedian(X_t, axis=0)
        self.mean_ = np.where(np.isnan(self.mean_), 0.0, self.mean_)
        self.median_ = np.where(np.isnan(self.median_), 0.0, self.median_)
        return self

    def detect_lod_mask(self, X_raw: np.ndarray) -> np.ndarray:
        """Apply the trained floors to visible entries, never to hidden values."""
        return np.abs(X_raw - self.lod_floor_) <= 1e-6

    def transform(self, X_raw: np.ndarray) -> np.ndarray:
        X = np.array(X_raw, dtype=np.float64, copy=True)
        for j, eps in self.eps_map_.items():
            mask = ~np.isnan(X[:, j])
            X[mask, j] = np.log10(np.maximum(X[mask, j], 0.0) + eps)
        return X

    def standardize(self, X_transformed: np.ndarray) -> np.ndarray:
        return (X_transformed - self.mean_) / self.std_

    def unstandardize(self, Z: np.ndarray) -> np.ndarray:
        return Z * self.std_ + self.mean_

    def median_impute(self, X_transformed: np.ndarray) -> np.ndarray:
        X_imp = np.array(X_transformed, dtype=np.float64, copy=True)
        nan_mask = np.isnan(X_imp)
        if np.any(nan_mask):
            rows, cols = np.where(nan_mask)
            X_imp[rows, cols] = self.median_[cols]
        return X_imp


def get_or_create_splits(
    y_fine: np.ndarray,
    beer_ids: np.ndarray,
    splits_path: Path = SHARED_DIR / "splits_3x5.json",
    force_rebuild: bool = False,
) -> List[Dict]:
    """
    Load or generate deterministic 3x5 Stratified CV splits stratified by `tasting_category_fine`.
    Each entry: {"repeat": r, "fold": f, "split_id": "r{r}_f{f}", "train_idx": [...], "test_idx": [...]}.
    """
    if splits_path.exists() and not force_rebuild:
        with open(splits_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        if payload.get("n_samples") == len(beer_ids):
            return payload["splits"]

    rskf = RepeatedStratifiedKFold(
        n_splits=CV_N_SPLITS, n_repeats=CV_N_REPEATS, random_state=GLOBAL_SEED
    )
    splits: List[Dict] = []
    for idx, (tr, te) in enumerate(rskf.split(np.zeros(len(y_fine)), y_fine)):
        rep = idx // CV_N_SPLITS
        fld = idx % CV_N_SPLITS
        splits.append(
            {
                "repeat": int(rep),
                "fold": int(fld),
                "split_id": f"r{rep}_f{fld}",
                "train_idx": [int(i) for i in tr],
                "test_idx": [int(i) for i in te],
                "test_beers": [int(beer_ids[i]) for i in te],
            }
        )

    splits_path.parent.mkdir(parents=True, exist_ok=True)
    with open(splits_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "version": "Semifinal-Contract-v1.0",
                "seed": GLOBAL_SEED,
                "n_splits": CV_N_SPLITS,
                "n_repeats": CV_N_REPEATS,
                "stratify_by": "tasting_category_fine",
                "n_samples": int(len(beer_ids)),
                "splits": splits,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    return splits


def compute_louvain_from_matrix(
    R_spearman: np.ndarray,
    chem_cols: List[str],
    threshold: float = 0.40,
    seed: int = GLOBAL_SEED,
) -> Dict:
    """
    Build positive Spearman correlation graph (rho >= threshold) and run Louvain community detection.
    Singleton nodes are grouped under isolated_nodes for clean community aggregation.
    """
    p = len(chem_cols)
    G = nx.Graph()
    for i in range(p):
        G.add_node(i, name=chem_cols[i])
    for i in range(p):
        for j in range(i + 1, p):
            w = float(R_spearman[i, j])
            if np.isfinite(w) and w >= threshold:
                G.add_edge(i, j, weight=w)

    raw_comms = nx.community.louvain_communities(G, weight="weight", seed=seed)
    modularity = (
        float(nx.community.modularity(G, raw_comms, weight="weight"))
        if G.number_of_edges() > 0
        else 0.0
    )

    # Sort multi-node communities descending by size; separate isolated singletons
    multi = sorted([sorted(list(c)) for c in raw_comms if len(c) > 1], key=lambda x: (-len(x), x[0]))
    isolated = sorted([int(next(iter(c))) for c in raw_comms if len(c) == 1])

    communities = []
    node_to_comm = {}
    for cid, members in enumerate(multi):
        communities.append(
            {
                "community_id": f"C{cid}",
                "size": len(members),
                "indices": members,
                "columns": [chem_cols[i] for i in members],
            }
        )
        for m in members:
            node_to_comm[int(m)] = cid
    for m in isolated:
        node_to_comm[int(m)] = -1

    return {
        "threshold": threshold,
        "seed": seed,
        "n_edges": int(G.number_of_edges()),
        "modularity": modularity,
        "n_communities": len(communities),
        "n_isolated": len(isolated),
        "communities": communities,
        "isolated_indices": isolated,
        "isolated_columns": [chem_cols[i] for i in isolated],
        "node_to_comm": {str(k): v for k, v in node_to_comm.items()},
    }


def get_or_create_louvain_communities(
    R_spearman: np.ndarray,
    chem_cols: List[str],
    out_path: Path = SHARED_DIR / "louvain_communities_231.json",
    force_rebuild: bool = False,
) -> Dict:
    """Load or compute locked Louvain community mapping on 2.csv (rho >= 0.40)."""
    if out_path.exists() and not force_rebuild:
        with open(out_path, "r", encoding="utf-8") as f:
            return json.load(f)
    res = compute_louvain_from_matrix(R_spearman, chem_cols, threshold=0.40, seed=GLOBAL_SEED)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    return res


def compute_fold_spearman_matrix(X_train_raw: np.ndarray) -> np.ndarray:
    """
    Recompute 231x231 Spearman correlation matrix strictly inside a training fold (for A3 zero-leakage check).
    """
    df_tr = pd.DataFrame(X_train_raw)
    R = df_tr.corr(method="spearman").to_numpy(dtype=np.float64)
    R = np.where(np.isfinite(R), R, 0.0)
    R = 0.5 * (R + R.T)
    np.fill_diagonal(R, 1.0)
    return R


def generate_mcar_mask(
    orig_missing_mask: np.ndarray,
    rate: float,
    repeat_idx: int,
    extra_seed_offset: int = 0,
) -> np.ndarray:
    """
    Generate deterministic MCAR missingness mask of shape (n, p).
    True indicates missing (either originally NA or artificially masked).
    """
    M = np.array(orig_missing_mask, dtype=bool, copy=True)
    if rate <= 0.0:
        return M
    seed = mcar_mask_seed(repeat_idx, rate) + int(extra_seed_offset)
    rng = np.random.default_rng(seed)
    n, p = M.shape
    draw = rng.random((n, p)) < rate
    M_new = M | draw
    # Guarantee every row retains at least 2 observed features (from originally observed entries)
    for i in range(n):
        obs_orig = np.where(~orig_missing_mask[i])[0]
        obs_now = np.where(~M_new[i])[0]
        if obs_now.size < 2 and obs_orig.size >= 2:
            keep = rng.choice(obs_orig, size=2, replace=False)
            M_new[i, keep] = False
    return M_new


def apply_mask(X: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Return copy of X with True entries in mask set to np.nan."""
    X_out = np.array(X, dtype=np.float64, copy=True)
    X_out[mask] = np.nan
    return X_out


def compute_chemical_oav(ds: BeerDataset, beer_id: int) -> Dict[str, Dict]:
    """
    Compute auxiliary physical-concentration OAV traceback for a specific beer_id.
    Explicitly flags MISSING_DIACETYL_BEERS rather than disguising imputed values.
    """
    idx_arr = np.where(ds.beer_ids == int(beer_id))[0]
    if idx_arr.size == 0:
        raise ValueError(f"beer_id={beer_id} not found.")
    i = int(idx_arr[0])
    out: Dict[str, Dict] = {}
    for name, info in DEFECT_CHEM_THRESHOLDS.items():
        col = info["col"]
        j = ds.chem_cols.index(col)
        val = float(ds.X_raw[i, j])
        is_missing = bool(np.isnan(val))
        is_lod = bool(ds.C_lod[i, j])
        if is_missing:
            out[name] = {
                "column": col,
                "observed": False,
                "missing_flag": True,
                "is_missing_diacetyl_list": (name == "Diacetyl" and int(beer_id) in MISSING_DIACETYL_BEERS),
                "physical_conc": None,
                "unit": info["unit"],
                "threshold_mean": info["mean"],
                "oav_mean": None,
                "exceeds_mean_threshold": None,
            }
        else:
            phys = (10.0 ** val) if info["scale"] == "log10" else val
            thr = info["mean"]
            oav = (phys / thr) if (thr is not None and thr > 0) else None
            out[name] = {
                "column": col,
                "observed": True,
                "missing_flag": False,
                "is_lod_censored": is_lod,
                "physical_conc": float(phys),
                "unit": info["unit"],
                "threshold_mean": thr,
                "oav_mean": float(oav) if oav is not None else None,
                "exceeds_mean_threshold": (bool(oav > 1.0) if oav is not None else None),
            }
    return out
