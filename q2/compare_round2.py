"""Rebuild the three-generation and held-out-repeat comparisons from local evidence."""
from io import BytesIO
from pathlib import Path
import subprocess
import zipfile

import numpy as np
import pandas as pd

from shared.contract_config import OUTPUT_Q2_DIR, PROJECT_ROOT

VERSIONS = ("c7cf2ba", "739cfc2", "round2")
TABLES = {
    "cv": ("q2_cv_metrics_by_missing_rate.csv", ["model", "missing_rate"]),
    "conformal": ("q2_conformal_calibration.csv", ["missing_rate"]),
    "eb": ("q2_style_eb_threshold_comparison.csv", ["missing_rate", "reference_truth", "method"]),
}


def load(version, name):
    if version == "round2":
        return pd.read_csv(OUTPUT_Q2_DIR / name)
    data = subprocess.check_output(["git", "show", f"{version}:outputs/q2/{name}"], cwd=PROJECT_ROOT)
    return pd.read_csv(BytesIO(data))


def aggregate_comparison():
    parts = []
    for table, (filename, keys) in TABLES.items():
        vals = {}
        for version in VERSIONS:
            frame = load(version, filename)
            if frame.duplicated(keys).any():
                raise ValueError(f"Ambiguous {table} keys")
            vals[version] = frame.set_index(keys).sort_index()
        first = vals[VERSIONS[0]]
        for d in vals.values():
            if not first.index.equals(d.index) or set(first.columns) != set(d.columns):
                raise ValueError(f"{table} schemas or evaluation grids differ")
        for col in first.columns:
            df = pd.concat([vals[v][col].rename(v) for v in VERSIONS], axis=1).reset_index()
            df.insert(0, "table", table)
            df["metric"] = col
            df["delta_vs_739cfc2"] = df["round2"] - df["739cfc2"]
            df["delta_vs_c7cf2ba"] = df["round2"] - df["c7cf2ba"]
            parts.append(df)
    result = pd.concat(parts, ignore_index=True)
    result.to_csv(OUTPUT_Q2_DIR / "round2_full_comparison.csv", index=False, encoding="utf-8-sig")
    return result


def repeat_comparison():
    # Folds are the comparison units. Within each fold the correlated MCAR
    # replicates are averaged first, so they do not count as extra beers.
    parts = []
    extra = OUTPUT_Q2_DIR / "round2_evidence" / "739cfc2_full_replay.zip"
    for table, name, group in (
        ("cv", "q2_fold_level_records.csv", ["model", "missing_rate"]),
        ("conformal", "q2_conformal_fold_records.csv", ["missing_rate"]),
        ("eb", "q2_eb_fold_records.csv", ["missing_rate", "reference_truth", "method"]),
    ):
        frames = {}
        for version in VERSIONS:
            if table == "cv" or version == "round2":
                frame = load(version, name)
            elif version == "739cfc2":
                with zipfile.ZipFile(extra) as archive:
                    frame = pd.read_csv(BytesIO(archive.read(name)))
            else:
                continue  # The original release did not store per-fold interval/EB metrics.
            frame["repeat"] = frame["split_id"].str.extract(r"^r(\d+)_f\d+$", expand=False).astype(int)
            keys = ["repeat", "split_id", *group]
            metrics = [k for k in frame.columns if k not in {*keys, "fold", "mcar_rep"}]
            frames[version] = frame.groupby(keys, sort=True)[metrics].mean()
        cur, old = frames["round2"], frames["739cfc2"]
        if not cur.index.equals(old.index):
            raise ValueError(f"Unpaired {table} fold evidence")
        index = ["repeat", *group]
        for metric in cur.columns:
            cols = [frame[metric].groupby(index).mean().rename(version) for version, frame in frames.items()]
            diff = cur[metric] - old[metric]
            tol = 1e-10
            cols += [
                diff.groupby(index).mean().rename("delta_vs_739cfc2"),
                (diff > tol).groupby(index).sum().rename("folds_higher"),
                (diff < -tol).groupby(index).sum().rename("folds_lower"),
                diff.groupby(index).count().rename("n_paired_folds"),
            ]
            df = pd.concat(cols, axis=1).reset_index()
            df.insert(0, "table", table)
            df["metric"] = metric
            parts.append(df)
    result = pd.concat(parts, ignore_index=True)
    result.to_csv(OUTPUT_Q2_DIR / "round2_repeat_consistency.csv", index=False, encoding="utf-8-sig")
    return result


def triage_denominators():
    """Expose exact denominators while keeping the contract's fold means unchanged."""
    import json
    from shared.data_loader import load_raw_dataset
    ds = load_raw_dataset()
    splits = json.loads((PROJECT_ROOT/"shared/splits_3x5.json").read_text(encoding="utf-8"))["splits"]
    totals = {s["split_id"]: len(s["test_idx"]) for s in splits}
    positives = {s["split_id"]: int(ds.y_defect_union[s["test_idx"]].sum()) for s in splits}
    d = pd.read_csv(OUTPUT_Q2_DIR/"q2_mondrian_frontier_fold_records.csv")
    d["positive_presentations"] = d.split_id.map(positives)
    d["presentations"] = d.split_id.map(totals)
    for key, numerator in (("green_misses", d.green_fnr*d.positive_presentations),
                           ("red_presentations", d.red_rate*d.presentations),
                           ("true_reds", d.red_precision.fillna(0)*d.red_rate*d.presentations)):
        if not np.allclose(numerator, np.rint(numerator)):
            raise ValueError(f"Cannot recover exact {key} from fold-level records")
        d[key] = np.rint(numerator).astype(int)
    keys = ["policy", "missing_rate", "alpha_safe", "alpha_defect"]
    counts = d.groupby(keys)[["presentations","positive_presentations","green_misses",
                              "red_presentations","true_reds"]].sum()
    counts["pooled_green_fnr"] = counts.green_misses/counts.positive_presentations
    counts["fold_mean_green_fnr"] = d.groupby(keys).green_fnr.mean()
    counts["pooled_red_precision"] = counts.true_reds/counts.red_presentations.replace(0,np.nan)
    counts["fold_mean_red_precision"] = d.groupby(keys).red_precision.mean()
    counts.to_csv(OUTPUT_Q2_DIR/"round2_triage_denominators.csv", encoding="utf-8-sig")
    return counts



if __name__ == "__main__":
    overall = aggregate_comparison()
    repeats = repeat_comparison()
    triage_denominators()
    print(f"Wrote {len(overall)} three-generation rows and {len(repeats)} repeat-level rows.")

