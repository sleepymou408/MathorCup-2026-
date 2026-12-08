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


if __name__ == "__main__":
    overall = aggregate_comparison()
    repeats = repeat_comparison()
    print(f"Wrote {len(overall)} three-generation rows and {len(repeats)} repeat-level rows.")

