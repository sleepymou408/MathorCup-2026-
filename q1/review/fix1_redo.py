"""Fix 1 重做：按队友的确切口径（RidgeCV alphas=logspace(-1,4,30)）比较插值与外推。

上一版误用 Ridge(alpha=1.0)，在 231 维强共线下严重欠正则，插值 R² 出现 −3，
不能作为结论。本版严格对齐 `src/q1_modeling.py:563-568` 的 Pipeline 口径。
"""
import os
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

WT = r"C:\Temp\q1model"
OUT = r"D:\2026年MathorCup大数据挑战赛-赛道A复赛\q1\review"
SEEDS = [42, 101, 202]
TARGETS = ["body", "aftertaste", "sweetness", "bitternes", "A_esters_all", "overall"]
META = {"beer", "beer_id", "tasting_category_fine", "tasting_category", "ABV", "is_low_no"}


def ridge_pipe():
    from sklearn.linear_model import RidgeCV
    return Pipeline([("imp", SimpleImputer(strategy="median")),
                     ("scl", StandardScaler()),
                     ("reg", RidgeCV(alphas=np.logspace(-1, 4, 30)))])


def lgbm():
    from lightgbm import LGBMRegressor
    return Pipeline([("imp", SimpleImputer(strategy="median")),
                     ("reg", LGBMRegressor(n_estimators=400, learning_rate=0.05, max_depth=3,
                                           num_leaves=7, min_child_samples=20, subsample=0.8,
                                           colsample_bytree=0.7, reg_lambda=1.0,
                                           random_state=0, verbose=-1, n_jobs=1))])


def xgb():
    from xgboost import XGBRegressor
    return Pipeline([("imp", SimpleImputer(strategy="median")),
                     ("reg", XGBRegressor(n_estimators=400, max_depth=3, learning_rate=0.05,
                                          subsample=0.8, colsample_bytree=0.7, reg_lambda=1.0,
                                          random_state=0, n_jobs=1, verbosity=0))])


def r2(y, p):
    y = np.asarray(y, float); p = np.asarray(p, float)
    ss = ((y - y.mean()) ** 2).sum()
    return 1 - ((y - p) ** 2).sum() / ss if ss > 0 else np.nan


def main():
    chem = pd.read_csv(os.path.join(WT, "data", "processed", "chem_unified_log10.csv"))
    sens = pd.read_csv(os.path.join(WT, "data", "processed", "sensory_panel_50d.csv"))
    chem_cols = [c for c in chem.columns if c not in META and not c.startswith("ratio_")]
    df = chem[["beer", "is_low_no"] + chem_cols].merge(sens[["beer"] + TARGETS], on="beer")
    is_low = df["is_low_no"].to_numpy() == 1
    X = df[chem_cols].to_numpy(float)
    print(f"样本 {len(df)}（低/无醇 {is_low.sum()}）｜化学维 {len(chem_cols)}")

    models = {"RidgeCV": ridge_pipe, "LGBM": lgbm, "XGB": xgb}
    rows = []
    for t in TARGETS:
        y = df[t].to_numpy(float)
        strat = df["is_low_no"].astype(str) + "_" + pd.qcut(df["overall"], 4, labels=False,
                                                            duplicates="drop").astype(str)
        for name, ctor in models.items():
            oof = np.full(len(df), np.nan)
            for seed in SEEDS:
                for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, strat):
                    m = ctor().fit(X[tr], y[tr])
                    oof[te] = m.predict(X[te])
            r2_in = r2(y, oof)
            m = ctor().fit(X[~is_low], y[~is_low])          # 仅全醇训练
            p = m.predict(X[is_low])
            mae_ex = float(np.mean(np.abs(p - y[is_low])))
            comp = float(np.std(p) / np.std(y[is_low])) if np.std(y[is_low]) > 0 else np.nan
            rows.append(dict(target=t, model=name, r2_interp=r2_in, mae_extrap=mae_ex,
                             spearman_extrap=stats.spearmanr(p, y[is_low]).correlation,
                             pred_var_ratio_extrap=comp))
            print(f"  {t:13s} {name:8s} 插值R²={r2_in:+.3f} | 外推MAE={mae_ex:.3f} "
                  f"秩相关={stats.spearmanr(p, y[is_low]).correlation:+.2f} "
                  f"预测/真值方差比={comp:.2f}")
    f1 = pd.DataFrame(rows)
    f1.to_csv(os.path.join(OUT, "fix1_interpolation_vs_extrapolation.csv"),
              index=False, encoding="utf-8-sig")

    print("\n  逐目标：插值最优 vs 外推最优")
    flip = 0
    for t, g in f1.groupby("target"):
        bi = g.loc[g.r2_interp.idxmax()]; be = g.loc[g.mae_extrap.idxmin()]
        same = bi.model == be.model
        flip += (not same)
        print(f"    {t:13s} 插值={bi.model:8s}({bi.r2_interp:+.3f}) | "
              f"外推={be.model:8s}({be.mae_extrap:.3f}) | {'一致' if same else '不一致 ←'}")
    print(f"\n  {flip}/{len(TARGETS)} 个目标在两个协议下最优模型不同")
    print(f"输出：{os.path.join(OUT, 'fix1_interpolation_vs_extrapolation.csv')}")


if __name__ == "__main__":
    main()
