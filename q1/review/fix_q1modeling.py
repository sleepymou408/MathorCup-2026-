"""对队友 feat/q1-modeling 分支的三处问题进行独立复核与修复。

Fix 1  GBDT 的"优越性"是插值能力，不是外推能力
       复刻他们的 CV 协议（按 is_low_no × overall 四分位分层，折内含低/无醇）
       并追加"仅全醇训练 → 预测 8 款低/无醇"的外推对照。

Fix 2  "四族 100% 同向共识"只是方向一致，幅度差 4–6 倍
       对他们的 stage3_cross_model_consensus.csv 做幅度离散度量化。

Fix 3  基底粗类一对一归属中 4/8 与次优差 <0.03
       做归属扰动检验：把近似并列的样本改判到次优，看偏移名单是否稳定。
"""
import os
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import Ridge
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore")

WT = r"C:\Temp\q1model"
OUT = r"D:\2026年MathorCup大数据挑战赛-赛道A复赛\q1\review"
os.makedirs(OUT, exist_ok=True)

SEEDS = [42, 101, 202, 303, 404]          # 与队友一致
TARGETS = ["body", "aftertaste", "sweetness", "bitternes", "A_esters_all", "overall"]
META = {"beer", "beer_id", "tasting_category_fine", "tasting_category", "ABV", "is_low_no"}


def load():
    chem = pd.read_csv(os.path.join(WT, "data", "processed", "chem_unified_log10.csv"))
    sens = pd.read_csv(os.path.join(WT, "data", "processed", "sensory_panel_50d.csv"))
    match = pd.read_csv(os.path.join(WT, "results", "q1", "stage1_base_style_matching.csv"))
    chem_cols = [c for c in chem.columns if c not in META and not c.startswith("ratio_")]
    df = chem[["beer", "is_low_no", "tasting_category_fine"] + chem_cols].merge(
        sens[["beer"] + [t for t in TARGETS if t in sens.columns]], on="beer")
    return df, chem_cols, match


def make_models():
    from lightgbm import LGBMRegressor
    from xgboost import XGBRegressor
    return {
        "Ridge": lambda: Ridge(alpha=1.0),
        "LGBM": lambda: LGBMRegressor(n_estimators=400, learning_rate=0.05, max_depth=3,
                                      num_leaves=7, min_child_samples=20, subsample=0.8,
                                      colsample_bytree=0.7, reg_lambda=1.0,
                                      random_state=0, verbose=-1, n_jobs=1),
        "XGB": lambda: XGBRegressor(n_estimators=400, max_depth=3, learning_rate=0.05,
                                    subsample=0.8, colsample_bytree=0.7, reg_lambda=1.0,
                                    random_state=0, n_jobs=1, verbosity=0),
    }


def prep_fold(Xtr, Xte):
    med = np.nanmedian(Xtr, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    A = np.where(np.isfinite(Xtr), Xtr, med)
    B = np.where(np.isfinite(Xte), Xte, med)
    mu, sd = A.mean(0), A.std(0)
    sd[sd <= 0] = 1.0
    return (A - mu) / sd, (B - mu) / sd


def r2(y, p):
    y = np.asarray(y, float); p = np.asarray(p, float)
    ss = ((y - y.mean()) ** 2).sum()
    return 1 - ((y - p) ** 2).sum() / ss if ss > 0 else np.nan


def main():
    df, chem_cols, match = load()
    is_low = df["is_low_no"].to_numpy() == 1
    print(f"样本 {len(df)}（低/无醇 {is_low.sum()}）｜化学维 {len(chem_cols)}｜目标 {len(TARGETS)}")

    # ---------------- Fix 1: 插值 vs 外推
    print("\n" + "=" * 74)
    print("Fix 1  插值（他们的协议） vs 外推（仅全醇训练）")
    rows = []
    for t in TARGETS:
        y = df[t].to_numpy(float)
        X = df[chem_cols].to_numpy(float)
        strat = df["is_low_no"].astype(str) + "_" + pd.qcut(df["overall"], 4, labels=False,
                                                            duplicates="drop").astype(str)
        for name, ctor in make_models().items():
            oof = np.full(len(df), np.nan)
            for seed in SEEDS:
                for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, strat):
                    A, B = prep_fold(X[tr], X[te])
                    m = ctor().fit(A, y[tr])
                    oof[te] = m.predict(B)
            r2_in = r2(y, oof)

            # 外推：仅全醇训练
            tr = ~is_low
            A, B = prep_fold(X[tr], X[is_low])
            m = ctor().fit(A, y[tr])
            p = m.predict(B)
            mae_ex = float(np.mean(np.abs(p - y[is_low])))
            rho_ex = stats.spearmanr(p, y[is_low]).correlation
            comp = float(np.std(p) / np.std(y[is_low])) if np.std(y[is_low]) > 0 else np.nan
            rows.append(dict(target=t, model=name, r2_interp=r2_in, mae_extrap=mae_ex,
                             spearman_extrap=rho_ex, pred_var_ratio_extrap=comp))
            print(f"  {t:13s} {name:6s} 插值R²={r2_in:+.3f} | 外推MAE={mae_ex:.3f} "
                  f"秩相关={rho_ex:+.2f} 预测/真值方差比={comp:.2f}")
    f1 = pd.DataFrame(rows)
    f1.to_csv(os.path.join(OUT, "fix1_interpolation_vs_extrapolation.csv"),
              index=False, encoding="utf-8-sig")

    print("\n  小结：插值最优 vs 外推最优")
    for t, g in f1.groupby("target"):
        best_in = g.loc[g.r2_interp.idxmax()]
        best_ex = g.loc[g.mae_extrap.idxmin()]
        print(f"    {t:13s} 插值最优={best_in.model}(R²={best_in.r2_interp:+.3f}) | "
              f"外推最优={best_ex.model}(MAE={best_ex.mae_extrap:.3f}) | "
              f"{'一致' if best_in.model == best_ex.model else '不一致 ←'}")

    # ---------------- Fix 2: 共识幅度
    print("\n" + "=" * 74)
    print("Fix 2  四族共识：方向 vs 幅度")
    cons = pd.read_csv(os.path.join(WT, "results", "q1", "stage3_cross_model_consensus.csv"))
    rows2 = []
    for t, g in cons.groupby("target"):
        gn = g["gain_mean"].to_numpy(float)
        pos = (gn > 0).mean()
        ratio = gn.max() / gn.min() if gn.min() > 0 else np.nan
        rows2.append(dict(target=t, n_models=len(gn),
                          all_positive=bool(pos == 1), direction_agree_pct=round(100 * pos, 1),
                          gain_min=float(gn.min()), gain_max=float(gn.max()),
                          gain_max_over_min=float(ratio),
                          cv_pct=float(100 * gn.std(ddof=0) / abs(gn.mean())) if gn.mean() else np.nan,
                          linear_mean=float(g[g.model.isin(["Ridge", "PLS"])].gain_mean.mean()),
                          tree_mean=float(g[g.model.isin(["LGBM", "XGB"])].gain_mean.mean())))
        r = rows2[-1]
        print(f"  {t:13s} 同向={r['direction_agree_pct']:.0f}% | 增益 {r['gain_min']:.3f}–"
              f"{r['gain_max']:.3f}（{r['gain_max_over_min']:.1f}×）| "
              f"线性均值 {r['linear_mean']:.3f} vs 树均值 {r['tree_mean']:.3f} "
              f"（{r['linear_mean']/r['tree_mean']:.1f}×）")
    pd.DataFrame(rows2).to_csv(os.path.join(OUT, "fix2_consensus_magnitude.csv"),
                               index=False, encoding="utf-8-sig")

    # ---------------- Fix 3: 归属扰动
    print("\n" + "=" * 74)
    print("Fix 3  基底粗类归属扰动检验")
    amb = []
    for r in match.itertuples():
        gap = r.top2_dist - r.top1_dist
        amb.append(dict(beer=int(r.beer), top1=r.top1_style, d1=r.top1_dist,
                        top2=r.top2_style, d2=r.top2_dist, gap=gap))
    amb = pd.DataFrame(amb).sort_values("gap")
    print("  归属置信度（按 top1–top2 距离差升序）：")
    for r in amb.itertuples():
        flag = "⚠ 近似并列" if r.gap < 0.05 else ("○ 弱支持" if r.d1 > 5 else "")
        print(f"    #{r.beer:3d} {r.top1:11s} {r.d1:6.3f} vs {r.top2:11s} {r.d2:6.3f} "
              f"差 {r.gap:6.3f} {flag}")

    base_assign = {int(r.beer): r.top1_style for r in match.itertuples()}
    X = df[chem_cols].to_numpy(float)
    beers = df["beer"].to_numpy()
    low_beers = sorted(beers[is_low].tolist())

    def shift(assign):
        idx_low = [int(np.flatnonzero(beers == b)[0]) for b in low_beers]
        styles = {assign[b] for b in low_beers}
        idx_ctl = [i for i, b in enumerate(beers)
                   if not is_low[i] and df["tasting_category_fine"].iloc[i] in styles]
        a = np.nanmean(X[idx_low], axis=0)
        b = np.nanmean(X[idx_ctl], axis=0)
        return a - b, len(idx_ctl)

    base, n_ctl = shift(base_assign)
    print(f"\n  基线：对照 {n_ctl} 款，230 维（含派生前）偏移向量已算")
    flips = {}
    for r in amb.itertuples():
        if r.gap < 0.05:
            flips[int(r.beer)] = r.top2
    print(f"  近似并列需扰动的样本：{flips}")

    rows3 = []
    combos = [{b: s} for b, s in flips.items()]
    if len(flips) > 1:
        combos.append(dict(flips))
    for combo in combos:
        assign = dict(base_assign); assign.update(combo)
        d, nc = shift(assign)
        ok = np.isfinite(base) & np.isfinite(d)
        rho = stats.spearmanr(base[ok], d[ok]).correlation
        top20 = set(np.argsort(-np.abs(base))[:20]); top20p = set(np.argsort(-np.abs(d))[:20])
        top70 = set(np.argsort(-np.abs(base))[:70]); top70p = set(np.argsort(-np.abs(d))[:70])
        rows3.append(dict(perturb=",".join(f"#{b}->{s}" for b, s in combo.items()),
                          n_ctl=nc, spearman_vs_base=float(rho),
                          jaccard_top20=len(top20 & top20p) / len(top20 | top20p),
                          jaccard_top70=len(top70 & top70p) / len(top70 | top70p),
                          overlap_top20=len(top20 & top20p),
                          overlap_top70=len(top70 & top70p)))
        r = rows3[-1]
        print(f"    {r['perturb']:42s} ρ={r['spearman_vs_base']:.4f} | "
              f"Top20 重合 {r['overlap_top20']}/20 (J={r['jaccard_top20']:.2f}) | "
              f"Top70 重合 {r['overlap_top70']}/70 (J={r['jaccard_top70']:.2f})")
    pd.DataFrame(rows3).to_csv(os.path.join(OUT, "fix3_assignment_perturbation.csv"),
                               index=False, encoding="utf-8-sig")

    print(f"\n输出目录：{OUT}")


if __name__ == "__main__":
    main()
