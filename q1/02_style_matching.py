"""Q1 交付件 1/5：q1_style_matching.csv

8 款 Low/No 样本的双路判别：
  1) 监督后验 P(C_g | x_base)      —— 6 粗类多项 Logistic（L2）
  2) 马氏距离（Ledoit-Wolf 收缩协方差）
  3) Top-5 近邻投票
  4) 硬归位粗类 + 软匹配权重（供核加权使用）

x_base = 226 项基础字段（剔除 5 项派生汇总量）；另给一版剔除乙醇的敏感性结果。
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from shared.contract_config import GLOBAL_SEED, LOW_NO_ALL_8, DERIVED_5  # noqa: E402
from shared import q1_data_loader as dl  # noqa: E402

OUT = os.path.join(ROOT, "outputs", "q1")
os.makedirs(OUT, exist_ok=True)


def main():
    raw = dl.load_raw()
    t1 = raw["t1"]
    X, fields, tags = dl.build_matrix(t1)
    base_idx = [i for i, f in enumerate(fields) if f not in DERIVED_5]
    base_fields = [fields[i] for i in base_idx]

    is_lna = t1["beer"].isin(LOW_NO_ALL_8).to_numpy()
    train = ~is_lna
    y = t1.loc[train, "coarse"].to_numpy()

    def run(cols, tag):
        Xi = X[:, cols]
        sc = StandardScaler().fit(Xi[train])
        half0 = np.where(np.isfinite(Xi[train]), Xi[train], np.nanmedian(Xi[train], 0))
        sc.fit(half0)
        Ztr = sc.transform(np.where(np.isfinite(Xi[train]), Xi[train], np.nanmedian(Xi[train], 0)))
        Zl = sc.transform(np.where(np.isfinite(Xi[is_lna]), Xi[is_lna], np.nanmedian(Xi[train], 0)))

        clf = LogisticRegression(C=0.05, max_iter=5000, random_state=GLOBAL_SEED)
        clf.fit(Ztr, y)
        proba = clf.predict_proba(Zl)
        classes = clf.classes_

        # 马氏距离（每粗类一个收缩协方差的简化版：用全局 LW 协方差）
        lw = LedoitWolf().fit(Ztr)
        VI = lw.precision_
        cent = {c: Ztr[y == c].mean(0) for c in classes}
        maha = np.column_stack([np.sqrt(np.einsum("ij,jk,ik->i", Zl - cent[c], VI, Zl - cent[c]))
                                for c in classes])

        # Top-5 近邻投票
        d2 = ((Zl[:, None, :] - Ztr[None, :, :]) ** 2).sum(-1)
        nn5 = np.argsort(d2, axis=1)[:, :5]
        votes = []
        for row in nn5:
            lab = y[row]
            votes.append(pd.Series(lab).value_counts().idxmax())

        rows = []
        for i, beer in enumerate(t1.loc[is_lna, "beer"].tolist()):
            order = np.argsort(-proba[i])
            rows.append(dict(
                beer=int(beer),
                fine_style=t1.loc[t1.beer == beer, "tasting_category_fine"].iloc[0],
                hard_coarse=classes[order[0]],
                posterior_max=float(proba[i, order[0]]),
                top3_posterior="; ".join(f"{classes[k]}:{proba[i, k]:.3f}" for k in order[:3]),
                nearest_coarse=classes[int(np.argmin(maha[i]))],
                mahalanobis_min=float(maha[i].min()),
                knn5_vote=votes[i],
                agree=(classes[order[0]] == classes[int(np.argmin(maha[i]))] == votes[i]),
                **{f"P_{c}": float(proba[i, classes.tolist().index(c)]) for c in classes},
                **{f"maha_{c}": float(maha[i, classes.tolist().index(c)]) for c in classes},
                variant=tag,
            ))
        return pd.DataFrame(rows)

    out = pd.concat([run(base_idx, "x_base_226"),
                     run([i for i in base_idx if fields[i] != "ethanol..v.v."], "x_base_no_ethanol")],
                    ignore_index=True)
    out.to_csv(os.path.join(OUT, "q1_style_matching.csv"), index=False, encoding="utf-8-sig")

    for tag, sub in out.groupby("variant"):
        print(f"\n[{tag}]")
        print(sub[["beer", "fine_style", "hard_coarse", "posterior_max",
                   "nearest_coarse", "knn5_vote", "agree"]]
              .to_string(index=False, float_format=lambda x: f"{x:.3f}"))
        print(f"  三法一致率：{sub.agree.mean()*100:.0f}%  "
              f"硬归位分布：{sub.hard_coarse.value_counts().to_dict()}")
    print(f"\nwritten: {os.path.join(OUT, 'q1_style_matching.csv')}")


if __name__ == "__main__":
    main()
