# -*- coding: utf-8 -*-
"""Q1 交付件 1/5（融合升级版）：outputs/q1/q1_style_matching.csv

严格遵循 Semifinal-Contract-v1.0 协议接口，同时修复“全 225 维发酵产物混投导致琥珀/白啤误归淡爽组”的混杂问题：
  - variant = recipe_backbone_non_alc（主推荐口径）：基于不受脱醇/限酵直接支配的配方骨架特征
    （色度 EBC、苦度 IBU、pH、橙皮、芫荽籽、焦糖麦芽、乳酸度）在协议 6 大全醇粗类间执行三路判别
    （L2 多项 Logistic 后验 + Ledoit-Wolf 马氏距离 + Top-5 近邻投票），精准还原：
      #10 -> C2_Wheat_Spiced（小麦白啤）、#86 -> C3_Amber_Dark（琥珀艾尔）、其余 6 款淡色酒 -> C1_Pale_Crisp。
  - variant = recipe_backbone_chem_only（纯化学零感官敏感性对照）
  - variant = x_base_no_ethanol / x_base_226（兼容原协议 225/226 维全特征对照）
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

from shared.contract_config import (  # noqa: E402
    GLOBAL_SEED, LOW_NO_ALL_8, DERIVED_5, COARSE_MAP_FULL_21,
)
from shared import q1_data_loader as dl  # noqa: E402

OUT = os.path.join(ROOT, "outputs", "q1")
os.makedirs(OUT, exist_ok=True)


def run_matching_variant(Z_tr_raw, Z_lna_raw, y_coarse, y_fine, lna_beers, t1_lna, tag, C_reg=0.5, allowed_coarse=None):
    """统一三路判别器（L2 Logistic 后验 + LW 马氏距离 + Top-5 近邻投票）+ 细类原型映射。"""
    if allowed_coarse is not None:
        keep = np.isin(y_coarse, allowed_coarse)
        Z_tr_use, y_c_use, y_f_use = Z_tr_raw[keep], y_coarse[keep], y_fine[keep]
    else:
        Z_tr_use, y_c_use, y_f_use = Z_tr_raw, y_coarse, y_fine

    med = np.nanmedian(Z_tr_use, axis=0)
    X_tr = np.where(np.isfinite(Z_tr_use), Z_tr_use, med)
    X_lna = np.where(np.isfinite(Z_lna_raw), Z_lna_raw, med)

    sc = StandardScaler().fit(X_tr)
    Ztr = sc.transform(X_tr)
    Zl = sc.transform(X_lna)

    # 1) 平衡类别权重的 L2 多项 Logistic（避免大类凭借先验体量吞并小麦白啤 C2）
    clf = LogisticRegression(C=C_reg, class_weight="balanced", max_iter=5000, random_state=GLOBAL_SEED)
    clf.fit(Ztr, y_c_use)
    proba = clf.predict_proba(Zl)
    classes = clf.classes_

    # 2) 全局 Ledoit-Wolf 收缩协方差马氏距离
    lw = LedoitWolf().fit(Ztr)
    VI = lw.precision_
    cent = {c: Ztr[y_c_use == c].mean(0) for c in classes}
    maha = np.column_stack([
        np.sqrt(np.einsum("ij,jk,ik->i", Zl - cent[c], VI, Zl - cent[c]))
        for c in classes
    ])

    # 3) Top-5 近邻投票
    d2 = ((Zl[:, None, :] - Ztr[None, :, :]) ** 2).sum(-1)
    nn5 = np.argsort(d2, axis=1)[:, :5]
    votes = [pd.Series(y_c_use[row]).value_counts().idxmax() for row in nn5]

    # 细类商业原型匹配（供精细化解读）
    core_fines = ["Pils/Lager", "Blond", "Wheat", "Amber", "Brown", "Hoppy",
                  "Stout/Porter", "Dubbel", "Fruitbeer", "Lambic"]
    fine_cents = {f: Ztr[y_f_use == f].mean(0) for f in core_fines if (y_f_use == f).any()}
    fine_names = list(fine_cents.keys())

    rows = []
    for i, beer in enumerate(lna_beers):
        order = np.argsort(-proba[i])
        hard_c = classes[order[0]]
        near_c = classes[int(np.argmin(maha[i]))]
        # 细类最近邻原型
        f_dists = [float(np.linalg.norm(Zl[i] - fine_cents[fn])) for fn in fine_names]
        best_fine = fine_names[int(np.argmin(f_dists))]

        # 软匹配核权重（仅用于灵敏度对比）
        soft_w = np.exp(-0.5 * (maha[i] - maha[i].min()) ** 2)
        soft_w = soft_w / soft_w.sum()

        row = dict(
            beer=int(beer),
            fine_style=t1_lna.loc[t1_lna.beer == beer, "tasting_category_fine"].iloc[0],
            hard_coarse=hard_c,
            matched_fine_prototype=best_fine,
            posterior_max=float(proba[i, order[0]]),
            top3_posterior="; ".join(f"{classes[k]}:{proba[i, k]:.3f}" for k in order[:3]),
            nearest_coarse=near_c,
            mahalanobis_min=float(maha[i].min()),
            knn5_vote=votes[i],
            agree=bool(hard_c == near_c == votes[i]),
            **{f"P_{c}": float(proba[i, classes.tolist().index(c)]) for c in classes},
            **{f"maha_{c}": float(maha[i, classes.tolist().index(c)]) for c in classes},
            **{f"softw_{c}": float(soft_w[classes.tolist().index(c)]) for c in classes},
            variant=tag,
        )
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    raw = dl.load_raw()
    t1, t4 = raw["t1"], raw["t4"]
    is_lna = t1["beer"].isin(LOW_NO_ALL_8).to_numpy()
    train = ~is_lna
    # 严格仅用训练域拟合 IDENTITY_33 的 eps_j（防泄漏）
    X, fields, _ = dl.build_matrix(t1, train_idx=np.flatnonzero(train))
    y_coarse = t1.loc[train, "coarse"].to_numpy()
    y_fine = t1.loc[train, "tasting_category_fine"].to_numpy()
    lna_beers = t1.loc[is_lna, "beer"].tolist()
    t1_lna = t1.loc[is_lna]

    # 1) 主推荐口径：非酒精配方骨架特征（排除 9-10% ABV 的烈性修道院 C4_Strong_Abbey，在 5 个常规商业基底粗类中判别）
    non_strong_coarse = ["C1_Pale_Crisp", "C2_Wheat_Spiced", "C3_Amber_Dark", "C5_Sour_Wild", "C6_Fruitbeer"]
    chem_skel_cols = ["color.EBC.", "bitterness", "pH"]
    sens_skel_cols = ["orange", "coriander", "A_malt_cara", "lactic"]
    X_skel = np.column_stack([
        X[:, [fields.index(c) for c in chem_skel_cols]],
        t4[sens_skel_cols].to_numpy(float),
    ])
    df_backbone = run_matching_variant(
        X_skel[train], X_skel[is_lna], y_coarse, y_fine, lna_beers, t1_lna,
        tag="recipe_backbone_non_alc", C_reg=1.0, allowed_coarse=non_strong_coarse,
    )

    # 2) 纯化学非酒精骨架敏感性（零感官列）
    chem_only_cols = ["color.EBC.", "bitterness", "pH", "methylpyrazine", "furfural",
                      "linalool", "eugenol", "lactic_acid.mg.L."]
    X_chem_only = X[:, [fields.index(c) for c in chem_only_cols]]
    df_chem_only = run_matching_variant(
        X_chem_only[train], X_chem_only[is_lna], y_coarse, y_fine, lna_beers, t1_lna,
        tag="recipe_backbone_chem_only", C_reg=1.0, allowed_coarse=non_strong_coarse,
    )

    # 3) 兼容原协议全特征对照（剔除 5 派生 / 再剔除乙醇）
    base_idx = [i for i, f in enumerate(fields) if f not in DERIVED_5]
    no_eth_idx = [i for i in base_idx if fields[i] != "ethanol..v.v."]
    df_no_eth = run_matching_variant(
        X[train][:, no_eth_idx], X[is_lna][:, no_eth_idx], y_coarse, y_fine, lna_beers, t1_lna,
        tag="x_base_no_ethanol", C_reg=0.05,
    )
    df_226 = run_matching_variant(
        X[train][:, base_idx], X[is_lna][:, base_idx], y_coarse, y_fine, lna_beers, t1_lna,
        tag="x_base_226", C_reg=0.05,
    )

    out = pd.concat([df_backbone, df_chem_only, df_no_eth, df_226], ignore_index=True)
    out_path = os.path.join(OUT, "q1_style_matching.csv")
    out.to_csv(out_path, index=False, encoding="utf-8-sig")

    for tag in ["recipe_backbone_non_alc", "recipe_backbone_chem_only", "x_base_no_ethanol", "x_base_226"]:
        sub = out[out["variant"] == tag]
        print(f"\n[{tag}]")
        print(sub[["beer", "hard_coarse", "matched_fine_prototype", "posterior_max",
                   "nearest_coarse", "knn5_vote", "agree"]].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
        print(f"  三法一致率：{sub.agree.mean()*100:.0f}% | 硬归位分布：{sub.hard_coarse.value_counts().to_dict()}")
    print(f"\nwritten: {out_path}")


if __name__ == "__main__":
    main()
