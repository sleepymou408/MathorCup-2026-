"""Q1 交付件 3/5：q1_shap_mediation.csv

两部分（同一文件的 panel 列区分）：

panel = shap_ledger
    核心缺陷感官的逐化合物 / 逐社区 SHAP 失分账本。
    模型：Ridge 线性代理，**只在 C1_Pale_Crisp 全醇对照 73 款上拟合**（无泄漏）。
    线性模型的 Shapley 值有闭式解 φ_j = w_j (x_j − E[x_j])，精确、无采样误差，
    不需要 LightGBM/XGBoost（树模型无法外推到低/无醇的乙醇区，见 COMPLIANCE.md §3）。
    目标维度同时覆盖 4.csv（附件4 标准化单位）与 7.csv（论坛评论描述符）。

panel = mediation
    3 条机理路径的 Bootstrap 直接/间接效应：
      酯类路径      M = Σ酯类浓度      Y = aftertaste
      醇-甘油路径   M = Σ高级醇+甘油   Y = body
      糖酸路径(糖)  M = 残糖 GFS       Y = sweetness
      糖酸路径(酸)  M = 总酸          Y = acidity
    采用乘积系数法：a = M~X，b/c' = Y~X+M，indirect = a·b。
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from shared.contract_config import (  # noqa: E402
    GLOBAL_SEED, LOG10_37, LOW_NO_ALL_8, RUBRIC_BLOCKS,
)
from shared import q1_data_loader as dl  # noqa: E402

OUT = os.path.join(ROOT, "outputs", "q1")
SHARED = os.path.join(ROOT, "shared")
os.makedirs(OUT, exist_ok=True)

NBOOT = 2000
ALPHA = 300.0

# 4.csv 的核心缺陷 / 受损维度
TARGETS_4 = RUBRIC_BLOCKS["faults_6"] + ["body", "aftertaste", "overall", "A_esters_all"]
# 7.csv 的缺陷与口感描述符（palate 通道为主，aroma 通道补挥发性缺陷）
TARGETS_7 = ["palate_diacetyl", "palate_stale", "palate_estery", "palate_aftertaste",
             "palate_alcohol", "palate_metallic", "aroma_diacetyl", "aroma_stale",
             "aroma_estery", "aroma_solvent", "aroma_cardboard", "aroma_cabbage"]


def phys(x, field):
    return 10.0 ** x if field in LOG10_37 else x


def load_community_map(fields):
    """社区映射：优先用 Q1 扁平版；否则从 Q2 的富结构 node_to_comm 派生。

    合并 Q2 分支后，shared/louvain_communities_231.json 改为 Q2 的富元数据格式
    （node_to_comm 以列序号为键），故此处做一层适配，保证两条线共用同一份社区划分。
    """
    flat = os.path.join(SHARED, "louvain_communities_q1_flat.json")
    if os.path.exists(flat):
        return json.load(open(flat, encoding="utf-8"))
    rich = json.load(open(os.path.join(SHARED, "louvain_communities_231.json"), encoding="utf-8"))
    if isinstance(rich, dict) and "node_to_comm" in rich:
        n2c = rich["node_to_comm"]
        iso = set(int(i) for i in rich.get("isolated_indices", []))
        m = {f: ("isolated" if i in iso else f"C{n2c[str(i)]}")
             for i, f in enumerate(fields) if str(i) in n2c}
        for i, f in enumerate(fields):
            m.setdefault(f, "isolated")
        return m
    return rich


def main():
    raw = dl.load_raw()
    t1, t4, t7 = raw["t1"], raw["t4"], raw["t7"]
    X, fields, tags = dl.build_matrix(t1)
    is_lna, ctl = dl.cohort(t1, "C1")
    com = load_community_map(fields)

    # 折内 eps：本脚本的"训练折"= 全醇对照 73 款
    train_idx = np.flatnonzero(ctl)
    colmed = np.nanmedian(X[ctl], axis=0)
    X_tr = np.where(np.isfinite(X[ctl]), X[ctl], colmed)
    X_lna_r = X[is_lna]
    X_lna = np.where(np.isfinite(X_lna_r), X_lna_r, colmed)

    mu, sd = X_tr.mean(0), X_tr.std(0)
    sd[sd <= 0] = 1
    Z_tr = (X_tr - mu) / sd
    Z_lna = (X_lna - mu) / sd
    print(f"训练域：C1_Pale_Crisp 全醇 {int(ctl.sum())} 款；被解释样本：低/无醇 {int(is_lna.sum())} 款")
    print(f"化学维 {len(fields)}；4.csv 目标 {len(TARGETS_4)}；7.csv 目标 {len(TARGETS_7)}")

    rows = []

    def ledger(target, source, y_all):
        """在一个感官目标上做线性闭式 SHAP，写入 rows。"""
        y_tr = y_all[ctl]
        if not np.isfinite(y_tr).all() or np.ptp(y_tr) == 0:
            print(f"  [skip] {target}: 训练域内无变异")
            return
        ym, ys = y_tr.mean(), y_tr.std()
        if ys <= 0:
            print(f"  [skip] {target}: 标准差为 0")
            return
        m = Ridge(alpha=ALPHA).fit(Z_tr, (y_tr - ym) / ys)
        # 闭式 Shapley：φ_j = w_j * z_j * ys  （相对训练均值的偏离，回到原始单位）
        phi = m.coef_[None, :] * Z_lna * ys           # (8, 231)
        phi_mean = phi.mean(0)
        signsame = (np.sign(phi) == np.sign(phi_mean)[None, :]).mean(0)
        total_abs = np.abs(phi_mean).sum()
        pred_gap = phi_mean.sum()
        obs_gap = np.nanmean(y_all[is_lna]) - y_tr.mean()

        # 去除乙醇后的口径（乙醇是分组定义变量，其贡献属同义反复）
        eth_j = fields.index("ethanol..v.v.")
        phi_ex = phi_mean.copy()
        phi_ex[eth_j] = 0.0
        total_abs_ex = np.abs(phi_ex).sum()
        order_ex = np.argsort(-np.abs(phi_ex))
        rank_ex = {int(j): r for r, j in enumerate(order_ex, 1)}

        # 逐社区汇总
        com_sum = {}
        for j, f in enumerate(fields):
            c = com.get(f, "unassigned")
            com_sum.setdefault(c, []).append(phi_mean[j])
        com_abs = {c: np.abs(v).sum() for c, v in com_sum.items()}
        tot_com = sum(com_abs.values())
        agree = bool(np.sign(pred_gap) == np.sign(obs_gap))

        for rank, j in enumerate(np.argsort(-np.abs(phi_mean))[:40], 1):
            rows.append(dict(panel="shap_ledger", source_table=source, target=target,
                             entity_type="compound", entity=fields[j],
                             community=com.get(fields[j], "unassigned"),
                             shap_mean=float(phi_mean[j]),
                             shap_abs_mean=float(abs(phi_mean[j])),
                             shap_share_pct=float(100 * abs(phi_mean[j]) / total_abs) if total_abs else np.nan,
                             shap_share_pct_ex_ethanol=float(100 * abs(phi_mean[j]) / total_abs_ex) if total_abs_ex else np.nan,
                             rank=rank, rank_ex_ethanol=rank_ex[j],
                             sign_consistency=float(signsame[j]),
                             model_scope="C1_Pale_Crisp_full_alcohol_only",
                             model_agreement=agree,
                             pred_gap=float(pred_gap), obs_gap=float(obs_gap),
                             gap_abs_error=float(abs(pred_gap - obs_gap))))
        for c, v in sorted(com_sum.items(), key=lambda kv: -com_abs[kv[0]]):
            rows.append(dict(panel="shap_ledger", source_table=source, target=target,
                             entity_type="community", entity=c, community=c,
                             shap_mean=float(np.sum(v)),
                             shap_abs_mean=float(com_abs[c]),
                             shap_share_pct=float(100 * com_abs[c] / tot_com) if tot_com else np.nan,
                             shap_share_pct_ex_ethanol=np.nan,
                             rank=np.nan, rank_ex_ethanol=np.nan,
                             sign_consistency=np.nan,
                             model_scope="C1_Pale_Crisp_full_alcohol_only",
                             model_agreement=agree,
                             pred_gap=float(pred_gap), obs_gap=float(obs_gap),
                             gap_abs_error=float(abs(pred_gap - obs_gap))))
        top_ex = fields[int(order_ex[0])]
        print(f"  [{source}] {target:16s} R²={m.score(Z_tr,(y_tr-ym)/ys):+.3f} "
              f"pred={pred_gap:+.3f} obs={obs_gap:+.3f} {'✓' if agree else '✗方向相反'} "
              f"| 首位={fields[int(np.argmax(np.abs(phi_mean)))]:22s} 去乙醇首位={top_ex}")

    print("\n=== SHAP 账本（闭式线性 Shapley）===")
    for t in TARGETS_4:
        if t in t4.columns:
            ledger(t, "4.csv", t4[t].to_numpy(float))
    for t in TARGETS_7:
        if t in t7.columns:
            ledger(t, "7.csv", t7[t].to_numpy(float))

    # ============================================================ 中介分析
    print("\n=== 3 路径 Bootstrap 中介（间接 = a·b） ===")
    P = {f: phys(X[:, fields.index(f)], f) for f in fields}
    acet = ["ethyl_acetate", "isopentyl_acetate", "isobutyl_acetate", "phenethyl_acetate"]
    fat = ["ethyl.butyrate", "ethyl_hexanoate", "ethyl_octanoate", "ethyl.decanoate"]
    fat = [f for f in fat if f in fields]
    ester_idx = np.log10(np.maximum(
        np.sum([P[f] for f in (acet + fat) if f in fields], axis=0), 1e-12))
    fusel = [f for f in ["isoamyl_alcohol", "isobutanol", "X1.propanol", "phenethyl_alcohol"] if f in fields]
    fg_idx = np.log10(np.maximum(
        np.sum([P[f] for f in fusel], axis=0) + P["glycerol"], 1e-12))
    sugar = X[:, fields.index("GFS")]
    acid = np.where(np.isfinite(X[:, fields.index("acids_sum")]),
                    X[:, fields.index("acids_sum")],
                    np.nanmedian(X[:, fields.index("acids_sum")]))

    PATHS = [
        ("酯类路径", ester_idx, "aftertaste"),
        ("醇-甘油路径", fg_idx, "body"),
        ("糖酸路径(糖)", sugar, "sweetness"),
        ("糖酸路径(酸)", acid, "acidity"),
    ]
    rng = np.random.default_rng(GLOBAL_SEED)
    ctl_idx = np.flatnonzero(ctl)
    lna_idx = np.flatnonzero(is_lna)
    for name, M, yname in PATHS:
        if yname not in t4.columns:
            print(f"  [skip] {name}: 缺少目标 {yname}")
            continue
        Yv = t4[yname].to_numpy(float)
        Xg = is_lna.astype(float)

        def decomp(idx_l, idx_c):
            m_ = M[idx_l], M[idx_c]
            y_ = Yv[idx_l], Yv[idx_c]
            a = m_[0].mean() - m_[1].mean()
            mm = (m_[0].mean() * len(m_[0]) + m_[1].mean() * len(m_[1])) / (len(m_[0]) + len(m_[1]))
            # Y ~ X + M 的 OLS（两元回归，解析解）
            x1 = np.concatenate([np.ones(len(idx_l)), np.ones(len(idx_c))])
            x2 = np.concatenate([np.ones(len(idx_l)), np.zeros(len(idx_c))])
            x3 = np.concatenate([m_[0], m_[1]])
            yv = np.concatenate([y_[0], y_[1]])
            D = np.column_stack([x1, x2, x3])
            beta = np.linalg.lstsq(D, yv, rcond=None)[0]
            c_prime, b = beta[1], beta[2]
            c_tot = y_[0].mean() - y_[1].mean()
            return a, b, c_tot, c_prime, a * b

        a, b, c_tot, c_prime, indirect = decomp(lna_idx, ctl_idx)
        boot = []
        for _ in range(NBOOT):
            il = rng.choice(lna_idx, len(lna_idx), True)
            ic = rng.choice(ctl_idx, len(ctl_idx), True)
            try:
                aa, bb, cc, cp, ind = decomp(il, ic)
                boot.append((aa, bb, cc, cp, ind))
            except Exception:
                continue
        boot = np.array(boot)
        ci = lambda k: (float(np.percentile(boot[:, k], 2.5)), float(np.percentile(boot[:, k], 97.5)))
        prop = indirect / c_tot if c_tot else np.nan
        prop_boot = boot[:, 4] / boot[:, 2]
        prop_ci = (float(np.nanpercentile(prop_boot, 2.5)), float(np.nanpercentile(prop_boot, 97.5)))
        print(f"  {name:12s} Y={yname:12s} a={a:+.4f} b={b:+.4f} "
              f"间接={indirect:+.4f} 直接={c_prime:+.4f} 总={c_tot:+.4f} "
              f"中介比例={prop:.2%} CI95=[{prop_ci[0]:.2%},{prop_ci[1]:.2%}]")
        rows.append(dict(panel="mediation", source_table="4.csv", target=yname,
                         entity_type="pathway", entity=name, community="",
                         shap_mean=np.nan, shap_abs_mean=np.nan, shap_share_pct=100 * prop,
                         sign_consistency=np.nan, rank=np.nan,
                         model_scope="product_of_coefficients_bootstrap2000",
                         pred_gap=np.nan, obs_gap=float(c_tot),
                         a_path=float(a), b_path=float(b), c_total=float(c_tot),
                         c_prime=float(c_prime), indirect=float(indirect),
                         indirect_ci_lo=ci(4)[0], indirect_ci_hi=ci(4)[1],
                         prop_mediated=float(prop),
                         prop_ci_lo=prop_ci[0], prop_ci_hi=prop_ci[1]))

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "q1_shap_mediation.csv"), index=False, encoding="utf-8-sig")
    print(f"\nrows={len(df)}  written: {os.path.join(OUT, 'q1_shap_mediation.csv')}")

    # 摘要：每目标的首位来源
    led = df[(df.panel == "shap_ledger") & (df.entity_type == "community")].copy()
    led = led.sort_values(["source_table", "target", "shap_share_pct"], ascending=[True, True, False])
    print("\n各目标的社区贡献首位（share%）：")
    for (s, t), g in led.groupby(["source_table", "target"]):
        top = g.iloc[0]
        print(f"  {s:7s} {t:18s} {top.entity:6s} {top.shap_share_pct:5.1f}%  "
              f"(pred_gap={top.pred_gap:+.3f}, obs_gap={top.obs_gap:+.3f})")


if __name__ == "__main__":
    main()
