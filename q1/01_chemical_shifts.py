"""Q1 交付件 2/5：q1_chemical_shifts.csv（按团队协议 v1.0 重建）。

口径变化（相对此前自建版本）：
- 粗类内比较改用协议 §3 的 C1_Pale_Crisp（73 款），Low/No 8 款为其基底粗类成员
- 尺度改用协议台账：37 log10 原样 / 33 identity 做 log10(max(x,0)+eps) / 161 原表
- 增加 n=6 严苛无醇灵敏度列（LOW_NO_STRICT_6）
- 追加 4 项掩蔽比值 + 9 大社区汇总
- 种子统一 GLOBAL_SEED=2026
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from shared.contract_config import (  # noqa: E402
    GLOBAL_SEED, LOG10_37, LOW_NO_ALL_8, LOW_NO_STRICT_6, DERIVED_5,
)
from shared import q1_data_loader as dl  # noqa: E402

OUT = os.path.join(ROOT, "outputs", "q1")
SHARED = os.path.join(ROOT, "shared")
os.makedirs(OUT, exist_ok=True)
NPERM = 2000


def hedge(a, b):
    na, nb = len(a), len(b)
    if na < 3 or nb < 4:
        return np.nan
    sp = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    return (a.mean() - b.mean()) / sp * (1 - 3 / (4 * (na + nb) - 9)) if sp > 0 else np.nan


def bh(p):
    p = np.asarray(p, float)
    q = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    if not ok.any():
        return q
    v = p[ok]
    o = np.argsort(v)
    n = v.size
    r = np.minimum.accumulate((v[o] * n / (np.arange(n) + 1))[::-1])[::-1]
    out = np.empty(n)
    out[o] = np.clip(r, 0, 1)
    q[ok] = out
    return q


def communities():
    """9 大社区 + 15 孤立节点的 field→label 扁平映射，落盘供团队共享。

    合并 Q2 分支后，`shared/louvain_communities_231.json` 是 Q2 的富元数据格式
    （含 node_to_comm、modularity 等），且初赛归档 A2600718/ 已移出工作区。
    因此按以下优先级取映射：
      1) 已有的扁平版 louvain_communities_q1_flat.json（直接复用）
      2) 从 Q2 富结构 node_to_comm 派生（列序号 → 社区）
      3) 初赛 network_nodes.csv（仅当该归档仍在工作区）
    """
    flat_path = os.path.join(SHARED, "louvain_communities_q1_flat.json")
    if os.path.exists(flat_path):
        m = json.load(open(flat_path, encoding="utf-8"))
        print(f"  社区映射（复用扁平版）：{len(m)} 字段")
        return m

    rich_path = os.path.join(SHARED, "louvain_communities_231.json")
    if os.path.exists(rich_path):
        rich = json.load(open(rich_path, encoding="utf-8"))
        if isinstance(rich, dict) and "node_to_comm" in rich:
            fields = dl.chem_fields()
            n2c = rich["node_to_comm"]
            # node_to_comm 覆盖全部 231 项，孤立节点须按 isolated_indices 强制标注
            iso = set(int(i) for i in rich.get("isolated_indices", []))
            m = {f: ("isolated" if i in iso else f"C{n2c[str(i)]}")
                 for i, f in enumerate(fields) if str(i) in n2c}
            for i, f in enumerate(fields):
                m.setdefault(f, "isolated")
            with open(flat_path, "w", encoding="utf-8") as fh:
                json.dump(m, fh, ensure_ascii=False, indent=1)
            n_com = len({v for v in m.values() if v != "isolated"})
            print(f"  社区映射（由 Q2 node_to_comm 派生，按 isolated_indices 剔除孤立）："
                  f"{len(m)} 字段，{n_com} 个非孤立社区，"
                  f"{sum(1 for v in m.values() if v=='isolated')} 个孤立节点")
            return m

    p = os.path.join(ROOT, "A2600718", "A2600718附件", "复现工程", "outputs",
                     "q2_retrain_v2", "network_nodes.csv")
    if not os.path.exists(p):
        raise FileNotFoundError(
            "找不到社区映射来源：既无 louvain_communities_q1_flat.json，"
            "也无含 node_to_comm 的 louvain_communities_231.json，"
            "且初赛归档 A2600718/ 不在工作区。")
    nodes = pd.read_csv(p)
    m = {r.field: (r.group if str(r.group).startswith("M") else "isolated")
         for r in nodes.itertuples()}
    with open(flat_path, "w", encoding="utf-8") as fh:
        json.dump(m, fh, ensure_ascii=False, indent=1)
    n_com = len({v for v in m.values() if v != "isolated"})
    print(f"  社区映射（初赛 network_nodes）：{len(m)} 字段，{n_com} 个非孤立社区，"
          f"{sum(1 for v in m.values() if v=='isolated')} 个孤立节点")
    return m


def main():
    raw = dl.load_raw()
    t1, t4 = raw["t1"], raw["t4"]
    X, fields, tags = dl.build_matrix(t1)
    M, C = dl.masks(t1, fields)
    is_lna, ctl = dl.cohort(t1, "C1")
    strict6 = t1["beer"].isin(LOW_NO_STRICT_6).to_numpy()
    print(f"口径：Low/No {is_lna.sum()} 款  vs  C1_Pale_Crisp 全醇 {ctl.sum()} 款"
          f"（粗类共 {(is_lna | ctl).sum()} 款）")
    print(f"真实缺失 {int(M.sum())} 处；LOD 左删失 {int(C.sum())} 处")

    com = communities()
    fam = is_lna | ctl
    Xf = X[fam]
    n_lna = int(is_lna.sum())
    fam_beers = t1.loc[fam, "beer"].tolist()

    # ---- 置换零分布（向量化：一次抽 8 个伪低醇，算全列均值差）
    rng = np.random.default_rng(GLOBAL_SEED)
    obs = np.nanmean(Xf[is_lna[fam]], axis=0) - np.nanmean(Xf[ctl[fam]], axis=0)
    null = np.empty((NPERM, len(fields)))
    for i in range(NPERM):
        idx = rng.choice(len(Xf), n_lna, replace=False)
        m = np.zeros(len(Xf), bool)
        m[idx] = True
        null[i] = np.nanmean(Xf[m], axis=0) - np.nanmean(Xf[~m], axis=0)
    p_perm = (1 + (np.abs(null) >= np.abs(obs)).sum(axis=0)) / (NPERM + 1)

    rows = []
    for j, f in enumerate(fields):
        a = X[is_lna, j][np.isfinite(X[is_lna, j])]
        b = X[ctl, j][np.isfinite(X[ctl, j])]
        a6 = X[strict6, j][np.isfinite(X[strict6, j])]
        fold = (10.0 ** obs[j]) if (f in LOG10_37 and np.isfinite(obs[j])) else np.nan
        rows.append(dict(
            field=f, scale_tag=tags[f], in_derived=f in DERIVED_5,
            community=com.get(f, "unassigned"),
            mean_lna=a.mean(), mean_ctl=b.mean(), mean_diff=obs[j],
            geometric_fold=fold,
            hedges_g=hedge(a, b), hedges_g_strict6=hedge(a6, b),
            perm_p=p_perm[j],
            n_lna=len(a), n_ctl=len(b),
        ))
    df = pd.DataFrame(rows)
    df["bh_q"] = bh(df["perm_p"])

    # ---- 4 项掩蔽比值（协议要求）
    def phys(f):
        j = fields.index(f)
        return 10.0 ** X[:, j] if f in LOG10_37 else X[:, j]

    acet = [f for f in ["ethyl_acetate", "isopentyl_acetate", "isobutyl_acetate",
                        "phenethyl_acetate"] if f in fields]
    fat = [f for f in ["ethyl.butyrate", "ethyl_hexanoate", "ethyl_octanoate",
                       "ethyl_decanoate"] if f in fields]
    fusel = [f for f in ["isoamyl_alcohol", "isobutanol", "X1.propanol",
                         "phenethyl_alcohol"] if f in fields]
    RATIOS = {
        "ratio_acetaldehyde_to_acetate_esters": (["acetaldehyde"], acet),
        "ratio_acetaldehyde_to_total_esters": (["acetaldehyde"], acet + fat),
        "ratio_fusel_to_ester": (fusel, acet + fat),
        "ratio_residual_sugar_to_ethanol": (["GFS"], ["ethanol..v.v."]),
    }
    rat_rows = []
    for name, (num, den) in RATIOS.items():
        nv = np.sum([phys(k) for k in num], axis=0)
        dv = np.sum([phys(k) for k in den], axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            r = np.log10(nv / dv)
        r = np.where(np.isfinite(r), r, np.nan)
        a, b = r[is_lna], r[ctl]
        a, b = a[np.isfinite(a)], b[np.isfinite(b)]
        rat_rows.append(dict(field=name, scale_tag="ratio(log10)", in_derived=False,
                             community="ratio", mean_lna=a.mean(), mean_ctl=b.mean(),
                             mean_diff=a.mean() - b.mean(), geometric_fold=10 ** (a.mean() - b.mean()),
                             hedges_g=hedge(a, b), hedges_g_strict6=np.nan,
                             perm_p=stats.mannwhitneyu(a, b, alternative="two-sided").pvalue,
                             n_lna=len(a), n_ctl=len(b)))
    rat = pd.DataFrame(rat_rows)
    rat["bh_q"] = bh(rat["perm_p"])

    # ---- 9 大社区汇总
    com_rows = []
    for c, g in df[df.community != "isolated"].groupby("community"):
        com_rows.append(dict(field=f"community_{c}", scale_tag="aggregate", in_derived=False,
                             community=c, mean_lna=np.nan, mean_ctl=np.nan, mean_diff=np.nan,
                             geometric_fold=np.nan,
                             hedges_g=g.hedges_g.median(),
                             hedges_g_strict6=g.hedges_g_strict6.median(),
                             perm_p=np.nan, n_lna=int(is_lna.sum()), n_ctl=int(ctl.sum())))
    comd = pd.DataFrame(com_rows)

    out = pd.concat([df, rat, comd], ignore_index=True)
    out.to_csv(os.path.join(OUT, "q1_chemical_shifts.csv"), index=False, encoding="utf-8-sig")

    sig = out[(out.bh_q < .05) & (out.hedges_g.abs() >= .8)]
    print(f"\n显著偏移（|g|≥0.8 且 q<0.05）：{len(sig)} 项"
          f"（降 {int((sig.hedges_g < 0).sum())} / 升 {int((sig.hedges_g > 0).sum())}）")
    print(f"  4 项掩蔽比值结果：")
    for r in rat.itertuples():
        print(f"    {r.field:40s} g={r.hedges_g:+.2f}  fold={r.geometric_fold:.4f}  q={r.bh_q:.4g}")
    print(f"\n  9 大社区中位效应量：")
    for r in comd.sort_values("hedges_g").itertuples():
        print(f"    {r.community:6s} g中位={r.hedges_g:+.2f}  (n=6: {r.hedges_g_strict6:+.2f})")
    print(f"\n前 10 位（按 |g|）：")
    print(df.reindex(df.hedges_g.abs().sort_values(ascending=False).index)
          .head(10)[["field", "community", "hedges_g", "hedges_g_strict6", "geometric_fold", "bh_q"]]
          .to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    print(f"\nwritten: {os.path.join(OUT, 'q1_chemical_shifts.csv')}")
    print(f"written: {os.path.join(SHARED, 'louvain_communities_q1_flat.json')}")


if __name__ == "__main__":
    main()
