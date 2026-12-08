"""Q1 交付件 5/5：q1_counterfactual_recipes.csv

三款典型低/无醇样本（Beer #2 / #40 / #86）的约束优化配方，对照标杆 Beer #223。

约束（协议 §4 队友 A 第 5 条 + 酿造合理性）
  1. 乙醇锁定，不得变动
  2. 每个化合物限制在 C1_Pale_Crisp 全醇对照的 P5–P95
  3. 缺陷硬上限：DMS ≤ 19 μg/L、双乙酰 ≤ 0.09 mg/L、4VG ≤ 0.20 mg/L、反式-2-壬烯醛不增
  4. 只允许可操作杠杆（有工艺对应物的 18 项），不碰痕量萜类
  5. 稀疏：每款最多 8 个杠杆

目标函数  max  λ·(感官收益) − ½‖u‖²   （u = 标准化改动）
感官收益权重取 Core-40 中显著维度的 |g|。

证据等级  L1 = single_intervention
          L2 = olfactometry_or_combination
          L3 = observational_or_description
          无匹配 = 需实验验证
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import Ridge

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from shared.contract_config import (  # noqa: E402
    GLOBAL_SEED, LOG10_37, IDENTITY_33, CORE_40, SENS_50, LOW_NO_ALL_8, LOW_NO_BENCHMARK_BEER,
)
from shared import q1_data_loader as dl  # noqa: E402

OUT = os.path.join(ROOT, "outputs", "q1")
SHARED = os.path.join(ROOT, "shared")
os.makedirs(OUT, exist_ok=True)

SOURCES = [2, 40, 86]
BENCH = LOW_NO_BENCHMARK_BEER
ALPHA = 300.0
KMAX = 8

# 杠杆 → 五大工序
STAGE = {
    "ethyl_acetate": "发酵", "isopentyl_acetate": "发酵", "isobutyl_acetate": "发酵",
    "phenethyl_acetate": "发酵",
    "ethyl.butyrate": "发酵", "ethyl_hexanoate": "发酵", "ethyl_octanoate": "发酵",
    "ethyl_decanoate": "发酵",
    "isoamyl_alcohol": "发酵", "isobutanol": "发酵", "X1.propanol": "发酵",
    "phenethyl_alcohol": "发酵",
    "glycerol": "发酵",
    "betaglucan.mg.L.": "原料",
    "GFS": "糖化",
    "DMS": "后处理",
    "bitterness": "后处理",
    "CO2.PSI.": "包装",
}
LEVERS = list(STAGE)
EV_MAP = {"single_intervention": "L1", "olfactometry_or_combination": "L2",
          "observational_or_description": "L3"}


def hedge(a, b):
    na, nb = len(a), len(b)
    sp = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    return (a.mean() - b.mean()) / sp * (1 - 3 / (4 * (na + nb) - 9)) if sp > 0 else np.nan


def main():
    raw = dl.load_raw()
    t1, t4 = raw["t1"], raw["t4"]
    X, fields, tags = dl.build_matrix(t1)
    is_lna, ctl = dl.cohort(t1, "C1")
    colmed = np.nanmedian(X[ctl], axis=0)
    X = np.where(np.isfinite(X), X, colmed)

    # IDENTITY_33 的 eps（训练折 = C1 对照）
    eps = {}
    for f in IDENTITY_33:
        if f not in fields:
            continue
        col = pd.to_numeric(t1[f], errors="coerce").to_numpy(float)
        pos = col[ctl][np.isfinite(col[ctl]) & (col[ctl] > 0)]
        eps[f] = 0.5 * float(pos.min()) if pos.size else 1e-6

    def to_phys(f, arr):
        a = np.asarray(arr, float)
        if f in LOG10_37:
            return 10.0 ** a
        if f in IDENTITY_33:
            return np.maximum(10.0 ** a - eps.get(f, 0.0), 0.0)
        return a

    def unit_of(f):
        m = {"DMS": "ug/L", "bitterness": "IBU", "CO2.PSI.": "PSI", "GFS": "g/L",
             "glycerol": "g/L", "betaglucan.mg.L.": "mg/L", "isoamyl_alcohol": "mg/L",
             "isobutanol": "mg/L", "phenethyl_alcohol": "mg/L", "X1.propanol": "",
             "X2.3.butanedione": "mg/L", "X4VG": "mg/L"}
        return m.get(f, "mg/L" if f in LOG10_37 else "")

    # ---- 证据等级
    rules = json.load(open(os.path.join(SHARED, "reference", "chemical_rules.json"), encoding="utf-8"))
    ev = {}
    for r in rules:
        lvl = EV_MAP.get(r.get("evidence_level"), "")
        if not lvl:
            continue
        cur = ev.get(r["field"])
        if cur is None or lvl < cur[0]:
            ev[r["field"]] = (lvl, str(r.get("source_ids", "")))

    # ---- 感官代理（全醇对照拟合）
    Yc = t4[SENS_50].to_numpy(float)[ctl]
    mu, sd = X[ctl].mean(0), X[ctl].std(0)
    sd[sd <= 0] = 1
    ym, ys = Yc.mean(0), Yc.std(0)
    ys[ys <= 0] = 1
    W = Ridge(alpha=ALPHA).fit((X[ctl] - mu) / sd, (Yc - ym) / ys).coef_

    # ---- 感官权重：Core-40 中 |g|≥0.8 的维度（overall 不在 Core-40，单独报）
    g = np.array([hedge(t4.loc[is_lna, c].to_numpy(float), t4.loc[ctl, c].to_numpy(float))
                  for c in SENS_50])
    gap = np.array([t4.loc[is_lna, c].mean() - t4.loc[ctl, c].mean() for c in SENS_50])
    core_mask = np.array([c in CORE_40 for c in SENS_50])
    a_k = np.where(core_mask & (np.abs(g) >= 0.8), np.abs(g), 0.0)
    a_k = a_k / a_k.sum() if a_k.sum() else np.ones(len(a_k)) / len(a_k)
    sig_dims = [SENS_50[i] for i in np.flatnonzero(core_mask & (np.abs(g) >= 0.8))]
    print(f"感官权重基于 {len(sig_dims)} 个显著维度：{', '.join(sig_dims)}")

    # ---- 箱约束与缺陷上限（分析尺度）
    lo = np.percentile(X[ctl], 5, axis=0)
    hi = np.percentile(X[ctl], 95, axis=0)
    eth_i = fields.index("ethanol..v.v.")
    CAP = {}
    for f, thr in (("DMS", 19.0), ("X2.3.butanedione", 0.09), ("X4VG", 0.20)):
        if f in fields:
            j = fields.index(f)
            CAP[j] = np.log10(thr) if f in LOG10_37 else np.log10(thr + eps.get(f, 0.0))
    lev_idx = [fields.index(f) for f in LEVERS if f in fields]
    B = (a_k[:, None] * W * ys[:, None]).sum(0)

    # ---- 气味阈值上限：酯类与高级醇不得越过 8.xlsx 的 sensory threshold（防"溶剂味"等新毛病）
    th_tab = pd.read_excel(os.path.join(ROOT, "附件", "8.xlsx"), sheet_name="Sensory thresholds",
                          usecols=["field_name_python", "field_name_R", "threshold_median"])
    THR = {}
    for r in th_tab.itertuples():
        v = getattr(r, "threshold_median", np.nan)
        if pd.isna(v):
            continue
        for key in (getattr(r, "field_name_R", None), getattr(r, "field_name_python", None)):
            if isinstance(key, str) and key:
                THR.setdefault(key, float(v))
    ODOR_LEVERS = {"ethyl_acetate", "isopentyl_acetate", "isobutyl_acetate", "phenethyl_acetate",
                   "ethyl.butyrate", "ethyl_hexanoate", "ethyl_octanoate", "ethyl_decanoate",
                   "isoamyl_alcohol", "isobutanol", "X1.propanol", "phenethyl_alcohol"}
    ODOR_CAP = {}
    for f in ODOR_LEVERS & set(fields):
        if f in THR and np.isfinite(THR[f]):
            j = fields.index(f)
            ODOR_CAP[j] = np.log10(THR[f]) if f in LOG10_37 else THR[f]
    print(f"气味阈值上限已加载：{len(ODOR_CAP)} 项 "
          f"({', '.join(fields[j] for j in list(ODOR_CAP)[:4])} …)")

    bench_i = int(np.flatnonzero(t1.beer == BENCH)[0])
    rows, sensory_rows, guard_rows, bench_rows, plan_rows = [], [], [], [], []

    for beer in SOURCES:
        i = int(np.flatnonzero(t1.beer == beer)[0])
        x0 = X[i]
        # t2n 不增
        cap_local = dict(CAP)
        if "X.E..2.nonenal" in fields:
            j = fields.index("X.E..2.nonenal")
            cap_local[j] = x0[j]

        def allowed(j, cur):
            if j == eth_i:
                return cur, cur
            if B[j] >= 0:
                h = max(cur, hi[j])
                if j in cap_local:
                    h = min(h, max(cur, cap_local[j]))
                if j in ODOR_CAP:                       # 气味阈值硬上限
                    h = min(h, max(cur, ODOR_CAP[j]))
                return cur, h
            return min(cur, lo[j]), cur

        def solve(lam, kmax=KMAX):
            u = np.zeros(len(fields)); chosen = []; cur = x0.copy()
            for _ in range(kmax):
                best, bj, bdu = 0.0, None, 0.0
                for j in lev_idx:
                    if j in chosen or j == eth_i:
                        continue
                    l, h = allowed(j, cur[j])
                    du = (h - cur[j]) / sd[j] if h > cur[j] else ((l - cur[j]) / sd[j])
                    if abs(du) < 1e-9:
                        continue
                    gain = lam * B[j] * du - 0.5 * du ** 2
                    if gain > best:
                        best, bj, bdu = gain, j, du
                if bj is None:
                    break
                chosen.append(bj); u[bj] = bdu; cur[bj] += bdu * sd[bj]
            return u, chosen, cur

        lam_used, u, chosen, cur = None, None, None, None
        for lam in (10., 30., 60., 120., 250., 500., 1000.):
            uu, cc, cr = solve(lam)
            if len(cc) >= 6:
                lam_used, u, chosen, cur = lam, uu, cc, cr
                break
        if chosen is None:
            lam_used = 1000.; u, chosen, cur = solve(lam_used)

        d_y = W @ u * ys
        gain = float((a_k * d_y).sum())
        pred_before = (W @ ((x0 - mu) / sd)) * ys + ym
        pred_after = pred_before + d_y
        print(f"\nBeer #{beer}: λ={lam_used:.0f}, 杠杆 {len(chosen)} 个, 预测加权提升 {gain:+.4f}")

        for j in chosen:
            f = fields[j]
            lvl, src = ev.get(f, ("需实验验证", ""))
            cur_p = float(to_phys(f, [x0[j]])[0])
            new_p = float(to_phys(f, [cur[j]])[0])
            rows.append(dict(record_type="compound_targets", beer=beer, role="source",
                             field=f, stage=STAGE.get(f, "其他"), unit=unit_of(f),
                             current=cur_p, recommended=new_p,
                             ratio=(new_p / cur_p if cur_p else np.nan),
                             evidence_level=lvl, evidence_source_ids=src,
                             note=""))
            print(f"    {STAGE.get(f,'其他')}/{f:20s} {cur_p:10.4f} -> {new_p:10.4f} "
                  f"{unit_of(f):5s} ×{new_p/cur_p if cur_p else float('nan'):.2f}  [{lvl}]")

        for k, dim in enumerate(SENS_50):
            report = (core_mask[k] and abs(g[k]) >= 0.8) or dim == "overall"
            if not report:
                continue
            sensory_rows.append(dict(
                record_type="sensory_projection", beer=beer, role="source", target=dim,
                predicted_before=float(pred_before[k]), predicted_after=float(pred_after[k]),
                delta=float(d_y[k]), observed_gap=float(gap[k]),
                gap_closed_pct=(float(100 * d_y[k] / (-gap[k])) if gap[k] else np.nan)))

        # 标杆对比（标准化化合物空间距离 + 感官差距）
        dist_before = float(np.linalg.norm(((x0 - X[bench_i]) / sd)))
        dist_after = float(np.linalg.norm(((cur - X[bench_i]) / sd)))
        ov = SENS_50.index("overall")
        bench_rows.append(dict(record_type="benchmark_223", beer=beer, role="source",
                               target="vs Beer #223", distance_to_bench_before=dist_before,
                               distance_to_bench_after=dist_after,
                               predicted_overall_before=float(pred_before[ov]),
                               predicted_overall_after=float(pred_after[ov]),
                               note=f"Beer #{BENCH} 实测 overall = "
                                    f"{t4.loc[bench_i, 'overall']:+.3f}；距离为 231 维标准化欧氏距离"))

        # 缺陷护栏
        for f, thr in (("DMS", 19.0), ("X2.3.butanedione", 0.09), ("X4VG", 0.20)):
            if f not in fields:
                continue
            j = fields.index(f)
            before = float(to_phys(f, [x0[j]])[0]); after = float(to_phys(f, [cur[j]])[0])
            guard_rows.append(dict(record_type="guardrails", beer=beer, role="source",
                                   target=f, current=before, recommended=after, unit=unit_of(f),
                                   note=f"阈值 {thr} {'✓通过' if after <= thr + 1e-12 else '✗超阈'}"))
        if "X.E..2.nonenal" in fields:
            j = fields.index("X.E..2.nonenal")
            b_, a_ = float(to_phys(fields[j], [x0[j]])[0]), float(to_phys(fields[j], [cur[j]])[0])
            guard_rows.append(dict(record_type="guardrails", beer=beer, role="source",
                                   target="X.E..2.nonenal", current=b_, recommended=a_,
                                   unit="mg/L", note="不增约束 ✓" if a_ <= b_ + 1e-12 else "✗"))

        # 气味阈值护栏：被调整的酯/醇一律复核
        for j in chosen:
            f = fields[j]
            if j not in ODOR_CAP:
                continue
            thr = THR.get(f, np.nan)
            after = float(to_phys(f, [cur[j]])[0])
            guard_rows.append(dict(record_type="guardrails", beer=beer, role="source",
                                   target=f, current=float(to_phys(f, [x0[j]])[0]),
                                   recommended=after, unit=unit_of(f),
                                   note=f"气味阈值 {thr:.4g} "
                                        f"{'✓未超阈' if after <= thr * 1.0001 + 1e-12 else '✗超阈'}"))

        # 五大工序计划
        by_stage = {}
        for j in chosen:
            by_stage.setdefault(STAGE.get(fields[j], "其他"), []).append(fields[j])
        for st in ["原料", "糖化", "发酵", "后处理", "包装"]:
            fs = by_stage.get(st, [])
            plan_rows.append(dict(record_type="process_plan", beer=beer, role="source",
                                  stage=st, target=",".join(fs) if fs else "（无需调整）",
                                  note=f"{len(fs)} 项杠杆" if fs else "该工序无需改动"))

    df = pd.DataFrame(rows + sensory_rows + guard_rows + bench_rows + plan_rows)
    df.to_csv(os.path.join(OUT, "q1_counterfactual_recipes.csv"), index=False, encoding="utf-8-sig")

    print("\n=== 标杆对比（Beer #223）===")
    for r in bench_rows:
        print(f"  #{r['beer']}: 距 223 {r['distance_to_bench_before']:.2f} -> "
              f"{r['distance_to_bench_after']:.2f}")
    print(f"\nrows={len(df)}  written: {os.path.join(OUT, 'q1_counterfactual_recipes.csv')}")


if __name__ == "__main__":
    main()
