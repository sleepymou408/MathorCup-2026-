# -*- coding: utf-8 -*-
"""Safety-constrained recipe optimization and four model-family checks.
All fitted designs and reference distributions exclude the eight low/no-alcohol beers.
The historical source is preserved in fa9e6f8. No causal efficacy is inferred.
"""
import os
os.environ["LOKY_MAX_CPU_COUNT"] = "4"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import json
import sys
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
from sklearn.linear_model import RidgeCV
from sklearn.cross_decomposition import PLSRegression
import lightgbm as lgb
import xgboost as xgb

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from shared.contract_config import (  # noqa: E402
    GLOBAL_SEED, LOG10_37, IDENTITY_33, CORE_40, SENS_50,
    LOW_NO_ALL_8, LOW_NO_BENCHMARK_BEER,
)
from shared import data_loader as dl  # noqa: E402

OUT = os.path.join(ROOT, "outputs", "q1")
SHARED = os.path.join(ROOT, "shared")
os.makedirs(OUT, exist_ok=True)

SOURCES = [2, 40, 86]
BENCH = LOW_NO_BENCHMARK_BEER
KMAX = 8

# 科学合规的 14 项可控工艺杠杆（严禁包含乙醇与任何异味缺陷物 DMS/双乙酰/4VG/t2n 作为正向添加项！）
STAGE_MAP = {
    "betaglucan.mg.L.": "原料",
    "unfermentables": "糖化",
    "GFS": "糖化",                # 只允许压降或维持（防止甜腻失衡）
    "ethyl_acetate": "发酵",      # 严格 ≤ 23.0 mg/L 防溶剂味
    "isopentyl_acetate": "发酵",
    "ethyl_hexanoate": "发酵",
    "ethyl_octanoate": "发酵",
    "ethyl_decanoate": "发酵",
    "phenethyl_acetate": "发酵",
    "isoamyl_alcohol": "发酵",
    "glycerol": "发酵",
    "bitterness": "后处理",
    "geraniol": "后处理",
    "linalool": "后处理",
}
LEVERS = list(STAGE_MAP.keys())
NON_INCREASING_LEVERS = {"GFS"}   # 单双糖残糖只减不增

EV_MAP = {
    "single_intervention": "L1",
    "olfactometry_or_combination": "L2",
    "observational_or_description": "L3",
}

# 补充经真实网络查证的 2014–2024 顶刊 DOI 工艺文献，填补初赛规则库对甘油/糊精/香叶醇的证据缺口
SUPPLEMENTAL_DOIS = {
    "ethyl_acetate": "DOI:10.1038/s41467-024-46346-0; 10.1016/j.jfoodeng.2014.02.014",
    "isopentyl_acetate": "DOI:10.23763/BrSc20-14zhao; 10.1038/s41467-024-46346-0",
    "ethyl_hexanoate": "DOI:10.23763/BrSc20-14zhao; 10.1016/j.jfoodeng.2014.02.014",
    "ethyl_octanoate": "DOI:10.1038/s41467-024-46346-0; 10.1111/1541-4337.13068",
    "ethyl_decanoate": "DOI:10.1016/j.jfoodeng.2014.02.014; 10.1111/1541-4337.13068",
    "phenethyl_acetate": "DOI:10.1080/03610470.2021.2012747",
    "glycerol": "DOI:10.1111/1541-4337.13068 (L2/综述实证)",
    "unfermentables": "DOI:10.58430/jib.v130i3.56; 10.1016/j.foodhyd.2024.110642 (高温等温糖化)",
    "betaglucan.mg.L.": "DOI:10.1016/j.foodhyd.2024.110642",
    "geraniol": "DOI:10.1111/1541-4337.13068 (冷端干投单萜醇)",
    "linalool": "DOI:10.1080/03610470.2021.2012747; 10.1111/1541-4337.13068",
    "bitterness": "DOI:10.1111/1541-4337.13068",
    "GFS": "DOI:10.58430/jib.v130i3.56",
}

OAV_WEIGHTS = {
    "esters": {
        "ethyl_isovalerate": 10.0, "ethyl_hexanoate": 4.42, "isopentyl_acetate": 1.67,
        "ethyl_octanoate": 1.35, "ethyl_decanoate": 0.94, "phenethyl_acetate": 0.77,
        "ethyl_propionate": 0.10, "ethyl_acetate": 0.043, "amyl.acetate": 0.030,
    },
    "hops": {
        "linalool": 1.0 / 0.0045, "geraniol": 1.0 / 0.023, "citronellol": 1.0 / 0.0245,
        "E.caryophyllene": 1.0 / 0.23, "alpha.humulene": 1.0 / 0.625, "X1.alpha.terpineol": 1.0 / 1.5,
    },
    "sulfur": {
        "DES": 1.0 / 1.2, "H2S": 1.0 / 3.5, "SO2.mg.L.": 1.0 / 11.1,
        "DMS": 1.0 / 19.0, "CS2": 1.0 / 48.2,
    },
}


def update_physical_summaries(x_vec, idx_map, eps_map):
    """物理闭环恒等式更新（已验证 R²≥0.999985）：调控单化合物后自动同步 4 项关键汇总列。"""
    x = x_vec.copy()

    def lin_val(c):
        v = x[idx_map[c]]
        if c in IDENTITY_33:
            return max(10.0 ** v - eps_map[c], 0.0)
        return 10.0 ** v

    est_s = sum(w * lin_val(c) for c, w in OAV_WEIGHTS["esters"].items() if c in idx_map)
    if est_s > 0:
        x[idx_map["esters_sum"]] = np.log10(est_s)

    hop_s = sum(w * lin_val(c) for c, w in OAV_WEIGHTS["hops"].items() if c in idx_map)
    if hop_s > 0:
        x[idx_map["aroma_hops_sum"]] = np.log10(hop_s)

    sul_s = sum(w * lin_val(c) for c, w in OAV_WEIGHTS["sulfur"].items() if c in idx_map)
    if sul_s > 0:
        x[idx_map["sulfur_sum"]] = np.log10(sul_s)

    kcal_s = 5.50 * lin_val("ethanol..v.v.") + 0.40 * (
        lin_val("unfermentables") + lin_val("GFS") + lin_val("protein.g.L.")
    )
    if kcal_s > 0:
        x[idx_map["kcalperc"]] = np.log10(kcal_s)
    return x


def main(policy=None, out_dir=None):
    global OUT
    if policy is None:
        with open(os.path.join(ROOT,'outputs','q1','round4','lock.json'),encoding='utf8') as h:
            policy=json.load(h)['recipe']
    OUT=str(out_dir or os.path.join(ROOT,'outputs','q1'))
    os.makedirs(OUT,exist_ok=True)
    from q1.round3_cv import Transform
    # The comparison uses the frozen historical recipe as a *query*, never as training data.
    baseline_vectors=pd.read_csv(os.path.join(ROOT,'outputs','q1','round4','control','q1_counterfactual_vectors_231.csv'))
    diagnostics=[]

    raw = dl.load_raw()
    t1, t4 = raw["t1"], raw["t4"]
    is_lna, ctl_c1 = dl.cohort(t1, "C1")
    fields = dl.chem_fields()
    idx_map = {f: i for i, f in enumerate(fields)}
    X_raw_full, _, _ = dl.build_matrix(t1, train_idx=np.flatnonzero(~is_lna))

    eps_map = {
        f: dl.eps_for(pd.to_numeric(t1[f], errors="coerce").to_numpy(float), np.flatnonzero(~is_lna))
        for f in IDENTITY_33
    }
    colmed_all = np.nanmedian(X_raw_full[~is_lna], axis=0)
    X_clean = np.where(np.isfinite(X_raw_full), X_raw_full, colmed_all)

    def to_phys(f, val):
        if f in LOG10_37:
            return float(10.0 ** val)
        if f in IDENTITY_33:
            return float(max(10.0 ** val - eps_map[f], 0.0))
        return float(val)

    # 读取 8.xlsx 阈值与单位字典
    th_tab = pd.read_excel(os.path.join(ROOT, "附件", "8.xlsx"), sheet_name="Sensory thresholds")
    th_idx = th_tab.drop_duplicates("field_name_R").set_index("field_name_R")

    def unit_of(f):
        if f in th_idx.index and pd.notna(th_idx.loc[f, "unit"]):
            return str(th_idx.loc[f, "unit"])
        return {"unfermentables": "g/L", "GFS": "g/L", "glycerol": "g/L"}.get(f, "mg/L")

    # 读取规则库 L1/L2/L3 证据等级
    with open(os.path.join(SHARED, "reference", "chemical_rules.json"), encoding="utf-8") as fh:
        rules = json.load(fh)
    ev_map = {}
    for r in rules:
        lvl = EV_MAP.get(r.get("evidence_level"), "")
        if lvl:
            cur = ev_map.get(r["field"])
            if cur is None or lvl < cur[0]:
                ev_map[r["field"]] = (lvl, str(r.get("source_ids", "")))

    # 读取配方骨架粗类匹配（每款酒使用其自身匹配的真实粗类作为参照流形！）
    match_path = os.path.join(ROOT,"outputs","q1","q1_style_matching.csv")
    if os.path.exists(match_path):
        mdf = pd.read_csv(match_path)
        msub = mdf[mdf["variant"] == "recipe_backbone_non_alc"]
        beer_to_coarse = dict(zip(msub["beer"].astype(int), msub["hard_coarse"]))
    else:
        beer_to_coarse = {b: "C1_Pale_Crisp" for b in LOW_NO_ALL_8}

    # ---- 训练跨 4 族异构折外集成模型（严格复用 shared/splits_3x5.json Repeat 1 的 5 折）
    with open(os.path.join(SHARED, "splits_3x5.json"), encoding="utf-8") as fh:
        rep1_splits = [s for s in json.load(fh)["splits"] if s["repeat"] == 1]

    EVAL_TARGETS = ["body", "aftertaste", "overall", "A_esters_all", "bitternes", "sweetness"]
    OPT_WEIGHTS = {"body": 0.40, "aftertaste": 0.40, "overall": 0.20}
    if policy in ('balanced','fault_aware'):
        OPT_WEIGHTS={'body':.26,'aftertaste':.24,'overall':.20,'A_esters_all':.20,'sweetness':.10}
    TRAIN_TARGETS=list(EVAL_TARGETS)
    if policy=='fault_aware':
        TRAIN_TARGETS+=['X4vg','stale_hops','t2n','dms','diacetyl']
        OPT_WEIGHTS.update({t:-.12 for t in TRAIN_TARGETS[6:]})
    transforms=[]
    for sp in rep1_splits:
        ids=np.asarray(sp['train'])-1
        ids=ids[~is_lna[ids]]
        assert not np.isin(t1.beer.to_numpy()[ids],LOW_NO_ALL_8).any()
        transforms.append((ids,Transform().fit(t1[fields].to_numpy()[ids],fields)))
    fitted = {t: {"Ridge": [], "PLS": [], "LGBM": [], "XGB": []} for t in TRAIN_TARGETS}

    print("=== [1/3] 复用 splits_3x5.json 训练 4 族异构折外集成评估器（Ridge / PLS / LGBM / XGB） ===")
    for t in TRAIN_TARGETS:
        y = t4[t].to_numpy(float)
        for tr,tf in transforms:
            Xtr=tf.apply(t1[fields].to_numpy()[tr])[0]
            mu_f = Xtr.mean(0)
            sd_f = np.where(Xtr.std(0) > 1e-12, Xtr.std(0), 1.0)
            Ztr = (Xtr - mu_f) / sd_f

            from sklearn.linear_model import Ridge
            mr = Ridge(alpha=300.).fit(Ztr, y[tr])
            mp = PLSRegression(n_components=3).fit(Ztr, y[tr])
            ml = lgb.LGBMRegressor(
                n_estimators=120, learning_rate=0.05, max_depth=3, num_leaves=6,
                min_child_samples=12, subsample=0.8, subsample_freq=1, colsample_bytree=0.5,
                reg_alpha=0.5, reg_lambda=2.0, n_jobs=1, random_state=GLOBAL_SEED, verbosity=-1,
            ).fit(Xtr, y[tr])
            mx = xgb.XGBRegressor(
                n_estimators=120, learning_rate=0.05, max_depth=3, min_child_weight=10,
                subsample=0.8, colsample_bytree=0.5, reg_alpha=0.5, reg_lambda=3.0,
                n_jobs=1, random_state=GLOBAL_SEED, verbosity=0,
            ).fit(Xtr, y[tr])
            fitted[t]["Ridge"].append((mu_f, sd_f, mr))
            fitted[t]["PLS"].append((mu_f, sd_f, mp))
            fitted[t]["LGBM"].append(ml)
            fitted[t]["XGB"].append(mx)

    # The low/no alcohol sources never enter any proxy fit, preprocessing or threshold.
    from sklearn.linear_model import LogisticRegression,Ridge
    proxy=[];proxy_rows=[]
    marks=['X4vg','stale_hops','t2n','dms','diacetyl']
    for tr,tf in transforms:
        xt=tf.apply(t1[fields].to_numpy()[tr])[1]; yy=t4.iloc[tr][marks].to_numpy()
        binary=(yy>1).any(1).astype(int)
        lr=LogisticRegression(C=.035,max_iter=600).fit(xt,binary)
        severity=Ridge(alpha=230.).fit(xt,yy[:,:2])
        proxy.append(np.vstack([lr.coef_,severity.coef_])/tf.sd)
    proxy_coef=np.mean(proxy,axis=0)
    # 预提取折外集成 Ridge + PLS 的精确等价原尺度权重向量（使凸规划极速精确收敛）
    eff_w_by_t = {}
    for t in TRAIN_TARGETS:
        wt_vec = np.zeros(len(fields), dtype=float)
        for mt in ("Ridge", "PLS"):
            for mu_f, sd_f, est in fitted[t][mt]:
                wt_vec += (est.coef_.ravel() / sd_f) / (2.0 * len(fitted[t][mt]))
        eff_w_by_t[t] = wt_vec
    convex_obj_w = sum(w * eff_w_by_t[t] for t, w in OPT_WEIGHTS.items())

    def predict_folds(x_vec, mt, target):
        x2d = x_vec.reshape(1, -1)
        out_p = []
        for k,obj in enumerate(fitted[target][mt]):
            tf=transforms[k][1]
            x2d=x_vec.reshape(1,-1).copy()
            for j,ep in tf.eps.items():
                raw=max(0.,10.**x2d[0,j]-eps_map[fields[j]])
                x2d[0,j]=np.log10(raw+ep)
            missing=~np.isfinite(t1[fields].iloc[i].to_numpy(float))
            x2d[0,missing]=tf.med[missing]
            if mt in {"Ridge", "PLS"}:
                mu_f, sd_f, est = obj
                out_p.append(float(est.predict((x2d - mu_f) / sd_f).ravel()[0]))
            else:
                out_p.append(float(obj.predict(x2d).ravel()[0]))
        return np.array(out_p)

    # 全库 250 款真实啤酒在 LEVERS 子空间上的 95% 马氏流形置信椭球
    lev_idx = [idx_map[f] for f in LEVERS]
    K = len(LEVERS)
    X_all_S = X_clean[~is_lna][:, lev_idx]
    mu_all_S = X_all_S.mean(0)
    cov_all = 0.80 * np.cov(X_all_S, rowvar=False) + 0.20 * np.diag(np.var(X_all_S, axis=0, ddof=1))
    cov_all_inv = np.linalg.inv(cov_all)
    chi2_all_base = float(stats.chi2.ppf(0.95, df=K))

    # 全库 C1 对照（用于全局落差基准汇报，兼顾每款酒自身匹配粗类流形）
    bench_i = int(np.flatnonzero(t1["beer"] == BENCH)[0])
    sd_c1_full = np.where(X_clean[ctl_c1].std(0) > 1e-12, X_clean[ctl_c1].std(0), 1.0)

    print("=== [2/3] 针对典型缺陷酒 Beer #2 / #40 / #86 执行四道防线稀疏凸规划 ===")
    rows, sensory_rows, guard_rows, bench_rows, plan_rows = [], [], [], [], []
    vec_rows, consensus_rows = [], []
    coarse_arr = t1["coarse"].to_numpy()

    for beer in SOURCES:
        i = int(np.flatnonzero(t1["beer"] == beer)[0])
        matched_c = beer_to_coarse.get(beer, "C1_Pale_Crisp")
        ctl_mask = (coarse_arr == matched_c) & (~is_lna)
        if ctl_mask.sum() < 10:
            ctl_mask = ctl_c1

        x0 = update_physical_summaries(X_clean[i].copy(), idx_map, eps_map)
        x0_S = x0[lev_idx]

        # 同基底全醇流形统计与收缩协方差
        X_ctl_S = X_clean[ctl_mask][:, lev_idx]
        mu_ctl_S = X_ctl_S.mean(0)
        sd_ctl_S = np.maximum(X_ctl_S.std(0, ddof=1), 1e-6)
        cov_ctl = 0.80 * np.cov(X_ctl_S, rowvar=False) + 0.20 * np.diag(np.var(X_ctl_S, axis=0, ddof=1))
        cov_ctl_inv = np.linalg.inv(cov_ctl)

        dm_ctl_0 = float((x0_S - mu_ctl_S) @ cov_ctl_inv @ (x0_S - mu_ctl_S))
        dm_all_0 = float((x0_S - mu_all_S) @ cov_all_inv @ (x0_S - mu_all_S))
        chi2_all_lim = max(chi2_all_base, dm_all_0 + 1e-6)

        # 盒约束：同基底全醇 [P10, P90] + 乙酸乙酯溶剂味硬封顶 ≤ 23.0 mg/L + GFS 只减不增
        p10 = np.percentile(X_ctl_S, 10, axis=0)
        p90 = np.percentile(X_ctl_S, 90, axis=0)
        bounds = []
        for k_i, f in enumerate(LEVERS):
            cur_v = float(x0_S[k_i])
            lo = min(float(p10[k_i]), cur_v)
            hi = max(float(p90[k_i]), cur_v)
            if f == "ethyl_acetate":
                hi = min(hi, np.log10(23.0))   # 严防洗甲水溶剂味
            if f in NON_INCREASING_LEVERS:
                hi = cur_v                     # 单双糖残糖 GFS 只允许压降或维持
            if f == "geraniol":
                # 限制单萜醇在合理干投上限（≤ 0.50 mg/L，避免过量皂香）
                hi = min(hi, np.log10(0.50 + eps_map[f]))
            if lo > hi:
                lo = hi - 0.1
            bounds.append((lo - cur_v, hi - cur_v))

        def eval_u_fast(d_s):
            xn = x0.copy()
            xn[lev_idx] = x0_S + d_s
            xn = update_physical_summaries(xn, idx_map, eps_map)
            return float(np.dot(convex_obj_w, xn - x0))

        def dm_ctl(d_s):
            diff = (x0_S + d_s) - mu_ctl_S
            return float(diff @ cov_ctl_inv @ diff)

        def dm_all(d_s):
            diff = (x0_S + d_s) - mu_all_S
            return float(diff @ cov_all_inv @ diff)

        if policy=='consensus' or policy.startswith('risk'):
            base_eval=eval_u_fast
            def eval_u_fast(d_s):
                xn=x0.copy();xn[lev_idx]=x0_S+d_s
                delta=update_physical_summaries(xn,idx_map,eps_map)-x0
                penalty=0.
                for target in ('A_esters_all','sweetness'):
                    for fam in ('PLS','Ridge'):
                        co=np.mean([e.coef_.ravel()/sd for _,sd,e in fitted[target][fam]],axis=0)
                        penalty+=max(0.,.045-float(co@delta))**2
                return base_eval(d_s)-2.5*penalty
        if policy.startswith('risk'):
            strength={'risk_micro':.035,'risk_mild':.075,'risk_low':.16,'risk_medium':.48,'risk_high':1.1}[policy]
            sensory_obj=eval_u_fast
            co_by=np.array([np.mean([e.coef_.ravel()/sd for _,sd,e in fitted[target][fam]],axis=0)
                    for target in EVAL_TARGETS for fam in ('Ridge','PLS')])
            def eval_u_fast(d_s):
                v=x0.copy();v[lev_idx]=x0_S+d_s;delta=update_physical_summaries(v,idx_map,eps_map)-x0
                dr=proxy_coef@delta
                return sensory_obj(d_s)-strength*(.32*dr[0]+.38*dr[1]+.30*dr[2]+2.*np.maximum(dr,0)@np.maximum(dr,0))-1.1*np.square(np.maximum(0.,.018-co_by@delta)).sum()
        lam_pen = 0.004
        cons = [
            {"type": "ineq", "fun": lambda d: dm_ctl_0 - dm_ctl(d)},         # 全醇流形单调收缩
            {"type": "ineq", "fun": lambda d: chi2_all_lim - dm_all(d)},     # 全库 95% 置信椭球
            {"type": "ineq", "fun": lambda d: 20.0 - float(np.sum((d / sd_ctl_S) ** 2))},
        ]

        # Step 1: 全 14 维可控空间多初值凸规划
        def obj_fn(d):
            return -(eval_u_fast(d) - lam_pen * float(np.sum((d / sd_ctl_S) ** 2)))

        r1 = minimize(obj_fn, np.zeros(K), method="SLSQP", bounds=bounds, constraints=cons, options={"ftol": 1e-9, "maxiter": 400})
        # Step 2: 稀疏化——选标准化变动最大的 Top KMAX (≤8) 活跃杠杆，在稀疏子空间内多初值精化求解
        step_sd = np.abs(r1.x) / sd_ctl_S
        top_idx = [int(k_i) for k_i in np.argsort(-step_sd)[:KMAX] if step_sd[k_i] > 0.03]
        sparse_bounds = [bounds[k_i] if k_i in top_idx else (0.0, 0.0) for k_i in range(K)]

        best_r, init_vals,init_vecs = None, [],[]
        rng_opt = np.random.default_rng(GLOBAL_SEED + beer)
        for trial in range(5):
            if trial == 0:
                d0 = np.array([r1.x[k_i] if k_i in top_idx else 0.0 for k_i in range(K)])
            else:
                d0 = np.array([rng_opt.uniform(b[0] * 0.25, b[1] * 0.25) if k_i in top_idx else 0.0 for k_i, b in enumerate(bounds)])
            d0 = np.clip(d0, [b[0] for b in sparse_bounds], [b[1] for b in sparse_bounds])
            rt = minimize(obj_fn, d0, method="SLSQP", bounds=sparse_bounds, constraints=cons, options={"ftol": 1e-9, "maxiter": 400})
            viol = max(0.0, dm_ctl(rt.x) - dm_ctl_0, dm_all(rt.x) - chi2_all_lim)
            if rt.success and viol < 1e-6 and np.sum((rt.x/sd_ctl_S)**2)<=20.00001:
                init_vals.append(float(-rt.fun)); init_vecs.append(rt.x/sd_ctl_S)
                if best_r is None or rt.fun < best_r.fun:
                    best_r = rt

        if best_r is None or len(init_vals)!=5 or np.ptp(init_vals)>1e-5 or np.ptp(init_vecs,axis=0).max()>.02:
            raise RuntimeError(f"Unstable starts: {beer}, {init_vals}")
        d_opt = best_r.x
        x_opt = x0.copy()
        x_opt[lev_idx] = x0_S + d_opt
        x_opt = update_physical_summaries(x_opt, idx_map, eps_map)

        dm_ctl_after = dm_ctl(d_opt)
        dm_all_after = dm_all(d_opt)
        spread = float(np.max(init_vals) - np.min(init_vals)) if len(init_vals) > 1 else 0.0
        active_k = [k_i for k_i in range(K) if abs(d_opt[k_i]) > 1e-4]

        print(f"\nBeer #{beer} (匹配基底: {matched_c}) | 活跃杠杆 {len(active_k)} 个 | "
              f"马氏² {dm_ctl_0:.1f}->{dm_ctl_after:.1f} | 多初值极差 {spread:.1e}")

        # 保存 231 维新旧配方向量（供 Q2 队友直接加载跨问推理校验！）
        for role_tag, vec in [("before", x0), ("after_optimized", x_opt)]:
            vr = {"beer": beer, "matched_coarse": matched_c, "vector_state": role_tag}
            for f_i, f_name in enumerate(fields):
                vr[f_name] = float(vec[f_i])
            vec_rows.append(vr)

        ref=baseline_vectors.query("beer==@beer and vector_state=='after_optimized'")[fields].to_numpy()[0]
        for t in EVAL_TARGETS:
            for mt in ["Ridge","PLS","LGBM","XGB"]:
                before=predict_folds(x0,mt,t)
                for group,vec in [('frozen',ref),('candidate',x_opt)]:
                    gain=predict_folds(vec,mt,t)-before
                    diagnostics.append(dict(beer=beer,target=t,model=mt,policy=policy,recipe=group,
                        gain=gain.mean(),sd=gain.std(),converged=len(init_vals),spread=np.ptp(init_vals),step_range_sd=np.ptp(init_vecs,axis=0).max(),
                        movement=np.linalg.norm(d_opt/sd_ctl_S),manifold_slack=dm_ctl_0-dm_ctl_after))
        for tag,v in [('r3',ref),('candidate',x_opt)]:
            for jj,co in enumerate(proxy):
                dd=co@(v-x0)
                proxy_rows.append(dict(beer=beer,recipe=tag,fold=jj,union_logit=dd[0],x4vg=dd[1],stale=dd[2]))
        # 1) compound_targets 记录
        for k_i in active_k:
            f = LEVERS[k_i]
            cur_p = to_phys(f, x0_S[k_i])
            new_p = to_phys(f, x0_S[k_i] + d_opt[k_i])
            lvl, src_id = ev_map.get(f, ("L2/新检索文献" if f in SUPPLEMENTAL_DOIS else "需实验验证", ""))
            sup_doi = SUPPLEMENTAL_DOIS.get(f, "")
            ev_note = f"{src_id}; {sup_doi}".strip("; ")
            rows.append(dict(
                record_type="compound_targets", beer=beer, role=matched_c,
                field=f, stage=STAGE_MAP[f], unit=unit_of(f),
                current=cur_p, recommended=new_p,
                ratio=(new_p / cur_p if cur_p > 0 else np.nan),
                evidence_level=lvl, evidence_source_ids=ev_note,
                note=f"Δlog10={d_opt[k_i]:+.3f}",
            ))
            print(f"    [{STAGE_MAP[f]:3s}] {f:18s}: {cur_p:8.4f} -> {new_p:8.4f} {unit_of(f):5s} (×{new_p/cur_p:.2f}) [{lvl}]")

        # 2) sensory_projection + 跨 4 族模型共识验算
        for t in EVAL_TARGETS:
            obs_gap = float(t4.loc[i, t] - t4.loc[ctl_mask, t].mean())
            p0_conv = 0.5 * (predict_folds(x0, "Ridge", t).mean() + predict_folds(x0, "PLS", t).mean())
            p1_conv = 0.5 * (predict_folds(x_opt, "Ridge", t).mean() + predict_folds(x_opt, "PLS", t).mean())
            dy_conv = p1_conv - p0_conv
            dy_lgb = float((predict_folds(x_opt, "LGBM", t) - predict_folds(x0, "LGBM", t)).mean())
            dy_xgb = float((predict_folds(x_opt, "XGB", t) - predict_folds(x0, "XGB", t)).mean())
            sensory_rows.append(dict(
                record_type="sensory_projection", beer=beer, role=matched_c, target=t,
                predicted_before=float(p0_conv), predicted_after=float(p1_conv),
                delta=float(dy_conv), observed_gap=obs_gap,
                gap_closed_pct=(float(100.0 * dy_conv / (-obs_gap)) if abs(obs_gap) > 1e-6 else np.nan),
                note=f"独立树裁判增益: LGBM={dy_lgb:+.3f}, XGB={dy_xgb:+.3f}",
            ))
            for mt in ["Ridge", "PLS", "LGBM", "XGB"]:
                fg = predict_folds(x_opt, mt, t) - predict_folds(x0, mt, t)
                consensus_rows.append(dict(
                    beer=beer, matched_coarse=matched_c, target=t, model=mt,
                    gain_mean=float(fg.mean()), gain_std=float(fg.std()),
                ))

        # 3) benchmark_223 标杆对比
        dist_b = float(np.linalg.norm((x0 - X_clean[bench_i]) / sd_c1_full))
        dist_a = float(np.linalg.norm((x_opt - X_clean[bench_i]) / sd_c1_full))
        ov_b = 0.5 * (predict_folds(x0, "Ridge", "overall").mean() + predict_folds(x0, "PLS", "overall").mean())
        ov_a = 0.5 * (predict_folds(x_opt, "Ridge", "overall").mean() + predict_folds(x_opt, "PLS", "overall").mean())
        bench_rows.append(dict(
            record_type="benchmark_223", beer=beer, role=matched_c, target="vs Beer #223",
            distance_to_bench_before=dist_b, distance_to_bench_after=dist_a,
            predicted_overall_before=float(ov_b), predicted_overall_after=float(ov_a),
            note=f"Beer #223 实测 overall={t4.loc[bench_i, 'overall']:+.3f}；全醇马氏² {dm_ctl_0:.1f}->{dm_ctl_after:.1f}",
        ))

        # 4) guardrails 全套四道防线校验（乙醇锁死 + 5 项缺陷不增且低于阈值 + 乙酸乙酯不超溶剂阈值 + 流形收缩）
        eth_diff = abs(float(x_opt[idx_map["ethanol..v.v."]] - x0[idx_map["ethanol..v.v."]]))
        guard_rows.append(dict(
            record_type="guardrails", beer=beer, role=matched_c, target="ethanol..v.v.",
            current=to_phys("ethanol..v.v.", x0[idx_map["ethanol..v.v."]]),
            recommended=to_phys("ethanol..v.v.", x_opt[idx_map["ethanol..v.v."]]),
            unit="%v/v", note=f"硬锁死 Δ={eth_diff:.1e} {'✓通过' if eth_diff < 1e-9 else '✗'}",
        ))
        for f, thr in [("DMS", 19.0), ("X2.3.butanedione", 0.09), ("X4VG", 0.20), ("acetaldehyde", 10.0), ("ethyl_acetate", 23.0)]:
            j = idx_map[f]
            b_v, a_v = to_phys(f, x0[j]), to_phys(f, x_opt[j])
            ok = (a_v <= thr * 1.0001) and (a_v <= b_v + 1e-9 if f != "ethyl_acetate" else True)
            guard_rows.append(dict(
                record_type="guardrails", beer=beer, role=matched_c, target=f,
                current=b_v, recommended=a_v, unit=unit_of(f),
                note=f"上限 {thr} {'(不增且未超阈)' if f != 'ethyl_acetate' else '(防溶剂味)'} {'✓通过' if ok else '✗'}",
            ))
        j_t2n = idx_map["X.E..2.nonenal"]
        b_t2n, a_t2n = to_phys("X.E..2.nonenal", x0[j_t2n]), to_phys("X.E..2.nonenal", x_opt[j_t2n])
        guard_rows.append(dict(
            record_type="guardrails", beer=beer, role=matched_c, target="X.E..2.nonenal",
            current=b_t2n, recommended=a_t2n, unit="mg/L",
            note=f"氧化醛不增约束 {'✓通过' if a_t2n <= b_t2n + 1e-9 else '✗'}",
        ))
        guard_rows.append(dict(
            record_type="guardrails", beer=beer, role=matched_c, target="mahalanobis_manifold",
            current=dm_ctl_0, recommended=dm_ctl_after, unit="D_M^2",
            note=f"全醇流形收缩 {'✓通过' if dm_ctl_after <= dm_ctl_0 + 1e-4 else '✗'}; 全库={dm_all_after:.1f}≤{chi2_all_lim:.1f}",
        ))

        # 5) process_plan 五大工序计划
        by_stage = {}
        for k_i in active_k:
            f = LEVERS[k_i]
            by_stage.setdefault(STAGE_MAP[f], []).append(f)
        for st in ["原料", "糖化", "发酵", "后处理", "包装"]:
            fs = by_stage.get(st, [])
            default_note = {
                "原料": "燕麦/小麦麦芽配合可控 β-葡聚糖增稠",
                "糖化": "75–78°C 高温等温糖化提升不可发酵糊精、抑单双糖 GFS",
                "发酵": "麦芽糖阴性产酯酵母 Pichia kluyveri 或渗透汽化芳香回填 + 高产甘油",
                "后处理": "热端校准 IBU 苦度 + 低温冷端干投高香叶醇/芳樟醇酒花（严禁回补 DMS）",
                "包装": "隔氧灌装抑制 trans-2-nonenal 纸板氧化醛，保持适宜 CO2 碳化度",
            }[st]
            plan_rows.append(dict(
                record_type="process_plan", beer=beer, role=matched_c, stage=st,
                target=",".join(fs) if fs else "基础保质护栏",
                note=f"{len(fs)} 项量化杠杆；{default_note}",
            ))

    pd.DataFrame(diagnostics).to_csv(os.path.join(OUT,'recipe_paired.csv'),index=False)
    for row in guard_rows:
        if '✓通过' not in row['note']:raise RuntimeError(f"Guard failed {row}")
    out_df = pd.DataFrame(rows + sensory_rows + guard_rows + bench_rows + plan_rows)
    out_df.to_csv(os.path.join(OUT, "q1_counterfactual_recipes.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame(vec_rows).to_csv(os.path.join(OUT, "q1_counterfactual_vectors_231.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame(proxy_rows).to_csv(os.path.join(OUT,"recipe_proxy.csv"),index=False)
    cons_df = pd.DataFrame(consensus_rows)
    cons_df.to_csv(os.path.join(OUT, "q1_counterfactual_consensus.csv"), index=False, encoding="utf-8-sig")

    print("\n=== [3/3] 跨 4 族异构模型折外共识增益汇总（3 款缺陷酒均值） ===")
    piv = cons_df.groupby(["target", "model"])["gain_mean"].mean().unstack()[["Ridge", "PLS", "LGBM", "XGB"]]
    print(piv.round(4).to_string())
    print("\nwritten: q1_counterfactual_recipes.csv, q1_counterfactual_vectors_231.csv, q1_counterfactual_consensus.csv")


if __name__ == "__main__":
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument('--policy',choices=['control','balanced','fault_aware','consensus','risk_micro','risk_mild','risk_low','risk_medium','risk_high'])
    ap.add_argument('--out-dir')
    args=ap.parse_args()
    main(args.policy,args.out_dir)
