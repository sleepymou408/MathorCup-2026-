# -*- coding: utf-8 -*-
"""
统一数据清洗与多源表对齐流水线（赛题 A 复赛共享基座）
严格遵守：
1. 原始数据 `赛题/附件/` 全程只读不动，清洗产物另存至 `data/processed/`；
2. 跨表统一按整型主键 `beer` (1..250) 显式合并，禁用截断的 `beer_id` 与硬行号拼接；
3. 将 `1.csv` 区块 II 的 33 列线性校准化合物统一转换至 log10 尺度（零值按 min_pos/2 规则）；
4. 保留原始 NA（共 73 格）不作全表预插补，严格留给后续交叉验证在训练折内拟合插补器以防信息泄漏。
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "赛题" / "附件"
PROC_DIR = ROOT / "data" / "processed"
PROC_DIR.mkdir(parents=True, exist_ok=True)

# 经 EDA 实算确证的 33 列未取对数线性校准化合物（区块 II）
BLOCK2_LINEAR_COLS = [
    "X2.3.butanedione", "X3.methylbutanal", "ethyl.isobutyrate",
    "X2.methyltetrahydrofuran.3.one", "ethyl.butyrate", "methylpyrazine",
    "furfural", "X3Z.hexenol", "n.hexanol", "styrene", "amyl.acetate",
    "benzaldehyde", "X5.methylfurfural", "hexyl.acetate", "benzyl.alcohol",
    "phenylacetaldehyde", "X.E..beta.ocimene", "linalool", "X.E..2.nonenal",
    "diethyl.succinate", "X1.alpha.terpineol", "ethyl.nicotinate",
    "citronellol", "geraniol", "X.E.E..2.4.decadienal", "eugenol",
    "gamma.nonalactone", "X.E..beta.damascenone", "E.caryophyllene",
    "alpha.humulene", "Z.nerolidol", "ethyl.pentanoate",
    "X2.ethyl.3.methylpyrazine",
]

SUMMARY_COLS = [
    "kcalperc", "esters_sum", "aroma_hops_sum", "acids_sum", "sulfur_sum"
]

# 区块 III 未检出全局常数填充值
BLOCK3_LOD_CONST = -1.81781854

# 常用核心化合物中文名称映射（便于学术图表与论文引用）
CHEM_CN_MAP = {
    "ethanol..v.v.": "乙醇 (ABV)",
    "kcalperc": "热量值 (kcal%)",
    "ethyl_acetate": "乙酸乙酯",
    "isopentyl_acetate": "乙酸异戊酯",
    "ethyl_hexanoate": "己酸乙酯",
    "ethyl_octanoate": "辛酸乙酯",
    "ethyl_decanoate": "癸酸乙酯",
    "phenethyl_acetate": "乙酸苯乙酯",
    "isobutyl_acetate": "乙酸异丁酯",
    "ethyl_propionate": "丙酸乙酯",
    "ethyl_2.methyl_butyrate": "2-甲基丁酸乙酯",
    "ethyl_isovalerate": "异戊酸乙酯",
    "ethyl.butyrate": "丁酸乙酯",
    "ethyl.isobutyrate": "异丁酸乙酯",
    "ethyl.pentanoate": "戊酸乙酯",
    "ethyl.phenylacetate": "苯乙酸乙酯",
    "ethyl.lactate": "乳酸乙酯",
    "ethyl.nicotinate": "烟酸乙酯",
    "amyl.acetate": "乙酸戊酯",
    "hexyl.acetate": "乙酸己酯",
    "diethyl.succinate": "丁二酸二乙酯",
    "octyl_acetate": "乙酸辛酯",
    "isoamyl_alcohol": "异戊醇",
    "isobutanol": "异丁醇",
    "phenethyl_alcohol": "苯乙醇",
    "glycerol": "甘油",
    "X1.propanol": "正丙醇",
    "acetaldehyde": "乙醛",
    "X3.methylbutanal": "3-甲基丁醛",
    "X2.methylbutanal": "2-甲基丁醛",
    "phenylacetaldehyde": "苯乙醛",
    "furfural": "糠醛",
    "X5.methylfurfural": "5-甲基糠醛",
    "benzaldehyde": "苯甲醛",
    "X2.3.butanedione": "双乙酰 (丁二酮)",
    "X.E..2.nonenal": "反式-2-壬烯醛",
    "DMS": "二甲基硫 (DMS)",
    "H2S": "硫化氢 (H2S)",
    "DES": "二乙基硫 (DES)",
    "CS2": "二硫化碳 (CS2)",
    "MeSH": "甲硫醇 (MeSH)",
    "SO2.mg.L.": "二氧化硫 (SO2)",
    "X4VG": "4-乙烯基愈创木酚 (4VG)",
    "GFS": "单双糖残糖 (GFS)",
    "unfermentables": "不可发酵糊精",
    "protein.g.L.": "蛋白质",
    "betaglucan.mg.L.": "β-葡聚糖",
    "color.EBC.": "色度 (EBC)",
    "bitterness": "苦度 (IBU)",
    "pH": "pH 值",
    "CO2.PSI.": "二氧化碳 (CO2)",
    "acetic_acid.g.L.": "乙酸",
    "lactic_acid.mg.L.": "乳酸",
    "ammonia.mg.L.": "氨氮",
    "iron": "铁离子",
    "linalool": "芳樟醇",
    "geraniol": "香叶醇",
    "citronellol": "香茅醇",
    "X1.alpha.terpineol": "α-松油醇",
    "alpha.humulene": "α-葎草烯",
    "E.caryophyllene": "反式石竹烯",
    "Z.nerolidol": "顺式橙花叔醇",
    "X.E..beta.damascenone": "β-大马士酮",
    "gamma.nonalactone": "γ-壬内酯",
    "eugenol": "丁香酚",
    "esters_sum": "总酯 OAV (汇总)",
    "aroma_hops_sum": "酒花香气 OAV (汇总)",
    "acids_sum": "总酸 OAV (汇总)",
    "sulfur_sum": "硫化物 OAV (汇总)",
}


def fix_cp1252_utf8(text):
    """修复 2.csv / 6.csv / 8.xlsx 中的 UTF-8 希腊字母 CP1252 乱码。"""
    if not isinstance(text, str):
        return text
    try:
        return text.encode("cp1252").decode("utf-8")
    except Exception:
        return text


def infer_functional_group(col: str, chem_name: str, origin: str) -> str:
    """结合化学名称与官方来源构建简洁可解释的化学官能团归类。"""
    cl = f"{col} {chem_name}".lower()
    if col in SUMMARY_COLS:
        return "Summary"
    if col in {"ethanol..v.v.", "pH", "color.EBC.", "bitterness", "CO2.PSI.",
               "protein.g.L.", "betaglucan.mg.L.", "GFS", "unfermentables",
               "ammonia.mg.L.", "iron"}:
        return "Physicochemical & Matrix"
    if any(k in cl for k in ["dms", "h2s", "des", "cs2", "mesh", "so2", "sulf", "thiol", "thio"]):
        return "Sulfur compounds"
    if any(k in cl for k in ["acetate", "anoate", "oate", "butyrate", "valerate",
                             "propionate", "succinate", "lactate", "nicotinate", "ester"]):
        return "Esters"
    if any(k in cl for k in ["acetaldehyde", "butanal", "aldehyde", "furfural", "nonenal",
                             "decadienal", "hexanal", "octanal", "nonanal", "propanal", "pentanal"]):
        return "Aldehydes"
    if any(k in cl for k in ["butanedione", "ketone", "one", "damascenone", "lactone"]):
        return "Ketones & Lactones"
    if any(k in cl for k in ["linalool", "geraniol", "citronellol", "terpin", "humulene",
                             "caryophyllene", "nerolidol", "limonene", "pinene", "myrcene",
                             "ocimene", "farnes", "cadin", "selin", "germacr", "cymene", "borneol", "hop"]):
        return "Hop terpenoids"
    if any(k in cl for k in ["alcohol", "butanol", "propanol", "hexanol", "octanol", "glycerol",
                             "pentanol", "heptanol", "nonanol", "decanol", "undecanol", "hexenol", "phenol", "eugenol", "4vg", "guaiacol"]):
        if any(k in cl for k in ["phenol", "eugenol", "4vg", "guaiacol"]):
            return "Phenols"
        return "Higher alcohols & Polyols"
    if "acid" in cl:
        return "Organic acids"
    if any(k in cl for k in ["pyrazine", "furan", "pyrrole"]):
        return "Maillard heterocycles"
    return f"Other ({origin})"


def run_data_prep():
    print("[1/5] 读取原始只读附件...")
    df1 = pd.read_csv(RAW_DIR / "1.csv")
    df4 = pd.read_csv(RAW_DIR / "4.csv")
    df7 = pd.read_csv(RAW_DIR / "7.csv")
    bp = pd.read_excel(RAW_DIR / "8.xlsx", sheet_name="Beer Prices")
    thresh = pd.read_excel(RAW_DIR / "8.xlsx", sheet_name="Sensory thresholds")
    snames = pd.read_excel(RAW_DIR / "8.xlsx", sheet_name="Sensory names")
    cal = pd.read_excel(RAW_DIR / "8.xlsx", sheet_name="Calibrated chemical dataset")

    # 校验主键完整性
    assert len(df1) == 250 and df1["beer"].nunique() == 250
    assert set(df1["beer"]) == set(df4["beer"]) == set(df7["beer"]) == set(bp["beer"]) == set(cal["beer"])

    # 显式按整型主键 beer 升序规范化所有表，彻底消除行序差异
    df1 = df1.sort_values("beer").reset_index(drop=True)
    df4 = df4.sort_values("beer").reset_index(drop=True)
    df7 = df7.sort_values("beer").reset_index(drop=True)
    bp = bp.sort_values("beer").reset_index(drop=True)
    cal = cal.sort_values("beer").reset_index(drop=True)

    meta_cols = ["beer", "beer_id", "tasting_category_fine"]
    chem_cols = [c for c in df1.columns if c not in meta_cols]
    assert len(chem_cols) == 231
    block1_cols = chem_cols[:37]  # 36 靶向校准 + kcalperc
    assert set(BLOCK2_LINEAR_COLS).issubset(set(chem_cols))

    print("[2/5] 构建统一 log10 化学矩阵并记录三大区块与 LOD 元数据...")
    chem_unified = df1[meta_cols].copy()
    chem_unified = chem_unified.merge(bp[["beer", "tasting_category", "ABV"]], on="beer", how="left")
    chem_unified["is_low_no"] = (chem_unified["tasting_category_fine"] == "Low/No alcohol").astype(int)

    thresh_clean = thresh.copy()
    thresh_clean["chemical_name_clean"] = thresh_clean["chemical_name"].map(fix_cp1252_utf8)
    thresh_idx = thresh_clean.set_index("field_name_R")

    meta_records = []
    lod_flags = pd.DataFrame({"beer": df1["beer"]})
    block2_transform_log = {}

    for col in chem_cols:
        s = df1[col].astype(float).copy()
        na_cnt = int(s.isna().sum())
        if col in SUMMARY_COLS:
            block = "I_sum_log10"
        elif col in block1_cols:
            block = "I_cal_log10"
        elif col in BLOCK2_LINEAR_COLS:
            block = "II_cal_linear_to_log10"
        else:
            block = "III_gcms_log10"

        lod_val = np.nan
        lod_count = 0

        if block == "II_cal_linear_to_log10":
            # 将线性 mg/L 浓度按与区块 I 完全一致的规则转换到 log10 尺度
            pos_vals = s[s > 0]
            min_pos = float(pos_vals.min())
            zero_mask = (s <= 0) & s.notna()
            lod_linear = min_pos / 2.0
            lod_val = float(np.log10(lod_linear))
            lod_count = int(zero_mask.sum())
            s_log = pd.Series(np.nan, index=s.index, dtype=float)
            s_log[s > 0] = np.log10(s[s > 0])
            s_log[zero_mask] = lod_val
            chem_unified[col] = s_log.values
            block2_transform_log[col] = {
                "orig_min": float(s.min()),
                "orig_max": float(s.max()),
                "orig_skew": float(s.skew()),
                "log10_min": float(s_log.min()),
                "log10_max": float(s_log.max()),
                "log10_skew": float(s_log.skew()),
                "zero_count": lod_count,
                "na_count": na_cnt,
            }
            if lod_count > 0:
                lod_flags[f"det_{col}"] = (~zero_mask).astype(float)
                lod_flags.loc[s.isna(), f"det_{col}"] = np.nan
        elif block == "III_gcms_log10":
            chem_unified[col] = s.values
            is_lod = np.isclose(s.values, BLOCK3_LOD_CONST, atol=1e-6)
            lod_count = int(is_lod.sum())
            if lod_count > 0:
                lod_val = BLOCK3_LOD_CONST
                lod_flags[f"det_{col}"] = (~is_lod).astype(int)
        else:
            chem_unified[col] = s.values
            uniq = np.sort(s.dropna().unique())
            if len(uniq) >= 2 and np.isclose(uniq[1] - uniq[0], np.log10(2.0), atol=1e-4):
                lod_val = float(uniq[0])
                is_lod = np.isclose(s.values, lod_val, atol=1e-5)
                lod_count = int(is_lod.sum())
                lod_flags[f"det_{col}"] = (~is_lod).astype(int)

        # 元数据信息
        if col in thresh_idx.index:
            row_t = thresh_idx.loc[col]
            chem_name = str(row_t["chemical_name_clean"])
            origin = str(row_t["origin_paper"]) if pd.notna(row_t["origin_paper"]) else "Summary"
            unit = str(row_t["unit"]) if pd.notna(row_t["unit"]) else ""
            t_mean = float(row_t["threshold_mean"]) if pd.notna(row_t["threshold_mean"]) else np.nan
            t_med = float(row_t["threshold_median"]) if pd.notna(row_t["threshold_median"]) else np.nan
            aging = str(row_t["aging"]) if pd.notna(row_t["aging"]) else ""
        else:
            chem_name, origin, unit, t_mean, t_med, aging = col, "Unknown", "", np.nan, np.nan, ""

        is_internal_std = int(origin == "Internal standard solution")
        func_group = infer_functional_group(col, chem_name, origin)
        cn_name = CHEM_CN_MAP.get(col, chem_name)

        meta_records.append({
            "field_name_R": col,
            "chemical_name": chem_name,
            "cn_name": cn_name,
            "block": block,
            "origin_paper": origin,
            "functional_group": func_group,
            "unit": unit,
            "threshold_mean": t_mean,
            "threshold_median": t_med,
            "aging": aging,
            "is_summary": int(col in SUMMARY_COLS),
            "is_internal_std": is_internal_std,
            "na_count": na_cnt,
            "lod_count": lod_count,
            "lod_rate": lod_count / 250.0,
            "lod_value_log10": lod_val,
        })

    feat_meta = pd.DataFrame(meta_records)

    print("[3/5] 计算 43 项有阈值化合物的气味活度值 log10(OAV) 与机理风味比值...")
    oav_df = pd.DataFrame({"beer": chem_unified["beer"]})
    oav_cols = []
    for _, r in feat_meta.iterrows():
        col = r["field_name_R"]
        t_med = r["threshold_median"]
        if pd.notna(t_med) and t_med > 0:
            # 统一 log10(C) - log10(Threshold_median) = log10(OAV)
            oav_df[f"log10_OAV_{col}"] = chem_unified[col] - np.log10(t_med)
            oav_cols.append(col)

    # 关键酿造学机理交互特征（均为确定性物理变换，无目标信息泄漏）
    chem_unified["ratio_acetaldehyde_to_esters"] = chem_unified["acetaldehyde"] - chem_unified["esters_sum"]
    chem_unified["ratio_gfs_to_ethanol"] = chem_unified["GFS"] - chem_unified["ethanol..v.v."]
    chem_unified["ratio_unferm_to_gfs"] = chem_unified["unfermentables"] - chem_unified["GFS"]
    chem_unified["ratio_glycerol_to_ethanol"] = chem_unified["glycerol"] - chem_unified["ethanol..v.v."]
    chem_unified["ratio_esters_to_ethanol"] = chem_unified["esters_sum"] - chem_unified["ethanol..v.v."]
    chem_unified["ratio_hops_to_bitterness"] = chem_unified["aroma_hops_sum"] - chem_unified["bitterness"]

    print("[4/5] 清洗 4.csv 专家感官表与 7.csv 论坛感官表（剔除 3 个全空列）...")
    sensory_panel = df4.drop(columns=["beer_id"]).copy()
    forum_all_na = [c for c in df7.columns if df7[c].isna().all()]
    assert sorted(forum_all_na) == ["palate_acetaldehyde", "palate_acetate", "palate_dentist"]
    sensory_forum = df7.drop(columns=["beer_id"] + forum_all_na).copy()
    assert sensory_forum.isna().sum().sum() == 0

    # 保存所有标准化清洗数据集
    print("[5/5] 导出清洗产物至 data/processed/ 并执行自检...")
    chem_unified.to_csv(PROC_DIR / "chem_unified_log10.csv", index=False, encoding="utf-8-sig")
    feat_meta.to_csv(PROC_DIR / "feature_metadata.csv", index=False, encoding="utf-8-sig")
    lod_flags.to_csv(PROC_DIR / "lod_detection_flags.csv", index=False, encoding="utf-8-sig")
    oav_df.to_csv(PROC_DIR / "chem_log10_oav.csv", index=False, encoding="utf-8-sig")
    sensory_panel.to_csv(PROC_DIR / "sensory_panel_50d.csv", index=False, encoding="utf-8-sig")
    sensory_forum.to_csv(PROC_DIR / "sensory_forum_183d.csv", index=False, encoding="utf-8-sig")

    # 校验无无穷大
    num_vals = chem_unified[chem_cols].to_numpy()
    assert not np.isinf(num_vals).any(), "清洗矩阵中出现无穷大！"

    summary = {
        "n_samples": 250,
        "n_low_no": int(chem_unified["is_low_no"].sum()),
        "n_chem_total": len(chem_cols),
        "n_internal_std_flagged": int(feat_meta["is_internal_std"].sum()),
        "n_block2_log10_aligned": len(BLOCK2_LINEAR_COLS),
        "n_oav_compounds": len(oav_cols),
        "n_panel_sensory": sensory_panel.shape[1] - 2,
        "n_forum_sensory_valid": sensory_forum.shape[1] - 2,
        "forum_dropped_all_na": forum_all_na,
        "remaining_na_in_chem": int(chem_unified[chem_cols].isna().sum().sum()),
        "block2_skew_median_before": float(np.median([v["orig_skew"] for v in block2_transform_log.values()])),
        "block2_skew_median_after": float(np.median([v["log10_skew"] for v in block2_transform_log.values()])),
        "block2_transform_details": block2_transform_log,
    }
    with open(PROC_DIR / "prep_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("数据清洗完成！核心核验指标：")
    print(f"  - 样本数: {summary['n_samples']} (Low/No alcohol: {summary['n_low_no']})")
    print(f"  - 区块 II 33 列补做 log10 前中位偏度: {summary['block2_skew_median_before']:.3f} -> 变换后: {summary['block2_skew_median_after']:.3f}")
    print(f"  - 计算 OAV 化合物数: {summary['n_oav_compounds']}")
    print(f"  - 保留未插补 NA 数 (交由折内拟合): {summary['remaining_na_in_chem']}")
    print(f"  - 专家感官维数: {summary['n_panel_sensory']}；有效论坛感官维数: {summary['n_forum_sensory_valid']} (剔除 3 全空列)")


if __name__ == "__main__":
    run_data_prep()
