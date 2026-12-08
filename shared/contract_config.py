"""
Global locked configuration for 2026 MathorCup Track A Semifinal (Semifinal-Contract-v1.0).
Strictly synced with `团队并行开发_全局口径与接口锁定协议.md`.
"""
from pathlib import Path

# ==================== 0. 路径配置 ====================
PROJECT_ROOT = Path(__file__).resolve().parent.parent
# 附件目录容错：本仓库把 附件/ 放在仓库根；部分本地环境放在同名子目录下。
_DATA_CANDIDATES = (
    PROJECT_ROOT / "附件",
    PROJECT_ROOT / "2026年MathorCup大数据挑战赛-赛道A复赛" / "附件",
)
DATA_DIR = next((p for p in _DATA_CANDIDATES if p.is_dir()), _DATA_CANDIDATES[0])
SHARED_DIR = PROJECT_ROOT / "shared"
Q2_DIR = PROJECT_ROOT / "q2"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
OUTPUT_Q2_DIR = OUTPUT_DIR / "q2"
OUTPUT_SHARED_DIR = OUTPUT_DIR / "shared"

# ==================== 1. 随机种子与统一交叉验证协议 ====================
GLOBAL_SEED = 2026
CV_N_SPLITS = 5
CV_N_REPEATS = 3

# 问题二统一缺失压力测试档位与蒙特卡洛抽样次数
MISSING_RATES = [0.0, 0.3, 0.5, 0.7]
MCAR_REPEATS = 5          # 固定掩码种子: 202600 + repeat_idx * 100 + int(rate * 100)
CONFORMAL_ALPHA = 0.10    # 目标名义覆盖率 1 - alpha = 90%

# 统一视觉配色方案
PALETTE = {
    "navy": "#243B53",
    "teal": "#17616B",
    "amber": "#B45309",
    "red": "#B91C1C",
    "slate": "#64748B",
    "light_bg": "#F8FAFC",
}

# ==================== 2. 1.csv 三态尺度台账与双掩码规则 ====================
# (A) 已核实精确 log10 变换（37列，含全部理化指标；还原物理浓度用 10**x）
LOG10_37 = [
    "acetaldehyde", "CS2", "DES", "DMS", "ethyl_2.methyl_butyrate",
    "ethyl_acetate", "ethyl_decanoate", "ethyl_hexanoate", "ethyl_isovalerate",
    "ethyl_octanoate", "ethyl_propionate", "H2S", "isoamyl_alcohol",
    "isobutanol", "isobutyl_acetate", "isopentyl_acetate", "MeSH",
    "octyl_acetate", "phenethyl_acetate", "phenethyl_alcohol", "X4VG",
    "SO2.mg.L.", "acetic_acid.g.L.", "ammonia.mg.L.", "color.EBC.",
    "betaglucan.mg.L.", "lactic_acid.mg.L.", "glycerol", "iron", "pH",
    "protein.g.L.", "bitterness", "GFS", "ethanol..v.v.", "CO2.PSI.",
    "unfermentables", "kcalperc",
]

# (B) 已核实线性原值 GC-MS 标定列（33列；建模前统一做单调保序压缩 log10(max(x,0)+eps_j)）
#     其中 eps_j = 0.5 * min(x[x > 0])（严格在训练折内计算，不改变 2.csv Spearman 秩结构）
IDENTITY_33 = [
    "X2.3.butanedione", "X3.methylbutanal", "ethyl.isobutyrate", "ethyl.butyrate",
    "X2.methyltetrahydrofuran.3.one", "methylpyrazine", "furfural", "X3Z.hexenol",
    "n.hexanol", "styrene", "ethyl.pentanoate", "amyl.acetate", "benzaldehyde",
    "X5.methylfurfural", "X2.ethyl.3.methylpyrazine", "hexyl.acetate",
    "benzyl.alcohol", "phenylacetaldehyde", "X.E..beta.ocimene", "linalool",
    "X.E..2.nonenal", "diethyl.succinate", "X1.alpha.terpineol", "ethyl.nicotinate",
    "citronellol", "geraniol", "X.E.E..2.4.decadienal", "eugenol",
    "gamma.nonalactone", "X.E..beta.damascenone", "E.caryophyllene",
    "alpha.humulene", "Z.nerolidol",
]

# (C) 其余 161 列保留原表尺度（含4个派生汇总列；注：X3.methyl.2.butenal 在表8标为内标）
DERIVED_5 = ["kcalperc", "esters_sum", "aroma_hops_sum", "acids_sum", "sulfur_sum"]
INTERNAL_STANDARD_FLAG = ["X3.methyl.2.butenal"]

# (D) 双掩码规则
LOD_GLOBAL_FLOOR = -1.81781854

# (E) 7.csv 全空列
SEVEN_EMPTY_COLS = ["palate_acetaldehyde", "palate_acetate", "palate_dentist"]

# ==================== 3. 22 细类 -> 6 大酿造粗类静态映射 ====================
COARSE_MAP_FULL_21 = {
    # C1 淡爽拉格/金艾 (Pale/Crisp, n=73)
    "Blond": "C1_Pale_Crisp",
    "Hoppy": "C1_Pale_Crisp",
    "Pils/Lager": "C1_Pale_Crisp",
    "Saison": "C1_Pale_Crisp",
    "Brut": "C1_Pale_Crisp",
    # C2 小麦/香料 (Wheat/Spiced, n=12)
    "Wheat": "C2_Wheat_Spiced",
    # C3 琥珀/深色麦芽 (Amber/Dark Malt, n=61)
    "Amber": "C3_Amber_Dark",
    "Brown": "C3_Amber_Dark",
    "Dubbel": "C3_Amber_Dark",
    "Stout/Porter": "C3_Amber_Dark",
    "Christmas": "C3_Amber_Dark",
    "Scotch": "C3_Amber_Dark",
    # C4 烈性修道院 (Strong Abbey, n=46)
    "Tripel": "C4_Strong_Abbey",
    "Strong ale": "C4_Strong_Abbey",
    # C5 酸啤/野菌 (Sour/Wild, n=42)
    "Lambic": "C5_Sour_Wild",
    "Kriek": "C5_Sour_Wild",
    "West Flanders ale": "C5_Sour_Wild",
    "Brett/cofermented": "C5_Sour_Wild",
    "Flanders old brown": "C5_Sour_Wild",
    "Faro": "C5_Sour_Wild",
    # C6 果味啤酒 (Fruitbeer, n=8)
    "Fruitbeer": "C6_Fruitbeer",
}

COARSE_MAP_Q2_22 = {**COARSE_MAP_FULL_21, "Low/No alcohol": "C0_Low_No"}

LOW_NO_ALL_8 = [10, 86, 2, 83, 40, 155, 141, 223]
LOW_NO_STRICT_6 = [10, 86, 2, 83, 40, 223]
LOW_NO_BENCHMARK_BEER = 223  # 0.00% ABV, overall = -0.141

# ==================== 4. 4.csv 感官维度口径与 3.xlsx 父子拓扑 ====================
AF_30 = [
    "A_malt_all", "A_malt_grain", "A_malt_bread", "A_malt_cara", "A_malt_burn",
    "A_hops_all", "A_hops_citrus", "A_hops_tropical", "A_hops_noble", "A_hops_woody",
    "A_esters_all", "A_esters_ethac", "A_esters_isoaa", "A_esters_flower", "A_esters_fruity",
    "F_malt_all", "F_malt_grain", "F_malt_bread", "F_malt_cara", "F_malt_burn",
    "F_hops_all", "F_hops_citrus", "F_hops_tropical", "F_hops_noble", "F_hops_woody",
    "F_esters_all", "F_esters_ethac", "F_esters_isoaa", "F_esters_flower", "F_esters_fruity",
]
CORE_40 = AF_30 + [
    "acidity", "bitternes", "sweetness",        # 3 基础味觉
    "orange", "coriander", "clove",             # 3 香料特征
    "alcohol", "aftertaste", "body", "co2",     # 4 口腔质感
]
EXCL_10 = [
    "dms", "diacetyl", "X4vg", "t2n", "stale_hops", "metallic",  # 6 缺陷（前5项独立进任务③）
    "lactic", "acetic", "barnyard",                              # 3 极稀疏兰比克野菌维
    "overall",                                                   # 1 全局综合喜好分
]
SENS_50 = CORE_40 + EXCL_10

# 3.xlsx 6->24 父子门控拓扑（原卡公式 =IF(ISBLANK(C_child),0,Q_parent)）
RUBRIC_PARENT_CHILD = {
    "A_malt_all":   ["A_malt_grain", "A_malt_bread", "A_malt_cara", "A_malt_burn"],
    "A_hops_all":   ["A_hops_citrus", "A_hops_tropical", "A_hops_noble", "A_hops_woody"],
    "A_esters_all": ["A_esters_ethac", "A_esters_isoaa", "A_esters_flower", "A_esters_fruity"],
    "F_malt_all":   ["F_malt_grain", "F_malt_bread", "F_malt_cara", "F_malt_burn"],
    "F_hops_all":   ["F_hops_citrus", "F_hops_tropical", "F_hops_noble", "F_hops_woody"],
    "F_esters_all": ["F_esters_ethac", "F_esters_isoaa", "F_esters_flower", "F_esters_fruity"],
}

# 3.xlsx 6 大语义块（供 Q2 跨输出岭校正分组）
RUBRIC_BLOCKS = {
    "malt_10":   ["A_malt_all", "A_malt_grain", "A_malt_bread", "A_malt_cara", "A_malt_burn",
                  "F_malt_all", "F_malt_grain", "F_malt_bread", "F_malt_cara", "F_malt_burn"],
    "hops_10":   ["A_hops_all", "A_hops_citrus", "A_hops_tropical", "A_hops_noble", "A_hops_woody",
                  "F_hops_all", "F_hops_citrus", "F_hops_tropical", "F_hops_noble", "F_hops_woody"],
    "esters_10": ["A_esters_all", "A_esters_ethac", "A_esters_isoaa", "A_esters_flower", "A_esters_fruity",
                  "F_esters_all", "F_esters_ethac", "F_esters_isoaa", "F_esters_flower", "F_esters_fruity"],
    "palate_7":  ["acidity", "bitternes", "sweetness", "alcohol", "aftertaste", "body", "co2"],
    "faults_6":  ["dms", "diacetyl", "X4vg", "t2n", "stale_hops", "metallic"],
    "style_7":   ["orange", "coriander", "clove", "lactic", "acetic", "barnyard", "overall"],
}

# ==================== 5. 五项缺陷风险口径与原表缺测名单 ====================
DEFECT_5_SENSORY = ["dms", "diacetyl", "X4vg", "t2n", "stale_hops"]
DEFECT_MAIN_TAU = 1.0                 # 主口径统一阈值：4.csv 并集阳性 56/250 (22.4%)
DEFECT_SENSITIVITY_TAUS = [0.8, 1.0, 1.2]

DEFECT_CHEM_THRESHOLDS = {
    "DMS":              {"col": "DMS",              "unit": "ug/L", "mean": 17.25,     "median": 19.0, "scale": "log10"},
    "Diacetyl":         {"col": "X2.3.butanedione", "unit": "mg/L", "mean": 0.29925,   "median": 0.09, "scale": "identity"},
    "4VG":              {"col": "X4VG",             "unit": "mg/L", "mean": 0.206333,  "median": 0.20, "scale": "log10"},
    "trans-2-nonenal":  {"col": "X.E..2.nonenal",   "unit": "mg/L", "mean": None,      "median": None, "scale": "identity"},
}

# 1.csv 中 X2.3.butanedione 显式缺测的 9 款酒
MISSING_DIACETYL_BEERS = [33, 44, 223, 26, 176, 129, 119, 28, 199]


def mcar_mask_seed(repeat_idx: int, rate: float) -> int:
    """Deterministic MCAR mask seed locked by contract."""
    return 202600 + int(repeat_idx) * 100 + int(round(rate * 100))

# ==================== 8. 图件命名（来自 Q1 分支，Q2 分支缺失）====================
FIG_DPI = 300
FIG_FORMATS = ("png", "pdf")
Q1_FIGURES = ["fig2_q1_matching_volcano", "fig3_q1_shap_mediation_kaggle",
              "fig4_q1_counterfactual_radar"]
Q2_FIGURES = ["fig5_q2_architecture", "fig6_q2_pdr_ablation", "fig7_q2_conformal_dashboard"]
