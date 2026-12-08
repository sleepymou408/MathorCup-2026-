"""统一数据层（Team Contract v1.0 §2 五条铁律）。

- 唯一主键 beer（1–250），严禁用 beer_id 合并
- 1.csv ↔ 2.csv 按位置 1:1 对齐（不按乱码 chemical_name 匹配）
- 7.csv 固定删除 3 个全空列
- 8.xlsx 的 GBM importance/SHAP 严禁进入任何监督训练
- 折内预处理：插补、标准化、eps_j、阈值、共形分位数一律在当前训练折内拟合
"""
import os
import json

import numpy as np
import pandas as pd

from shared.contract_config import (
    DATA_DIR, SHARED_DIR, LOG10_37, IDENTITY_33, DERIVED_5, LOD_GLOBAL_FLOOR,
    COARSE_MAP_Q2_22, LOW_NO_ALL_8, LOW_NO_STRICT_6,
    CORE_40, SENS_50, AF_30,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = DATA_DIR
DROP_7 = ["palate_acetaldehyde", "palate_acetate", "palate_dentist"]


def load_raw():
    """按 beer 对齐读取 1/4/7（只读，不做任何变换）。

    注意：8.xlsx 含 `GBM importance MDI` 与 `GBM SHAP Values` 两张泄露敏感表，
    此处**不整本打开**。需要阈值等许可表时，由使用方显式指定 sheet_name 与 usecols
    单独读取（见 q1/04_counterfactual_recipes.py 的气味阈值读取）。
    """
    t1 = pd.read_csv(os.path.join(DATA, "1.csv"))
    t4 = pd.read_csv(os.path.join(DATA, "4.csv"))
    t7 = pd.read_csv(os.path.join(DATA, "7.csv"))

    for name, df in (("1.csv", t1), ("4.csv", t4), ("7.csv", t7)):
        assert "beer" in df.columns, f"{name} 缺少 beer 主键"
        assert sorted(df["beer"].tolist()) == list(range(1, 251)), f"{name} 的 beer 不是 1–250 完整集"
        df.sort_values("beer", inplace=True)
        df.reset_index(drop=True, inplace=True)

    t1 = t1.copy()
    t1["coarse"] = t1["tasting_category_fine"].map(COARSE_MAP_Q2_22)
    assert t1["coarse"].notna().all(), "存在未映射的细类"

    t7 = t7.drop(columns=[c for c in DROP_7 if c in t7.columns])
    assert t7.shape[1] == 189 - 3, f"7.csv 清洗后应为 186 列，实际 {t7.shape[1]}"

    return dict(t1=t1, t4=t4, t7=t7)


def chem_fields():
    """231 项化学输入字段 = 226 基础 + 5 派生（顺序固定，与 2.csv 位置一致）。"""
    t1 = pd.read_csv(os.path.join(DATA, "1.csv"), nrows=1)
    meta = {"beer", "beer_id", "tasting_category_fine"}
    return [c for c in t1.columns if c not in meta]


def eps_for(column, train_idx):
    """eps_j = 0.5 * min(x[x>0])，只用训练折计算（防泄露）。"""
    x = column[train_idx]
    pos = x[np.isfinite(x) & (x > 0)]
    return 0.5 * float(pos.min()) if pos.size else 1e-6


def transform(series, field, train_idx):
    """按协议三态台账变换到分析尺度。

    LOG10_37      : 存储值已是 log10(物理量)，直接使用
    IDENTITY_33   : log10(max(x,0) + eps_j)，eps_j 由训练折估计（单调保序）
    其余 161 列    : 保留原表尺度
    """
    x = pd.to_numeric(series, errors="coerce").to_numpy(float)
    if field in LOG10_37:
        return x, "log10"
    if field in IDENTITY_33:
        eps = eps_for(x, train_idx)
        return np.log10(np.maximum(x, 0.0) + eps), "identity->log10(max+eps)"
    return x, "raw"


def build_matrix(t1=None, train_idx=None):
    """返回 (X, fields, scale_tags)。train_idx 为 eps 的拟合样本（默认全样本）。"""
    if t1 is None:
        t1 = pd.read_csv(os.path.join(DATA, "1.csv")).sort_values("beer").reset_index(drop=True)
    fields = chem_fields()
    if train_idx is None:
        train_idx = np.arange(len(t1))
    cols, tags = [], {}
    for f in fields:
        v, tag = transform(t1[f], f, train_idx)
        cols.append(v)
        tags[f] = tag
    return np.column_stack(cols), fields, tags


def masks(t1=None, fields=None):
    """双掩码：M=真缺失, C=检出限左删失（精确等于 LOD 平台值）。"""
    if t1 is None:
        t1 = pd.read_csv(os.path.join(DATA, "1.csv")).sort_values("beer").reset_index(drop=True)
    if fields is None:
        fields = chem_fields()
    raw = t1[fields].to_numpy(float)
    M = ~np.isfinite(raw)
    C = np.isclose(raw, LOD_GLOBAL_FLOOR, atol=1e-9) & np.isfinite(raw)
    return M, C


def cohort(t1, kind="C1"):
    """Q1 的粗类内比较口径。

    kind='C1'      : Low/No alcohol 的基底粗类 = C1_Pale_Crisp（协议 §3 注）
    kind='core2'   : 仅 Blond + Pils/Lager（敏感性）
    kind='strict6' : 7 粗类口径下 Low/No 独立成类，用于说明为何不可直接执行
    """
    is_lna = t1["beer"].isin(LOW_NO_ALL_8).to_numpy()
    if kind == "C1":
        ctl = (t1["coarse"] == "C1_Pale_Crisp").to_numpy() & ~is_lna
    elif kind == "core2":
        ctl = t1["tasting_category_fine"].isin(["Blond", "Pils/Lager"]).to_numpy() & ~is_lna
    else:
        raise ValueError(kind)
    return is_lna, ctl


def sensory(t4, which="core40"):
    cols = {"core40": CORE_40, "full50": SENS_50, "af30": AF_30}[which]
    return t4[cols].to_numpy(float), cols


def q1_splits():
    """Present the locked Q2 index arrays in Q1's original one-based convention."""
    records = json.loads((SHARED_DIR / "splits_3x5.json").read_text(encoding="utf-8"))["splits"]
    result = []
    for record in records:
        train = [i + 1 for i in record["train_idx"]]
        test = [i + 1 for i in record["test_idx"]]
        if test != record["test_beers"]:
            raise ValueError("Locked beer IDs and row positions disagree")
        result.append(dict(repeat=record["repeat"] + 1, fold=record["fold"] + 1, train=train, test=test))
    return result


def community_map():
    """Use the contract graph's named members and its explicit isolated indices."""
    graph = json.loads((SHARED_DIR / "louvain_communities_231.json").read_text(encoding="utf-8"))
    isolated = set(graph["isolated_indices"])
    mapping = dict(zip(graph["isolated_columns"], ["isolated"] * len(isolated), strict=True))
    for group in graph["communities"]:
        label = group["community_id"]
        for i, name in zip(group["indices"], group["columns"], strict=True):
            if i in isolated or name in mapping or "C" + str(graph["node_to_comm"][str(i)]) != label:
                raise ValueError("Conflicting chemical community assignments")
            mapping[name] = label
    if len(mapping) != len(graph["node_to_comm"]):
        raise ValueError("Incomplete chemical community assignments")
    return mapping
