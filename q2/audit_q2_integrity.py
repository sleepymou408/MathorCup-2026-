"""Read-only Q2 integrity audit. Run from the project root with python -m q2.audit_q2_integrity."""
from __future__ import annotations

import argparse
import ast
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
from itertools import product
import json
from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from threadpoolctl import threadpool_limits

from shared import contract_config as cfg
from shared import data_loader as dl
from q2.copula_imputer import NonparanormalCopulaImputer
from q2.eb_defect_risk import HierarchicalEBStyleThreshold

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/q2"
SPLITS = ROOT / "shared/splits_3x5.json"
PROTOCOL = ROOT / "团队并行开发_全局口径与接口锁定协议.md"
FILES = ["q2_fold_level_records.csv", "q2_cv_metrics_by_missing_rate.csv",
         "q2_conformal_calibration.csv", "q2_style_eb_threshold_comparison.csv",
         "q2_batch_demo_cases.json"]
PRIOR = ("A1、Full、Full_ResMAE 使用附件 2.csv 的全 250 款酒相关矩阵先验。"
         "A3 每个外折仅用 200 款训练酒重算 Spearman 和 Louvain。"
         "同折同掩码的 Full 与 A3 差值衡量切换图先验及其调参流程的影响。")
OOF = ("表中为 Mask-Conditional OOF-Conformal 在现有外折上的经验覆盖率与平均区间宽度。"
       "名义覆盖率为 90%，这些统计量不能给出标准 CV+ 理论保证。")
RATES = (0., .3, .5, .7)
FOLD_IDS = {f"r{r}_f{f}" for r, f in product(range(3), range(5))}


class Check:
    def __init__(self):
        self.errors = []
        self.warnings = []
        self.evidence = {}

    def need(self, ok, message):
        if not ok:
            self.errors.append(message)

    def result(self):
        return dict(status="FAIL" if self.errors else "WARN" if self.warnings else "PASS",
                    errors=self.errors, warnings=self.warnings, evidence=self.evidence)


def sources():
    return sorted(p for d in ("shared", "q2") for p in (ROOT / d).glob("*.py")
                  if p.resolve() != Path(__file__).resolve())


def literal(node, env):
    """Read only literal contract expressions, including lists joined by + and dict unpacking."""
    if isinstance(node, ast.Name):
        return env[node.id]
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return literal(node.left, env) + literal(node.right, env)
    if isinstance(node, ast.Dict):
        result = {}
        for k, v in zip(node.keys, node.values):
            if k is None:
                result.update(literal(v, env))
            else:
                result[literal(k, env)] = literal(v, env)
        return result
    return ast.literal_eval(node)


def static_leakage_scan(c):
    block = next(x for x in re.findall(r"```python\s*\n(.*?)```", PROTOCOL.read_text("utf-8-sig"), re.S)
                 if "GLOBAL_SEED" in x)
    locks = {}
    for n in ast.parse(block).body:
        if isinstance(n, ast.Assign):
            key = n.targets[0].id
            locks[key] = literal(n.value, locks)
            expected = locks[key]
            if key == "DEFECT_CHEM_THRESHOLDS":
                # The implementation annotates each locked record with its input scale.
                # Validate that extra field against the two locked column lists.
                actual = getattr(cfg, key)
                expected = {k: dict(v) for k,v in expected.items()}
                for chem,v in expected.items():
                    if "scale" in actual.get(chem, {}):
                        if v["col"] in locks["LOG10_37"]:
                            v["scale"] = "log10"
                        elif v["col"] in locks["IDENTITY_33"]:
                            v["scale"] = "identity"
            c.need(getattr(cfg, key, None) == expected, f"合同常量不符 {key}")
    c.need(all(cfg.mcar_mask_seed(i, r) == 202600 + i*100 + round(r*100)
               for i, r in product(range(5), RATES)), "MCAR 基础种子公式不符")
    inventory, seed_sites, key_sites, imports, offsets = [], [], [], {}, []
    c.evidence.update(contract_keys=list(locks), files=inventory, seed_sites=seed_sites,
                      alignment_sites=key_sites, contract_imports=imports, mask_offsets=offsets,
                      scope="AST 扫描可见的调用、参数及常量，不能证明任意动态 Python 无泄露。")
    param_map = dict(seed="GLOBAL_SEED", random_state="GLOBAL_SEED", fold_seed="GLOBAL_SEED",
                     match_tau="DEFECT_MAIN_TAU", tau="DEFECT_MAIN_TAU",
                     RATES="MISSING_RATES", eval_rates="MISSING_RATES",
                     alpha_safe="CONFORMAL_ALPHA", alpha_defect="CONFORMAL_ALPHA",
                     mcar_repeats="MCAR_REPEATS")
    for p in sources():
        path = p.relative_to(ROOT).as_posix()
        inventory.append(path)
        tree = ast.parse(p.read_text("utf-8-sig"), filename=path)
        imports[path] = []
        aliases = {}
        assignments = {}
        for n in ast.walk(tree):
            if isinstance(n, ast.ImportFrom):
                for a in n.names:
                    aliases[a.asname or a.name] = a.name
                    if (n.module or "").endswith("contract_config"):
                        imports[path].append(a.name)
            if isinstance(n, (ast.Assign, ast.AnnAssign)) and n.value is not None:
                for t in n.targets if isinstance(n, ast.Assign) else [n.target]:
                    if isinstance(t, ast.Name):
                        assignments.setdefault(t.id, []).append(n.value)

        def strings(expr, seen=frozenset()):
            vals = []
            for item in ast.walk(expr):
                if isinstance(item, ast.Constant) and isinstance(item.value, str):
                    vals.append(item.value.lower())
                if isinstance(item, ast.Attribute):
                    vals.append(item.attr.lower())
                if isinstance(item, ast.Name) and item.id not in seen:
                    for rhs in assignments.get(item.id, []):
                        vals.extend(strings(rhs, seen | {item.id}))
            return vals

        def beer_column(expr, seen=frozenset()):
            # Trace a column vector, without treating a JSON display field such as
            # case["beer_id"] or an integer function argument as a merge by itself.
            for item in ast.walk(expr):
                if isinstance(item, ast.Subscript) and "beer_id" in strings(item.slice):
                    return True
                if isinstance(item, ast.Attribute) and item.attr == "beer_id":
                    return True
                if isinstance(item, ast.Name) and item.id not in seen:
                    if any(beer_column(rhs, seen | {item.id}) for rhs in assignments.get(item.id, [])):
                        return True
            return False

        def inspect_arg(name, expr, loc):
            key = param_map.get(name, aliases.get(name, name))
            if name == "alpha" and p.name == "conformal_engine.py":
                key = "CONFORMAL_ALPHA"
            if key not in locks or expr is None:
                return
            if key == "GLOBAL_SEED":
                seed_sites.append([loc, ast.unparse(expr)])
            if p.name == "contract_config.py":
                return
            try:
                v = literal(expr, locks | {a: locks[b] for a, b in aliases.items() if b in locks})
            except (ValueError, TypeError, KeyError):
                # Common deterministic forwarding and arithmetic on the inherited seed.
                if key == "GLOBAL_SEED" and not any(
                    (isinstance(e, ast.Name) and e.id in ("seed", "fold_seed", "random_state", "GLOBAL_SEED"))
                    or (isinstance(e, ast.Attribute) and e.attr in ("seed", "random_state", "GLOBAL_SEED"))
                    or (isinstance(e, ast.Name) and e.id == "mcar_mask_seed")
                    for e in ast.walk(expr)
                ):
                    c.warnings.append(f"{loc} 未解析的种子来源 {ast.unparse(expr)}")
                elif key != "GLOBAL_SEED" and name in locks:
                    c.warnings.append(f"{loc} 未解析的锁定值 {name}")
                return
            expected = locks[key]
            if isinstance(expected, list) and isinstance(v, tuple):
                v = list(v)
            c.need(v == expected, f"{loc} {name}={v!r} 与 {key} 不符")

        docs = {id(n.body[0].value) for n in ast.walk(tree)
                if isinstance(n, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                and n.body and ast.get_docstring(n, clean=False) is not None}
        for n in ast.walk(tree):
            loc = f"{path}:{getattr(n, 'lineno', 0)}"
            if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in docs:
                if re.search(r"gbm\s+(importance\s+mdi|shap\s+values)", n.value, re.I):
                    c.errors.append(f"{loc} 引用了禁用 GBM 列")
            if isinstance(n, ast.Subscript) and isinstance(n.value, ast.Attribute) and n.value.attr == "loc":
                if beer_column(n.slice):
                    c.errors.append(f"{loc} loc 用 beer_id 取行对齐")
            if isinstance(n, ast.Assign) and any(isinstance(t, ast.Attribute) and t.attr == "index" for t in n.targets):
                if beer_column(n.value):
                    c.errors.append(f"{loc} 用 beer_id 建索引")
            if isinstance(n, (ast.Assign, ast.AnnAssign)) and n.value is not None:
                for t in n.targets if isinstance(n, ast.Assign) else [n.target]:
                    if isinstance(t, (ast.Name, ast.Attribute)):
                        inspect_arg(t.id if isinstance(t, ast.Name) else t.attr, n.value, loc)
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                args = n.args.posonlyargs + n.args.args
                for a, v in zip(reversed(args), reversed(n.args.defaults)):
                    inspect_arg(a.arg, v, loc)
                for a, v in zip(n.args.kwonlyargs, n.args.kw_defaults):
                    inspect_arg(a.arg, v, loc)
            if not isinstance(n, ast.Call):
                continue
            call_name = ast.unparse(n.func)
            fn = call_name.split(".")[-1]
            fn = aliases.get(fn, fn)
            if ((call_name.rpartition(".")[0] in ("np.random", "numpy.random", "random") and
                 fn in {"rand","randn","random","randint","shuffle","choice","sample","permutation","normal","uniform"})):
                c.warnings.append(f"{loc} 使用全局 RNG {call_name}，需核实其种子")
            kws = {k.arg: k.value for k in n.keywords}
            for k, v in kws.items():
                inspect_arg(k, v, loc)
            if fn in {"default_rng", "RandomState", "manual_seed", "seed"}:
                val = next(iter(n.args), kws.get("seed"))
                if val is None:
                    c.errors.append(f"{loc} RNG 没有显式种子")
                else:
                    inspect_arg("seed", val, loc)
            if fn in {"merge", "join", "merge_asof", "merge_ordered", "align", "set_index", "array_equal",
                      "reindex", "reindex_like", "sort_values", "sort_index", "get_indexer", "map"}:
                if fn == "join" and isinstance(n.func, ast.Attribute) and isinstance(n.func.value, ast.Constant):
                    continue  # str.join
                operands = list(n.args) + list(kws.values())
                if isinstance(n.func, ast.Attribute) and fn in {"map", "align", "get_indexer"}:
                    operands.append(n.func.value)
                key_sites.append([loc, fn])
                if any("beer_id" in strings(v) for v in operands):
                    c.errors.append(f"{loc} {fn} 用到了 beer_id，检查对齐键")
                elif fn in {"merge", "merge_asof", "merge_ordered"} and not (
                    {"on","left_on","right_on"} & kws.keys()
                ) and len(n.args) < 3:
                    c.warnings.append(f"{loc} {fn} 未显式声明对齐键")
            if fn in {"read_excel", "load_workbook", "ExcelFile", "open"}:
                operands = list(n.args[:1]) + [kws[k] for k in ("io","filename","file") if k in kws]
                if any(any("8.xlsx" in s for s in strings(v)) for v in operands):
                    cols = kws.get("usecols")
                    try:
                        whitelist = ast.literal_eval(cols) if cols else None
                    except (ValueError, TypeError):
                        whitelist = None
                    sheet = kws.get("sheet_name", n.args[1] if len(n.args) > 1 else None)
                    if fn == "read_excel" and cols is None and isinstance(sheet, ast.Constant) and sheet.value is None:
                        c.errors.append(f"{loc} 全工作簿全列读取会包含禁列")
                    elif fn == "read_excel" and cols is None and sheet is None:
                        c.warnings.append(f"{loc} 未限制 8.xlsx 工作表或列，需排除读入禁列")
                    elif not (isinstance(whitelist, (list, tuple)) and whitelist
                            and all(isinstance(x, str) for x in whitelist)):
                        c.warnings.append(f"{loc} 打开 8.xlsx 时不能确认仅选择许可列")
            if fn == "generate_mcar_mask" and "extra_seed_offset" in kws:
                offset = ast.unparse(kws["extra_seed_offset"])
                offsets.append([loc, offset])
                if p.name == "run_q2.py" and offset != "0":
                    c.warnings.append(f"{loc} 外折评测使用基础种子加 {offset}，与协议仅列基础公式有差异")

def data_contract_check(c, ds, payload):
    # Compare to raw 2.csv, before the loader symmetrizes it and overwrites the diagonal.
    x1 = pd.read_csv(cfg.DATA_DIR / "1.csv")
    y4 = pd.read_csv(cfg.DATA_DIR / "4.csv")
    chem = x1.drop(columns=["beer", "beer_id", "beer_name", "tasting_category_fine"], errors="ignore")
    corr = chem.corr(method="spearman").to_numpy()
    matrix = pd.read_csv(cfg.DATA_DIR / "2.csv")
    target = matrix.iloc[:, int(matrix.shape[1] == 232):].to_numpy(float)
    c.need(target.shape == corr.shape == (231, 231), "相关矩阵形状不符")
    err = float(np.max(np.abs(corr - target)))
    c.need(err < 1e-12, "1.csv 与未经对称化的 2.csv 位置相关误差超限")
    c.need(ds.chem_cols == list(chem.columns) and np.array_equal(
        chem.iloc[np.argsort(x1.beer)].to_numpy(), ds.X_raw, equal_nan=True), "载入的化学矩阵未按 beer 和原始列序对齐")
    c.need(all(sorted(v) == list(range(1, 251)) for v in (x1.beer, y4.beer, ds.beer_ids)),
           "原始表或载入数据的整数主键不是完整的 1..250")
    c.need(np.array_equal(ds.Y_sens, y4.set_index("beer").loc[ds.beer_ids, cfg.SENS_50]), "感官行对齐失败")
    flags = ds.Y_sens[cfg.DEFECT_5_SENSORY].to_numpy() > 1.0
    totals = flags.sum(axis=0).tolist()
    positives = int(flags.any(axis=1).sum())
    holes = int(ds.Y_sens.isna().sum().sum())
    c.need(ds.X_raw.shape == (250, 231) and ds.M_orig.sum() == 73
           and np.array_equal(ds.M_orig, np.isnan(ds.X_raw)), "化学形状或原始缺失掩码错误")
    c.need(ds.Y_sens.shape == (250, 50) and np.isfinite(ds.Y_sens).all().all(), "感官形状或有限性错误")
    c.need(positives == 56 and totals == [13, 14, 21, 7, 8] and
           np.array_equal(ds.Y_defect_5, flags) and np.array_equal(ds.y_defect_union, flags.any(axis=1)),
           "tau=1.0 的标签或计数错误")
    splits = payload["splits"]
    c.evidence.update(X_raw_shape=list(ds.X_raw.shape), M_orig_sum=int(ds.M_orig.sum()),
                      Y_sens_shape=list(ds.Y_sens.shape), sensory_missing=holes, spearman_max_abs_error=err,
                      defect_counts=totals, defect_union=positives, defect_union_rate=positives/len(flags),
                      n_splits=len(splits), split_details={})
    c.need([payload[k] for k in ("seed", "n_splits", "n_repeats", "n_samples")] == [2026, 5, 3, 250],
           "划分元数据错误")
    c.need(len(splits) == 15 and {s["split_id"] for s in splits} == FOLD_IDS, "缺少、重复或未知外折")
    tests = {r: [] for r in range(3)}
    for s in splits:
        sid, tr, te = s["split_id"], s["train_idx"], s["test_idx"]
        overlap, coverage = len(set(tr) & set(te)), len(set(tr) | set(te))
        c.evidence["split_details"][sid] = dict(train=len(tr), test=len(te), overlap=overlap, union=coverage)
        c.need(sid == f"r{s['repeat']}_f{s['fold']}" and len(tr) == 200 and len(te) == 50
               and not overlap and set(tr+te) == set(range(250)) and all(type(i) is int for i in tr+te),
               f"{sid} 划分非法")
        tests[s["repeat"]].extend(te)
        if "test_beers" in s:
            c.need(s["test_beers"] == ds.beer_ids[te].tolist(), f"{sid} test_beers 对齐错误")
    for r, indices in tests.items():
        c.need(sorted(indices) == list(range(250)), f"第 {r} 个重复的测试集未恰好覆盖所有行一次")


def fold_isolation_canary(c, ds, splits):
    from dataclasses import replace
    from types import SimpleNamespace
    from unittest.mock import patch
    from contextlib import ExitStack
    from q2 import run_q2 as runner
    from q2 import multitask_models as models

    sp = next(s for s in splits if s["split_id"] == "r0_f0")
    tr, te = sp["train_idx"], sp["test_idx"]
    x, y = ds.X_raw.copy(), ds.Y_sens.copy()
    x[te] *= 100
    y.iloc[te] = y.iloc[np.random.default_rng(cfg.GLOBAL_SEED).permutation(te)].to_numpy()
    flags, union = dl.get_defect_labels(y)
    alt = replace(ds, X_raw=x, Y_sens=y, Y_defect_5=flags, y_defect_union=union)
    train_same = np.array_equal(ds.X_raw[tr], x[tr], equal_nan=True) and ds.Y_sens.iloc[tr].equals(y.iloc[tr])
    changed_x = int(np.sum(np.isfinite(x[te]) & (x[te] != ds.X_raw[te])))
    changed_y = int((y.iloc[te] != ds.Y_sens.iloc[te]).sum().sum())
    c.need(train_same and changed_x > 0 and changed_y > 0, "金丝雀扰动无效")
    c.evidence.update(split=sp["split_id"], train=len(tr), test=len(te), train_unchanged=train_same,
                      test_X_changed_cells=changed_x, test_Y_changed_cells=changed_y, prior_note=PRIOR,
                      scope="执行真实 A3 外折取数与建图路径，仅拟合指定三组件，不训练多任务预测头或审计内折 OOF 独立性。")
    expected_r = dl.compute_fold_spearman_matrix(ds.X_raw[tr])
    expected_graph = dl.compute_louvain_from_matrix(expected_r, ds.chem_cols, seed=cfg.GLOBAL_SEED)
    global_graph = json.loads((ROOT / "shared/louvain_communities_231.json").read_bytes())
    c.evidence.update(train_graph_edges=expected_graph["n_edges"],
                      train_graph_communities=expected_graph["n_communities"],
                      train_vs_attachment_max_abs=float(np.abs(expected_r-ds.R2_spearman).max()))
    local_lod = dl._detect_lod_mask(ds.X_raw[tr])
    lod_delta = int(np.count_nonzero(local_lod != ds.C_lod[tr]))
    c.evidence["fold0_training_lod_cells_different_if_refit"] = lod_delta

    class Captured(Exception):
        pass

    class NoOutput:
        def mkdir(self, **kwargs):
            pass

    def fit(d):
        state = {}
        production_pipeline = runner.fit_fold_pipeline

        class EndCopulaFit(Exception):
            pass

        class CapturePre(dl.FoldPreprocessor):
            def fit(self, *args, **kwargs):
                super().fit(*args, **kwargs)
                c.need(np.array_equal(self.detect_lod_mask(args[0]), local_lod), "训练折 LOD 标记无法独立复算")
                state["lod_floor_"] = self.lod_floor_.copy()
                state.update(eps_map_=dict(self.eps_map_), mean_=self.mean_.copy(), std_=self.std_.copy())
                return self

        class CaptureCopula(NonparanormalCopulaImputer):
            def fit(self, *args, **kwargs):
                c.need(self.recompute_r_in_tune and np.array_equal(self.R_spearman, expected_r)
                       and self.louvain_info == expected_graph, "Copula 实例未收到 A3 训练图或调参模式")
                super().fit(*args, **kwargs)
                state["Sigma_"] = self.Sigma_.copy()
                raise EndCopulaFit

        def components(X, M, Y, style, defects, cols, fine, coarse, R, graph, **kw):
            c.need(np.array_equal(X, ds.X_raw[tr], equal_nan=True) and np.array_equal(Y, ds.Y_sens.iloc[tr])
                   and np.array_equal(style, ds.y_fine[tr]) and np.array_equal(defects, ds.Y_defect_5[tr]),
                   "生产路径传入的训练行有误")
            c.need(np.array_equal(R, expected_r) and graph == expected_graph and kw["mode"] == "A3",
                   "生产路径未使用 A3 外折训练图")
            with patch.object(models, "FoldPreprocessor", CapturePre), patch.object(
                    models, "NonparanormalCopulaImputer", CaptureCopula):
                try:
                    production_pipeline(X, M, Y, style, defects, cols, fine, coarse, R, graph, **kw)
                except EndCopulaFit:
                    pass
                else:
                    raise RuntimeError("未到达生产 Copula 拟合截断点")
            # Only placeholders for an unrelated branch before the EB fit. Never scored.
            return SimpleNamespace(inner_oof_by_rate={r: {"p_def5": np.full((len(tr),5), .5)}
                                                      for r in (0., .5)})

        class CaptureEB(HierarchicalEBStyleThreshold):
            def fit(self, *args, **kwargs):
                super().fit(*args, **kwargs)
                state["tau_matrix_"] = self.tau_matrix_
                raise Captured

        with ExitStack() as stack:
            for name, substitute in {
                "load_raw_dataset": lambda: d, "get_or_create_splits": lambda *_: [sp],
                "get_or_create_louvain_communities": lambda *_: global_graph,
                "fit_fold_pipeline": components, "HierarchicalEBStyleThreshold": CaptureEB,
            }.items():
                stack.enter_context(patch.object(runner, name, substitute))
            try:
                runner.run_experiments(modes=("A3",), out_dir=NoOutput())
            except Captured:
                return state
            raise RuntimeError("未到达 EB 截断点")

    with threadpool_limits(limits=1):
        a, b = fit(ds), fit(alt)
    c.evidence["parameters"] = {}
    for k in ("lod_floor_", "eps_map_", "mean_", "std_", "Sigma_", "tau_matrix_"):
        v, w = a[k], b[k]
        if k == "eps_map_":
            c.need(set(v) == set(w) and len(v) == 33, "eps_map_ 键集合错误")
            v, w = [v[j] for j in sorted(v)], [w[j] for j in sorted(w)]
        v, w = np.asarray(v), np.asarray(w)
        diff = float(np.abs(v-w).max())
        c.evidence["parameters"][k] = dict(shape=list(v.shape), elements=int(v.size), max_abs_error=diff)
        c.need(np.isfinite(v).all() and np.array_equal(v,w) and diff == 0, f"{k} 不完全一致")

def metrics_recomputation_check(c, raw, summary, strict):
    metrics = ["style_top1", "core40_mae", "core40_r2", "defect_roc_auc",
               "style_macro_f1", "full50_mae"]
    short = lambda m: "defect_auc" if m == "defect_roc_auc" else m
    paircols = ["core40_mae", "style_top1", "defect_roc_auc"]
    keys = ["model", "missing_rate", "split_id", "mcar_rep"]
    ids = set(raw.split_id)
    n = len(ids)
    models = sorted(set(raw.model))
    c.evidence.update(n_folds_detected=n, folds=sorted(ids), models=models, fold_rows=len(raw),
                      summary_rows=len(summary), contract_mcar_repeats=cfg.MCAR_REPEATS)
    c.need(bool(ids) and ids <= FOLD_IDS, "空折集或未知折号")
    if n != 15:
        msg = f"当前只有 {n}/15 个外折，请在全量结果落盘后复审"
        (c.errors if strict or n != 1 else c.warnings).append(msg)
    c.need({"B0", "Full", "A1", "A3"} <= set(models), "缺少必需消融模型")
    c.need(all(sid == f"r{r}_f{f}" for sid, r, f in
               raw[["split_id","repeat","fold"]].itertuples(index=False, name=None)), "折号与 repeat/fold 不符")
    want_groups = set(product(models, RATES))
    for name, df in [("明细", raw), ("汇总", summary)]:
        c.need(set(zip(df.model, df.missing_rate)) == want_groups, name + "模型×档位不完整或多余")
    c.need(not raw[keys].isna().any().any() and not raw.duplicated(keys).any(), "折级主键缺失或重复")
    c.need(not summary.duplicated(keys[:2]).any(), "汇总主键重复")
    for prefix, expected in [("pdr_", {f"pdr_{short(m)}_pct" for m in metrics}),
                             ("wilcoxon_", {f"wilcoxon_p_vs_b0_{short(m)}" for m in paircols})]:
        c.need({x for x in summary if x.startswith(prefix)} == expected, prefix+"字段缺失或存在未审计字段")
    c.need(np.isfinite(raw[metrics]).all().all(), "折级输入含非有限指标")
    if raw.duplicated(keys).any() or summary.duplicated(keys[:2]).any():
        return
    # A reduced preview may choose fewer repeats, but every group must have exactly the same IDs.
    reps = set(raw.loc[raw.missing_rate > 0, "mcar_rep"])
    k = len(reps) if n == 1 and not strict else cfg.MCAR_REPEATS
    c.evidence.update(mcar_repeat_ids=sorted(reps), mcar_repeats_detected=len(reps))
    c.need(0 < k <= cfg.MCAR_REPEATS and reps == set(range(k)), "正缺失档 MCAR 次数或编号不符")
    by = summary.set_index(keys[:2])
    groups = {key: g.set_index(keys[2:]).sort_index() for key,g in raw.groupby(keys[:2])}
    maxima = dict(mean=0., pdr=0., wilcoxon=0.)
    counts = Counter()
    fallback = Counter()
    rows = []
    c.evidence.update(max_abs_errors=maxima, comparisons=counts, wilcoxon_conventions=fallback, groups=rows,
                      wilcoxon_note="同一缺失档按 split_id 与 mcar_rep 一一配对。少于 5 对或全近零差按导出约定记 1。同折掩码重复不独立。")
    for (model,r), g in groups.items():
        desired = set(product(ids, range(k if r else 1)))
        c.need(set(g.index) == desired, f"{model}/{r} 缺失或多余的折×掩码组合")
        if (model,r) not in by.index or (model,0.) not in groups:
            continue
        row = by.loc[(model,r)]
        c.need(row.n_evals == len(g) == len(desired), f"{model}/{r} n_evals 与折×掩码数不符")
        rows.append(dict(model=model, missing_rate=r, actual=len(g), expected=len(desired),
                         reported=float(row.n_evals)))
        def compare(col, val, which):
            diff = abs(val - row[col])
            counts[which] += 1
            if np.isfinite(diff):
                maxima[which] = max(maxima[which], float(diff))
            c.need(np.isfinite(diff) and diff < 1e-9, f"{model}/{r} {col} 重算={val} 汇总={row[col]}")
        for m in metrics:
            base, value = groups[model,0.][m].mean(), g[m].mean()
            compare(m+"_mean", value, "mean")
            direction = 1 if m.endswith("_mae") else -1
            compare(f"pdr_{short(m)}_pct", direction*(value-base)/max(abs(base), 1e-8)*100, "pdr")
        ref = groups.get(("B0",r))
        if ref is None or not g.index.equals(ref.index):
            c.errors.append(f"{model}/{r} B0 配对键不完整")
            continue
        for m in paircols:
            delta = (g[m]-ref[m]).to_numpy()
            if model == "B0" or len(delta) < 5 or np.all(abs(delta) < 1e-12):
                why = "self" if model == "B0" else "less_than_5" if len(delta) < 5 else "all_near_zero"
                fallback[why] += 1
                p = 1.
            else:
                p = wilcoxon(delta, alternative="two-sided").pvalue
                fallback["tested"] += 1
            compare("wilcoxon_p_vs_b0_"+short(m), p, "wilcoxon")
    if all((model,r) in groups for model,r in product(("A3","Full"),RATES)):
        c.evidence["Full_minus_A3_means"] = {str(r): (groups["Full",r][metrics] -
                                                    groups["A3",r][metrics]).mean().to_dict() for r in RATES}


def conformal_and_eb_check(c, cp, eb):
    probs = ("marginal_coverage_core40 marginal_coverage_full50 joint_coverage_core40 plain_cp_coverage_core40 "
             "aps_coverage aps_singleton_rate triage_green_rate triage_yellow_rate triage_red_rate "
             "triage_green_fnr triage_red_precision triage_overall_coverage").split()
    widths = "mean_piw_core40 mean_piw_full50 mean_joint_piw_core40 plain_cp_piw_core40".split()
    ep = "focus_x4vg_fpr union_roc_auc union_pr_auc union_brier".split()
    ekeys = ["missing_rate", "reference_truth", "method"]
    grid = set(product(RATES, ("uniform_tau_1.0","style_eb_tau"), ("uniform_noisy_or","eb_full_prob")))
    c.need(len(cp) == 4 and set(cp.missing_rate) == set(RATES), "校准缺失档位错误")
    c.need(len(eb) == len(grid) and set(eb[ekeys].itertuples(index=False,name=None)) == grid, "EB 组合不完整")
    c.evidence.update(calibration_rows=len(cp), eb_rows=len(eb), oof_note=OOF)
    for name, df, categories, req, nullable in [
        ("校准", cp, [], probs+widths+["width_error_spearman_core40","aps_mean_set_size"],
         {"triage_red_precision","triage_green_fnr"}),
        ("EB", eb, ekeys[1:], ep+["focus_n_neg","x4vg_fpr_reduction","eb_z0_mean"],
         {"focus_x4vg_fpr","x4vg_fpr_reduction","union_roc_auc","union_pr_auc"})]:
        c.need(set(req) <= set(df.columns), f"{name} 缺少度量列")
        for col in df.columns.difference(categories):
            a = pd.to_numeric(df[col], errors="raise").to_numpy(float)
            c.need(not np.isinf(a).any(), f"{name}/{col} 有无穷值")
            if np.isnan(a).any():
                msg = f"{name}/{col} 有 {np.isnan(a).sum()} 项未定义"
                (c.warnings if col in nullable else c.errors).append(msg)
            finite = a[np.isfinite(a)]
            if col in probs+ep or "prob" in col.lower() or col == "missing_rate":
                c.need(np.all((finite >= 0) & (finite <= 1)), f"{name}/{col} 越出 [0,1]")
            if col in widths+["focus_n_neg"] or re.search(r"std|sigma|stdev", col,re.I):
                c.need(np.all(finite >= 0), f"{name}/{col} 存在负值")
            if col in ("width_error_spearman_core40","x4vg_fpr_reduction"):
                c.need(np.all(abs(finite) <= 1), f"{name}/{col} 越出 [-1,1]")
    c.need(cp.aps_mean_set_size.between(1,22).all(), "APS 集大小不合法")
    green, yellow, red = (cp["triage_"+color+"_rate"] for color in ("green","yellow","red"))
    dev = float(abs(green+yellow+red-1).max())
    c.need(dev <= 1e-3, "三色占比之和超差")
    c.evidence.update(triage_sum_max_abs_error=dev,
                      by_rate=cp[["missing_rate","marginal_coverage_core40","joint_coverage_core40",
                                  "mean_piw_core40","mean_joint_piw_core40"]].to_dict("records"))
    if (cp[widths] == 0).any().any():
        c.warnings.append("存在零平均区间宽度，请核查区间是否退化")
    below = cp.loc[cp.marginal_coverage_core40 < 1-cfg.CONFORMAL_ALPHA, "missing_rate"].tolist()
    if below:
        c.warnings.append(f"缺失档 {below} 的 Core-40 经验边际覆盖率低于名义 90%，需结合外折数解读")


def demo_cases_check(c, obj, ds, splits, fold_ids):
    cases, rate = obj["cases"], obj["missing_rate_demo"]
    ids = [case["beer_id"] for case in cases]
    c.need(len(cases) > 0 and len(set(ids)) == len(ids), "案例为空或 beer 编号重复")
    c.need(rate == .5, "案例缺失档与 50% 捕获协议不符")
    details = []
    c.evidence.update(cases=len(cases), beer_223_present=223 in ids, by_case=details,
                      mask_scope="复现 repeat=0、mcar_rep=0 的整批测试掩码，包含原始 NA 和模拟缺测。")
    for case in cases:
        bid = case["beer_id"]
        rows = np.flatnonzero(ds.beer_ids == bid)
        if len(rows) != 1:
            c.errors.append(f"未知 beer {bid}")
            continue
        i = rows[0]
        if bid == 223:
            d = case["chemical_oav"]["Diacetyl"]
            c.evidence["beer_223_diacetyl"] = {k:d[k] for k in ("observed","is_missing_diacetyl_list","oav_mean")}
            c.need(d["observed"] is False and d["is_missing_diacetyl_list"] is True
                   and d["oav_mean"] is None and ds.M_orig[i, ds.chem_cols.index("X2.3.butanedione")],
                   "Beer #223 的双乙酰实测红线被违反")
        hi = case["sensory_highlights"]
        c.need(bool(hi) and all(np.isfinite([t["lower"],t["pred"],t["upper"]]).all()
                               and t["lower"] <= t["pred"] <= t["upper"] for t in hi), f"Beer #{bid} 区间非法")
        candidates = [(j,s) for j,s in enumerate(splits) if s["repeat"] == 0 and i in s["test_idx"]]
        if len(candidates) != 1:
            c.errors.append(f"Beer #{bid} 无法定位唯一测试行")
            continue
        j, s = candidates[0]
        te = s["test_idx"]
        c.need(s["split_id"] in fold_ids, f"Beer #{bid} 未在当前明细中找到对应外折")
        mask = dl.generate_mcar_mask(ds.M_orig, rate, 0)[i]
        retest = case["top3_retest_compounds"]
        c.need(round(float(mask.mean()),4) == case["miss_rate_actual"], f"Beer #{bid} 案例掩码率未能复现")
        c.need(0 < len(retest) <= 3 and len({t["compound"] for t in retest}) == len(retest),
               f"Beer #{bid} 补测数量或唯一性错误")
        last = np.inf
        verified = 0
        for rank,t in enumerate(retest, 1):
            col, score = t["col_idx"], t["uncertainty_reduction_score"]
            missing = (type(col) is int and 0 <= col < len(mask) and ds.chem_cols[col] == t["compound"]
                       and bool(mask[col]))
            verified += int(missing)
            c.need(missing and rank == t["rank"] and np.isfinite(score) and 0 <= score <= last,
                   f"Beer #{bid} 第 {rank} 项补测名称、掩码或排序错误")
            last = score
        details.append(dict(beer=bid, split=s["split_id"], intervals=len(hi), missing=int(mask.sum()),
                            retests=len(retest), verified_missing=verified))

def digest(data):
    return sha256(data).hexdigest()


def safe_json(obj):
    if isinstance(obj, dict):
        return {str(k): safe_json(v) for k,v in obj.items()}
    if isinstance(obj, (list,tuple)):
        return [safe_json(x) for x in obj]
    if isinstance(obj, np.generic):
        obj = obj.item()
    return None if isinstance(obj,float) and not np.isfinite(obj) else obj


def markdown(report):
    checks = report["checks"]
    lines = ["# 问题二独立完整性审计", "",
             f"**{report['status']}** · 检出外折 **{report['n_folds_detected']} / 15** · UTC {report['utc']}",
             "", "| 机审项目 | 状态 | 错误数 | 提醒数 |", "|---|---|---:|---:|"]
    for name, chk in checks.items():
        lines.append(f"| {name} | {chk['status']} | {len(chk['errors'])} | {len(chk['warnings'])} |")
    for name, chk in checks.items():
        lines.extend(["", f"## {name}", ""])
        e = chk["evidence"]
        if "files" in e:
            lines.append(f"扫描 {len(e['files'])} 个文件，核对 {len(e['contract_keys'])} 个协议常量，记录 {len(e['seed_sites'])} 个种子使用位置。")
        if "spearman_max_abs_error" in e:
            lines.append(f"原始位置 Spearman 最大误差 {e['spearman_max_abs_error']:.3g}。原始缺失 {e['M_orig_sum']} 格，缺陷并集 {e['defect_union']}/250，各项 {e['defect_counts']}。")
        if "parameters" in e:
            lines.append("训练态最大绝对差为 " + "，".join(f"{k} {v['max_abs_error']}" for k,v in e["parameters"].items()) + "。")
        if name == "fold_isolation_canary":
            lines.extend(["", PRIOR, "", "金丝雀只覆盖指定组件和外折边界。A3 内层 OOF 的隔离性需要单独验证。"])
        if "max_abs_errors" in e:
            lines.append(f"{e['fold_rows']} 条评估记录，{e['summary_rows']} 个汇总组。检出 {e['mcar_repeats_detected']} 次正缺失档重复。")
            lines.append("复算最大绝对差为 " + "，".join(f"{k} {v:.3g}" for k,v in e["max_abs_errors"].items())+"。")
            lines.append(e["wilcoxon_note"])
            contrasts = e.get("Full_minus_A3_means", {})
            if contrasts:
                lines += ["", "同折同掩码 Full 减 A3 的均值差，保留指标原单位。", "",
                          "| 缺失率 | Top-1 | Core-40 MAE | Core-40 R² | 缺陷 AUC |","|---:|---:|---:|---:|---:|"]
                for rate,v in contrasts.items():
                    lines.append(f"| {float(rate):.0%} | {v['style_top1']:+.4f} | {v['core40_mae']:+.4f} | {v['core40_r2']:+.4f} | {v['defect_roc_auc']:+.4f} |")
        if "by_rate" in e:
            lines += [OOF, "", "| 缺失率 | Core-40 边际覆盖 | 联合覆盖 | 平均边际宽度 | 平均联合宽度 |",
                      "|---:|---:|---:|---:|---:|"]
            for v in e["by_rate"]:
                lines.append("| {:.0%} | {:.2%} | {:.2%} | {:.4f} | {:.4f} |".format(
                    *(v[k] for k in ["missing_rate","marginal_coverage_core40","joint_coverage_core40","mean_piw_core40","mean_joint_piw_core40"])))
        if "by_case" in e:
            for v in e["by_case"]:
                lines.append(f"- Beer #{v['beer']}，核对 {v['intervals']} 个区间，补测项命中缺失掩码 {v['verified_missing']}/{v['retests']}。")
            lines.append("Beer #223 双乙酰字段 " + json.dumps(e.get("beer_223_diacetyl","当前案例未提供"), ensure_ascii=False))
        for msg in (chk["errors"] + chk["warnings"])[:20]:
            lines.append("- " + msg)
    lines.extend(["", "输入文件的 SHA-256 见 JSON。同一轮实验缺少跨文件运行标识，稳定快照不能单独证明所有文件来自同一运行。"])
    return "\n".join(lines)+"\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-full-15-folds", action="store_true",
                        help="缺少任一外折或正式 MCAR 重复时退出码为 1")
    strict = parser.parse_args(argv).require_full_15_folds
    inputs = [OUT / f for f in FILES] + sources() + [PROTOCOL, SPLITS,
             ROOT / "shared/louvain_communities_231.json"] + [cfg.DATA_DIR / f for f in ("1.csv","2.csv","4.csv")]
    buf, hashes, checks = {}, {}, {}
    for path in inputs:
        try:
            data = path.read_bytes()
            hashes[path] = digest(data)
            if path.parent == OUT or path == SPLITS:
                buf[path.name] = data
        except OSError:
            hashes[path] = None

    def run(fn, job):
        c = Check()
        try:
            job(c)
        except Exception as exc:
            c.errors.append(f"{type(exc).__name__}: {exc}")
        checks[fn.__name__] = c.result()

    def frame(i):
        # Python float conversion preserves the serialized binary values and Wilcoxon ties.
        text_cols = {"model","split_id","reference_truth","method"}
        df = pd.read_csv(BytesIO(buf[FILES[i]]), dtype=str)
        for col in df.columns.difference(text_cols):
            df[col] = df[col].astype(float)
        for col in ("repeat","fold","mcar_rep"):
            if col in df and df[col].notna().all() and (df[col] % 1 == 0).all():
                df[col] = df[col].astype(int)
        return df

    cache = {}
    def dataset():
        if "ds" not in cache:
            cache["ds"] = dl.load_raw_dataset()
        return cache["ds"]
    def splits():
        return json.loads(buf[SPLITS.name])

    run(static_leakage_scan, static_leakage_scan)
    run(data_contract_check, lambda c: data_contract_check(c, dataset(), splits()))
    run(fold_isolation_canary, lambda c: fold_isolation_canary(c, dataset(), splits()["splits"]))
    run(metrics_recomputation_check, lambda c: metrics_recomputation_check(c, frame(0),frame(1),strict))
    run(conformal_and_eb_check, lambda c: conformal_and_eb_check(c, frame(2),frame(3)))
    run(demo_cases_check, lambda c: demo_cases_check(c,json.loads(buf[FILES[4]]),dataset(),
                                                     splits()["splits"], set(frame(0).split_id)))
    changed = []
    for path, old in hashes.items():
        try:
            now = digest(path.read_bytes())
        except OSError:
            now = None
        if old != now:
            changed.append(path.relative_to(ROOT).as_posix())
    if changed:
        for chk in checks.values():
            chk["status"] = "FAIL"
            chk["errors"].append("审计期间输入发生变化，应在写入结束后重跑")
    status = max((v["status"] for v in checks.values()), key=("PASS","WARN","FAIL").index)
    report = dict(status=status, utc=datetime.now(timezone.utc).isoformat(), require_full_15_folds=strict,
                            n_folds_detected=checks["metrics_recomputation_check"]["evidence"].get("n_folds_detected"),
                            checks=checks, changed_inputs=changed,
                            input_sha256={p.relative_to(ROOT).as_posix(): h for p,h in hashes.items()})
    js = json.dumps(safe_json(report), ensure_ascii=False, indent=2, allow_nan=False)+"\n"
    md = markdown(report)
    (OUT / "q2_audit_report.json").write_text(js, encoding="utf-8")
    (OUT / "q2_audit_summary.md").write_text(md, encoding="utf-8")
    print(f"{status}  n_folds_detected={report['n_folds_detected']}")
    for name, chk in checks.items():
        print(f"  {name}  {chk['status']}  errors={len(chk['errors'])} warnings={len(chk['warnings'])}")
    return int(status == "FAIL")


if __name__ == "__main__":
    raise SystemExit(main())
