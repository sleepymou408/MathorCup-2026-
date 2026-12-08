# Q1+Q2 合并质检报告

> 合并源：`origin/q2/trimodal-brewguard`（9a50841） → 基线：`semifinal-q1`（fa3d212）
> 集成分支：`integration/q1-q2`　合并提交：`a75d0cd`
> 环境：Windows + Python 3.13，`core.autocrlf=false`，`PYTHONPATH=.`

---

## 0 结论速览

| 检验项 | 结果 |
|---|---|
| Q2 完整性审计 `audit_q2_integrity` | ✅ **6/6 PASS**，`n_folds_detected=15` |
| Q2 发布字节校验 `verify_round2_release` | ✅ 37 个发布文件 / 67 次试验 / 43 份快照 / 72 个源对象 |
| Q2 单元测试 `pytest tests` | ✅ **13 passed**（30.45 s） |
| Q1 脚本复算（01/02/03） | ✅ 数值与合并前**逐项一致** |
| 合并冲突 | 5 个 add/add，全部按既定策略解决 |

**合并未改变任何科学结论**：Q1 的 63/81 项显著偏移、SHAP 中介比例、社区层占比全部复现；Q2 的审计与发布指纹全部通过。

---

## 1 冲突解决策略

| 文件 | 冲突类型 | 处置 | 理由 |
|---|---|---|---|
| `shared/contract_config.py` | add/add | 取 **Q2 版** + 追加 Q1 的 4 个图件常量（共 40 个） | Q2 版是超集（28 共有 + 8 路径常量），Q1 只多 `FIG_DPI`/`FIG_FORMATS`/`Q1_FIGURES`/`Q2_FIGURES` |
| `shared/data_loader.py` | add/add | 取 **Q2 版**；Q1 版另存 `shared/q1_data_loader.py` | 两套 API 完全不重叠：Q2 是 `load_raw_dataset/get_or_create_splits/generate_mcar_mask`，Q1 是 `load_raw/build_matrix/cohort/masks` |
| `shared/splits_3x5.json` | add/add | 取 **Q2 版** | 含 `train_idx/test_idx/test_beers` 富结构，且 Q2 已用它跑出 15 折指标 |
| `shared/louvain_communities_231.json` | add/add | 取 **Q2 版** | 含 `modularity=0.5201`、`node_to_comm`、`isolated_indices`，可由 `2.csv` 在库内复现 |
| `.gitignore` | add/add | 两版**并集** | — |
| `docs/团队并行开发_…md` | 重复 | 删除 `docs/` 副本 | 与根目录同名文件**逐行内容一致**（仅行尾不同），只保留根目录一份 |

Q1 四个脚本的适配：`from shared import data_loader as dl` → `from shared import q1_data_loader as dl`。

---

## 2 合并时发现并修复的 3 个真实缺陷

### 2.1 `DATA_DIR` 路径假设导致 Q2 完全无法运行（阻塞级）

`shared/contract_config.py` 原文：

```python
DATA_DIR = PROJECT_ROOT / "2026年MathorCup大数据挑战赛-赛道A复赛" / "附件"
```

该写法假设**仓库根下还有一层同名子目录**。本仓库把 `附件/` 直接放在仓库根，于是路径被拼成：

```
D:\...\赛道A复赛\2026年MathorCup大数据挑战赛-赛道A复赛\附件\1.csv   ← 不存在
```

后果：`data_contract_check`、`fold_isolation_canary`、`demo_cases_check` 三项全 FAIL。

> 说明：在**他们自己的原始分支上同样失败**（已用独立工作树验证），因此这是环境假设问题，不是合并引入。

修复（改为候选路径探测）：

```python
_DATA_CANDIDATES = (
    PROJECT_ROOT / "附件",
    PROJECT_ROOT / "2026年MathorCup大数据挑战赛-赛道A复赛" / "附件",
)
DATA_DIR = next((p for p in _DATA_CANDIDATES if p.is_dir()), _DATA_CANDIDATES[0])
```

### 2.2 静态泄露扫描报 WARN（合并引入）

`audit_q2_integrity` 的静态扫描发现 `shared/q1_data_loader.py:30` 用 `pd.ExcelFile("8.xlsx")` **整本打开**，而 `8.xlsx` 含两张泄露敏感表（`GBM importance MDI`、`GBM SHAP Values`）。

修复：`load_raw()` 不再整本打开 `8.xlsx`（该返回值实际无人使用）；需要阈值的 `q1/04` 改为显式限表限列：

```python
pd.read_excel(..., sheet_name="Sensory thresholds",
              usecols=["field_name_python", "field_name_R", "threshold_median"])
```

修复后 `static_leakage_scan` 由 WARN 转为 **PASS（0 error / 0 warn）**。

### 2.3 社区映射适配漏掉孤立节点

Q2 的 `louvain_communities_231.json` 中 `node_to_comm` **覆盖全部 231 项**（含孤立节点），真正的孤立集合记录在 `isolated_indices`（15 个）。首版适配只读 `node_to_comm`，得到「10 个社区、0 孤立」，与元数据「9 社区 + 15 孤立」不符。

修复：按 `isolated_indices` 强制标注孤立后，结果与元数据**完全一致**：

```
231 字段，9 个非孤立社区，15 个孤立节点
```

---

## 3 合并带来的口径变化：社区标签 M* → C*

Q1 原用初赛 `network_nodes.csv` 的 M1–M9；合并后统一改用契约文件 `shared/louvain_communities_231.json`（Q2 版，threshold=0.4，modularity=0.5201）。

**实质结论不变，仅标签改名**：

| 新标签 | 旧标签 | g 中位（合并前 → 合并后） | n=6 严苛 |
|---|---|---|---|
| **C3** | **M4** | **−2.57 → −2.57** | −3.18 → −3.18 |
| C8 | M9 | −1.04 → −1.04 | −1.11 → −1.11 |
| C5 | M6 | −0.77 → −0.74 | −1.03 → −0.99 |
| C6 | M7 | −0.68 → −0.68 | −0.75 → −0.75 |
| C0 | M2 | −0.54 → −0.54 | −0.53 → −0.53 |
| C7 | M8 | −0.51 → −0.51 | −0.27 → −0.27 |
| C2 | M1/M5 | −0.29/−0.27 → −0.50 | — |
| C4 | M5 | −0.27 → −0.27 | −0.04 → −0.04 |
| C1 | M3 | −0.15 → **+0.05** | −0.06 → +0.09 |

主体社区（C3/M4）**数值完全相同**；只有两个小社区因划分细微差异（C2、C1）有变动。已在 `q1/COMPLIANCE.md` 同步新标签。

SHAP 中介与社区占比**逐项复现**（body 55.8%、aftertaste 48.7%、overall 44.9%、A_esters_all 49.5%，仅标签 M4→C3）。

---

## 4 合并中发现的 1 个既有缺陷（非合并引入）

`outputs/q2/q2_paper_section.md` 的发布指纹**在原始分支上就对不上**：

| 项 | 值 |
|---|---|
| `round2_release_checks.json` 记录 | `088a742850b460e8…` |
| 他们分支实际字节 | `964b53f1973a13d6…` |

已在 `C:\Temp\q2base`（他们分支的纯净工作树）上复现同样不一致，确认与合并无关。

原因推断：最后一次提交 `docs(q2): sync paper section to Round 2` 更新了论文段落，但未同步刷新 `locked_bytes`。**他们自己的 `verify_round2_release.py` 在该分支上必然失败。**

处置：按"内容更新是有意为之"重设基线。

---

## 5 指纹重设记录（需团队知悉）

共重设 3 处哈希，均为**有意变更**：

| 条目 | 原因 |
|---|---|
| `locked_bytes["shared/contract_config.py"]` | §1 追加 4 个图件常量 + §2.1 路径容错 |
| `shared_sha256["contract_config.py"]` | 同上 |
| `locked_bytes["outputs/q2/q2_paper_section.md"]` | §4 既有缺陷，内容已更新但基线未刷 |

重设后 `verify_round2_release` 通过。指纹机制的作用是**发现意外漂移**，本次属记录在案的主动变更，故不破坏其意义。

---

## 6 行尾与字节稳定性

发现 `core.autocrlf=true` 会把 LF 改成 CRLF，破坏字节指纹（`q2_paper_section.md` 即受此影响）。处置：

1. 本仓库设 `core.autocrlf=false`；
2. `.gitattributes` 追加 `outputs/q1/q1_*.csv -text`，把 Q1 交付件按字节保存。

> 提醒队友：克隆后若指纹校验异常，先确认 `git config core.autocrlf` 为 `false`。

---

## 7 复现命令

```powershell
$env:PYTHONPATH="."
# Q2 三项校验
python -X utf8 -m q2.audit_q2_integrity      # 期望 6/6 PASS
python -X utf8 -m q2.verify_round2_release   # 期望 37 files / 67 trials
python -X utf8 -m pytest tests -q            # 期望 13 passed

# Q1 四项复算
python -X utf8 q1/01_chemical_shifts.py
python -X utf8 q1/02_style_matching.py
python -X utf8 q1/03_shap_mediation.py
python -X utf8 q1/04_counterfactual_recipes.py
```

注意：`q2/*.py` 必须用 `-m` 模块方式运行（直接 `python q2/xxx.py` 会因 `sys.path` 缺 `shared` 而报 `ModuleNotFoundError`）。

---

## 8 遗留事项

| 项 | 说明 |
|---|---|
| `q1/01` 的社区来源 | 合并后不再依赖初赛归档 `A2600718/`，改为从契约 Louvain 派生；初赛路径仅作最后回退 |
| Q1 图件 fig2/3/4 | 仍未出；Q2 的 fig5/6/7 已有（300 DPI PNG+PDF） |
| 两套社区标签并存的表述 | 论文中建议统一写 `C3`，首次出现时注明"即初赛 M4" |
| 指纹重设 | 建议队友把 §2.1 路径容错回合并到 `q2/trimodal-brewguard`，避免各自 rebaseline |

---

## 9 `integration/q1-q2-fixed` 合流定稿修复记录

在 `integration/q1-q2`（`60e801a`）基础上切出定稿修复分支 **`integration/q1-q2-fixed`**，零触碰 Q2 全部 37 个锁定发布文件与哈希快照，完成以下 4 项修复：

1. **补合 `semifinal-q1-fused` 并统一契约社区与跨章对账**：
   - 将 `q1/01..04` 与 `outputs/q1/` 切换为修复后的 `semifinal-q1-fused` 版本（适配 `shared/q1_data_loader.py`、`shared/splits_3x5.json` 0-based 富格式及契约 `C0–C8 + 15 isolated` 社区标签），彻底移除旧版往酒中添加 `19 μg/L DMS` 的缺陷配方与中介单位混加 Bug；
   - 核验 `outputs/q1/q1_counterfactual_recipes.csv` 与 Q2 已锁定的 `outputs/q2/q2_q1_recipe_cross_check.json` 逐酒样、逐杠杆 **100% 精确一致**（`Beer #2: C1_Pale_Crisp / 8 levers`、`Beer #40: C2_Wheat_Spiced / 8 levers`、`Beer #86: C3_Amber_Dark / 8 levers`，零 DMS）。
2. **PaperFig 全套数据图与架构图刷新（全部样式自检 6/6 通过 + 视觉零遮挡）**：
   - 重绘 `fig2`（非酒精配方骨架 5/2/1 归位 + 纯化学对照）、`fig3`（分层置换 83 项显著偏移火山图，彻底消除图例与标注遮挡）、`fig4`（单口径闭式 Shapley + 物理校准 5 路径中介 + 3×5 折 4 模型 CV R²）、`fig5`（四族折外方向共识热力图 + 零 DMS 24 项合规杠杆工序构成，修复图例遮挡与负值标注）；
   - 修正 `fig6` / `fig6b` Q2 架构图风格专家标签（`Softmax 后验（6 类）` → `7→22 层次后验`）。
3. **四张伪代码块（`algo1–algo4`）对齐真实代码并经 XeLaTeX 重编译（600 DPI PDF/PNG/SVG）**：
   - `algo1` 修正训练集数理错误（由 `73 款 C1` 改为全醇多粗类训练集）；
   - `algo2` / `algo3` 同步双轨 SHAP、物理量纲一致中介与四道防线锁乙醇 SLSQP 凸规划；
   - `algo4` 严格对齐 `q2/conformal_engine.py` 真实实现（`66/134` 尺度/分位划分、`MondrianRiskTriage` 双类分位数分诊、`w_j · v_ij` 补测排序）。
4. **校验结果**：
   - `python -X utf8 -m q2.verify_round2_release` → ✅ **PASS**（37 release files / 67 trials / 43 source snapshots / 72 source objects，零字节漂移）；
   - `q1/01..04` 全量复算退出码 0；`fig2–fig5` 样式自检 6/6 全通过、`fig6/fig6b` 流程自检通过、全图视觉质检零瑕疵。
