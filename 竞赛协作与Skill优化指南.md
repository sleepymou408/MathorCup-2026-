# 数学建模竞赛：Skill 审查优化与 Antigravity 实战协作指南

## 核心结论与赛前 Checklist

现有的 `AGENTS.md` 与两个竞赛 Skill（建模求解 + 论文写作）在**证据追溯链、防幻觉引用、按需渐进读取（`references/` 分离）**上设计水平很高，且内置的 `mathmodel-modeling-skill/scripts/check_examples.py` 10 项数值核验已在本机实测全部通过，**无需推翻重写**。

开赛前建议优先处理以下 **5 项微调与环境准备**：

- [ ] **P0 挂载修复**：新建 `.agents/skills.json`，让 Antigravity 主会话与子 Agent 原生识别两个竞赛 Skill。
- [ ] **P0 环境补齐**：安装 `openpyxl`（否则无法读取 `.xlsx` 附件）及常用建模库。
- [ ] **P0 排版修正**：将论文 Skill 默认的“公式定稿转图片”改为“原生 LaTeX + `xelatex` 直出矢量 PDF 优先”。
- [ ] **P0 节奏提速**：将建模 Skill 的“M0–M5 每步停等（每问停 6 次）”改为支持“M0+M1 拍板 → M2–M5 连续跑通”的两段式快节奏。
- [ ] **P1 大数据补充**：在建模 Skill 中补充 GBDT 树模型、防泄漏切分（`TimeSeriesSplit` / `GroupKFold`）与特征可解释性规范。

---

## 一、现有 Skill 与本地环境审查清单

### 1. [P0·架构挂载] 两个 Skill 未被 Antigravity 原生识别

- **现状与依据**：
  Antigravity 默认自动扫描 `.agents/skills/*/SKILL.md` 或 `.agents/skills.json`。目前 [mathmodel-modeling-skill](mathmodel-modeling-skill/SKILL.md) 和 [math-modeling-paper-writing-skill](math-modeling-paper-writing-skill/SKILL.md) 直接放在项目根目录（且残留有 Codex 的 [openai.yaml](mathmodel-modeling-skill/agents/openai.yaml)），未进入系统的 `<skills>` 挂载列表。
- **实战影响**：
  主对话虽能依靠 [AGENTS.md](AGENTS.md) 里的文字链接手动读取，但**派出的子 Agent（Subagent）无法原生感知和自动激活这两个技能**。
- **零破坏改法**：
  无需移动文件夹（避免破坏 `AGENTS.md` 现有链接），只需新建 `.agents/skills.json` 写入：
  ```json
  {
    "entries": [
      {
        "path": ".",
        "include_only": [
          "mathmodel-modeling-skill",
          "math-modeling-paper-writing-skill"
        ]
      }
    ]
  }
  ```

### 2. [P0·本地环境] Python 缺少 `.xlsx` 读取与核心竞赛库

- **现状与依据**：
  实测本机环境为 **Python 3.14.5**（`D:\Python`），目前已安装：`numpy, scipy, pandas, scikit-learn, matplotlib, pypdf`。
  排版工具方面：**已安装 `xelatex`、`pdflatex`**；未安装 `pandoc`、`typst`。
- **实战影响**：
  缺少 `openpyxl` 会导致 `pandas.read_excel()` 读取 `.xlsx` 附件（如目录中的 `3.xlsx`、`8.xlsx`）时**直接报错崩溃**；同时缺少梯度提升树、运筹规划与统计检验常用包。
- **赛前一键补齐命令**：
  ```powershell
  pip install openpyxl statsmodels seaborn lightgbm xgboost pulp networkx python-docx pymupdf
  ```
  *(注：若今晚比赛官方强制要求提交 Word `.docx`，建议额外安装 `pandoc` 用于将 Markdown/LaTeX 公式原生转换为 Word OMML 公式。)*

### 3. [P0·排版冲突] 论文 Skill 默认强制“公式转图片”

- **现状与依据**：
  [math-modeling-paper-writing-skill/SKILL.md](math-modeling-paper-writing-skill/SKILL.md)（第 193 行）、[guidance-rules.md](math-modeling-paper-writing-skill/references/guidance-rules.md)（G-27 / C-01）与 [section-guide.md](math-modeling-paper-writing-skill/references/section-guide.md)（§12.3）均规定：“公式先渲染成图片，再插入正式论文”。
- **实战影响**：
  你本机已具备完整的 `xelatex` 环境，而多数数模比赛（如 MathorCup）最终提交 PDF。将几十上百个公式转成图片插入会导致**清晰度下降、字号与基线错位、改一个符号就要重新截图**，极度消耗比赛后期宝贵时间。
- **建议改法**：
  修改论文 Skill 的排版默认策略：**默认采用 LaTeX 原生公式 + `xelatex` 编译矢量 PDF**（若强制交 Word 则用 `pandoc` 转原生 OMML 可编辑公式），严禁批量将公式图片化。

### 4. [P0·交互节奏] 建模 Skill 每小问停顿 6 次，拖慢限时赛进度

- **现状与依据**：
  [AGENTS.md](AGENTS.md)（第 10 行）要求“在已授权范围内连续完成分析、实现、必要验证和交付，不在每一步重复请求确认”；但 [mathmodel-modeling-skill/SKILL.md](mathmodel-modeling-skill/SKILL.md)（第 22–24 行）强制要求 M0–M5 **每个子阶段结束都必须停下等待用户确认**（4 个小问需停顿 24 次）。
- **实战影响**：
  限时竞赛中频繁卡在中间步骤，无法发挥 Agent 连续编码、跑数、报错自修复与绘图的自动化优势。
- **建议改法**：
  在建模 Skill 中增设**“竞赛两段式验收模式”**：
  1. **检查点 1（M0 + M1 合并验收）**：人工拍板题意口径、核心假设、基线与主模型选型（防止大方向跑偏）。
  2. **检查点 2（M2 → M5 连续跑通）**：方案敲定后，授权 Agent 一口气完成数学建式、数据清洗、代码实跑、灵敏度/残差检验、学术绘图与本问结论交接，再集中交你审核。

### 5. [P1·模型覆盖] 补充“大数据与机器学习赛道”建模规范

- **现状与依据**：
  [mathmodel-modeling-skill/SKILL.md](mathmodel-modeling-skill/SKILL.md)（第 86–92 行）与 [model-selection.md](mathmodel-modeling-skill/references/model-selection.md) 主要覆盖传统评价（AHP/TOPSIS）、小样本统计、ARIMA/GM(1,1)、规划与微分方程；而当前目录中已有 `MathorCup大数据挑战赛` 赛题。
- **实战影响**：
  面对大规模表格特征工程、树模型对比、复杂时序/实体切分时缺少开箱即用的防踩坑约束。
- **建议改法**：
  在建模 Skill 的模型表与验证指南中补充大数据准则：
  - **演进路线**：简单统计/线性基线（Ridge / Logistic / 朴素时序） $\rightarrow$ GBDT 主力模型（LightGBM / XGBoost）同口径对比；
  - **防泄漏红线**：时序预测强制用滚动/时间点切分（`TimeSeriesSplit`），跨个体泛化强制隔离实体（`GroupKFold`），特征缩放与编码严格在训练折内拟合；
  - **可解释性**：黑盒模型必须配套特征重要性排序、部分依赖或 SHAP 解释，支撑论文的“结果分析”章节。

---

## 二、Gemini + Antigravity 竞赛实战 SOP（四阶段打法）

核心分工原则：**你做总架构师（把控题意、假设、模型选型与常识核查），Antigravity 做全栈执行组（清洗、编码、实跑、验证、画图、填表、编译 PDF）。**

### 阶段 1：开赛破题与全量数据摸底（前 30–40 分钟）

把赛题 PDF 和官方附件放入目录（**原始附件全程只读不动**），直接发送开局指令：

```text
请读取赛题 PDF 与所有附件说明，完成全题预读并派子 Agent 对各附件做快速 EDA
（字段含义、行数、唯一主键、时间跨度、缺失率、异常值与表间关联）。
初始化 STATUS.md，并提交问题 1 的 M0+M1（题意与交付物拆解、核心假设、
可解释基线 + 主模型对比方案）。先不写正式求解代码，等我拍板。
```

- **拿不准路线时**：输入 `/grill-me`，让我用几道关键选择题帮你快速做技术取舍；或用 `/plan` 先拉出整题依赖关系与时间表。

### 阶段 2：逐问“两段式”攻坚（核心计算期）

在 M0+M1 阶段，你重点检查 3 件事：
1. **评价指标与交付物**是否完全对齐原题（有没有漏掉附件结果表格式要求）；
2. **假设**是否合理（不能把题目核心难点直接假设掉）；
3. **是否有基线对比**（评委极看重“基线 $\rightarrow$ 发现不足 $\rightarrow$ 改进模型 $\rightarrow$ 指标提升”的论证链）。

你确认方案后，直接下发连续执行指令：

```text
问题 1 的 M0+M1 方案通过。请连续推进完成 M2–M5：
1. 写出严格数学表达（区分决策变量、参数、目标函数与约束）；
2. 清洗数据另存至 data/processed/，编写并实际运行基线与主模型代码（固定随机种子）；
3. 完成残差/约束可行性与关键参数灵敏度检验；
4. 生成 300 DPI 中文学术图表保存至 results/q1/；
5. 输出本问交接摘要并更新 STATUS.md。
```

- **深度攻坚**：遇到复杂数学推导或多方案权衡，输入 `/boost`。
- **长耗时寻优**：深夜跑网格搜索、蒙特卡洛或启发式算法，可用 `/goal`；Antigravity 后台任务跑完会自动唤醒，期间你可以和我同步讨论下一问的建模思路。

### 阶段 3：边算边写，尽早编译 PDF（预留至少 30% 时间）

**切忌算完最后一问才开始写论文！** 当第 1、2 问完成 M5 验收后，即可并行启动论文起草：

```text
按 math-modeling-paper-writing 建立 P0–P1 证据台账与追溯矩阵，
基于 LaTeX 模板起草问题重述、问题分析、模型假设、符号说明及问题 1–2 的建立与求解。
所有数值必须直接读取 results/ 下的结果文件，严禁手抄或编造；写完后用 xelatex 编译 PDF 检查版式。
```

- **图表全代码化**：统一编写一份 `src/plot_style.py` 锁定中文字体（如 SimHei / Microsoft YaHei + Times New Roman）、配色、字号与坐标轴单位。上游重算数据后，一键重跑脚本即可刷新全部论文插图。
- **真实文献核实**：需要补充参考文献时，配合联网搜索或 `/browser` 查证真实期刊、年份、卷期与 DOI；无法核实的律标 `[待补：文献支持]` 由你在知网手工确认，**零容忍幻觉文献**。

### 阶段 4：终稿“红队盲审”与去 AI 腔（交卷前 1–1.5 小时）

1. **独立子 Agent 评委盲审（模式 E）**：
   写作完成后，让我启动一个**全新的子 Agent**（不带前文写作惯性），专门扮演挑剔评委：
   ```text
   请启动一个独立子 Agent，读取原题 PDF、results/ 结果表和当前论文全稿，
   严格按 math-modeling-paper-writing 的模式 E（只评不改）与 10 道质量门进行盲审：
   重点核查漏答交付物、摘要与正文数值/单位不一致、符号复用、以及超出证据的过度结论。
   ```
2. **终稿去 AI 腔润色**：
   你全局已安装 `humanizer` 技能。盲审修完实质问题后，调用 `humanizer` 对**摘要、问题分析、模型评价**做最后一遍文风打磨（去除“不仅…而且…”“总而言之”、机械三排比与空洞吹嘘），同时**严格锁死所有公式符号与实验数值不变**。

---

## 三、Antigravity 常用指令速查与防翻车铁律

### 常用斜杠命令速查

| 命令 | 竞赛适用时机 |
| :--- | :--- |
| `/plan` | 开赛初期梳理全题小问依赖、实验分工与时间预算 |
| `/grill-me` | 某小问存在多条建模路线，通过快问快答对齐最优方案 |
| `/boost` | 核心小问数学推导、复杂约束检查或多视角交叉验证 |
| `/goal` | 夜间长耗时代码调优、完整跑通多组实验直到满足验收条件 |
| `/compact` | **每做完 1 个小问后必用**，压缩历史冗余输出，释放上下文窗口 |
| `/browser` | 检索公开权威数据统计口径、核实真实学术参考文献 DOI |

### 三个防翻车黄金习惯

1. **`STATUS.md` + `/compact` 接力机制**：
   数学建模代码输出多、战线长。每完成一个小问并把有效结果路径写入 `STATUS.md` 和 `results/qX/handoff.md` 后，立即执行 `/compact`（或新开干净对话让我先读 `STATUS.md`）。上下文越清爽，跨小问的符号一致性和代码一次通过率越高。
2. **用子 Agent 隔离“脏活”**：
   脏数据探查、报错调试、单张图表反复调间距配色、独立复算核对，都可以让我派子 Agent 在独立上下文中处理完只汇报干净结果，避免把几千行日志塞满主对话。
3. **上游改动必标“待复核”**：
   若第 3 问发现第 1 问的某个清洗阈值需要微调，重跑第 1 问后必须按 `STATUS.md` 同步更新依赖它的第 2、3 问结果、正文表格与摘要数字，绝不出现“改了正文、忘了改摘要”的低级失误。
