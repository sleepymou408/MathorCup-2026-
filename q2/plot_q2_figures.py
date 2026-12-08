"""Paper figures 5–7 for Q2. Run from the root with python -m q2.plot_q2_figures [--demo].

The demo is a deterministic, synthetic contract fixture, never a substitute for
missing experimental results. No training or figure-specific input files required.
"""
import argparse
import json
import os
import tempfile
import warnings
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager as fm
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.ticker import MaxNLocator, MultipleLocator, PercentFormatter

from shared.contract_config import CORE_40, OUTPUT_Q2_DIR

NAVY, TEAL, AMBER, RED, GRAY, BG = (
    "#243B53", "#17616B", "#B45309", "#B91C1C", "#64748B", "#F8FAFC"
)
RATES = [0., .3, .5, .7]
MODELS = ["B0", "A1", "Full", "A3", "Full_ResMAE", "Tabular_MAE"]
STYLES = list(zip((GRAY, AMBER, TEAL, NAVY, RED, GRAY), ("o", "s", "D", "^", "v", "X"),
                  ("--", "-.", "-", ":", "--", "-"), ("", "//", "", "\\\\", "xx", "..")))
CV = """model missing_rate style_top1_mean style_top1_std style_top3_mean style_macro_f1_mean
core40_mae_mean core40_mae_std core40_r2_mean core40_r2_std full50_mae_mean full50_r2_mean
af30_mae_mean defect_roc_auc_mean defect_roc_auc_std defect_pr_auc_mean defect_brier_mean
pdr_style_top1_pct pdr_core40_mae_pct pdr_core40_r2_pct pdr_defect_auc_pct
wilcoxon_p_vs_b0_core40_mae wilcoxon_p_vs_b0_style_top1 wilcoxon_p_vs_b0_defect_auc""".split()
EB = """missing_rate reference_truth method focus_n_neg focus_x4vg_fpr x4vg_fpr_reduction
union_roc_auc union_brier eb_z0_mean""".split()
CAL = """missing_rate marginal_coverage_core40 marginal_coverage_full50 joint_coverage_core40
mean_piw_core40 mean_joint_piw_core40 width_error_spearman_core40 plain_cp_coverage_core40
plain_cp_piw_core40 aps_coverage aps_mean_set_size aps_singleton_rate triage_green_rate
triage_yellow_rate triage_red_rate triage_green_fnr triage_red_precision triage_overall_coverage""".split()
FILES = ("q2_cv_metrics_by_missing_rate.csv", "q2_style_eb_threshold_comparison.csv",
         "q2_conformal_calibration.csv", "q2_batch_demo_cases.json")
STEMS = ("fig5_q2_architecture", "fig6_q2_pdr_ablation", "fig7_q2_conformal_dashboard")
METHODS = ("uniform_noisy_or", "eb_full_prob")
TRUTHS = ("uniform_tau_1.0", "style_eb_tau")
PDR = ["pdr_style_top1_pct", "pdr_core40_mae_pct", "pdr_core40_r2_pct", "pdr_defect_auc_pct"]
PVAL = {"pdr_style_top1_pct": "wilcoxon_p_vs_b0_style_top1",
        "pdr_core40_mae_pct": "wilcoxon_p_vs_b0_core40_mae",
        "pdr_defect_auc_pct": "wilcoxon_p_vs_b0_defect_auc"}


def demo_inputs():
    cv, eb, cal = [], [], []
    for i, name in enumerate(MODELS):
        gain = (0, .035, .08, .052, .071, .024)[i]
        base = np.array([.74 + gain, .38 - gain, .51 + gain, .79 + gain])
        for r in RATES:
            diff = r * (1 - gain * 6) * np.array([-.29, .20, -.36, -.15])
            acc, mae, r2, auc = base + diff
            pdr = 100 * diff / base * [-1, 1, -1, -1]
            p = (1., .038, .0007, .007, .0017, .13)[i]
            cv.append([name, r, acc, .019 + .012*r, min(.98, acc + .14), acc - .05,
                       mae, .016, r2, .028, mae + .02, r2 - .02, mae - .01,
                       auc, .021, auc - .11, 1 - auc, *pdr, p, min(1, p*2), min(1, p*3)])
    for r in RATES:
        for j, truth in enumerate(TRUTHS):
            n = 48 + 6*j
            fp = round((.20 + .08*r - .03*j)*n)
            saved = round((.06 + .04*r)*n)
            for k, method in enumerate(METHODS):
                eb.append([r, truth, method, n, (fp - k*saved)/n, saved/n,
                           .82 + .03*k - .1*r, .16 - .02*k + .04*r, .12 + .02*r])
        g, y = .62 - .38*r, .22 + .33*r
        cal.append([r, .914-.012*r, .91-.015*r, .90+.008*r, .86+.64*r,
                    1.4+.9*r, .22+.37*r, .916-.19*r, .89, .925-.023*r,
                    2.2+2.5*r, .48-.4*r, g, y, 1-g-y, .026+.018*r,
                    .88-.075*r, .924-.02*r])
    cases = []
    for i, (bid, triage, style, coarse) in enumerate([
            (2, "YELLOW", "Wheat", "Wheat"), (40, "RED", "Tripel", "Ale"),
            (223, "GREEN", "Pilsner", "Lager")]):
        risk = (.54, .86, .12)[i]
        compounds = ["ethyl_hexanoate", "X4VG", "isoamyl_acetate"]
        h = []
        for j, dim in enumerate(("bitternes", "body", "A_esters_all", "sweetness")):
            pred = .25*j-.42+.2*i
            true = pred + (.18, -.32, .55, .22)[j]
            lo, hi = pred-.36, pred+.43
            h.append(dict(dim=dim, true=true, pred=pred, lower=lo, upper=hi, covered=lo<=true<=hi))
        cases.append(dict(beer_id=bid, true_fine_style=style, true_coarse_style=coarse,
                          true_defect_union=int(i==1), miss_rate_actual=(.48, .52, .49)[i],
                          style_top3=[dict(style=s, prob=p) for s, p in
                                      zip([style, "Dubbel", "Strong ale"], [.58, .21, .12])],
                          aps_style_set=[style, "Dubbel"], aps_set_size=2,
                          defect_risk=dict(p_union_noisy_or=risk+.05, p_union_eb=risk, triage=triage,
                                           per_defect_prob={"X4vg": risk}, per_defect_attribution={"X4vg": 1.}),
                          chemical_oav={"X4VG": 1.12+.1*i}, sensory_highlights=h,
                          top3_retest_compounds=[dict(rank=j+1, compound=c, imp_var=v,
                              importance_weight=.8, uncertainty_reduction_score=.8*v)
                              for j,(c,v) in enumerate(zip(compounds,[.42,.30,.16]))] if i==0 else []))
    return (pd.DataFrame(cv, columns=CV), pd.DataFrame(eb, columns=EB), pd.DataFrame(cal, columns=CAL),
            dict(missing_rate_demo=.5, cases=cases))


def read_inputs(folder):
    missing = [file for file in FILES if not (folder / file).is_file()]
    if missing:
        raise ValueError(f"{folder} 缺少正式输入文件 " + ", ".join(missing))
    frames = [pd.read_csv(folder / f, encoding="utf-8-sig") for f in FILES[:3]]
    return (*frames, json.loads((folder / FILES[3]).read_text(encoding="utf-8-sig")))


def check_inputs(cv, eb, cal, batch):
    for df, cols, keys, filename in zip((cv, eb, cal), (CV, EB, CAL),
            (["model","missing_rate"], ["reference_truth","method","missing_rate"], ["missing_rate"]), FILES):
        missing = set(cols).difference(df)
        if missing:
            raise ValueError(f"{filename} 缺少列 {sorted(missing)}")
        if df.empty or df[keys].isna().any().any() or df.duplicated(keys).any():
            raise ValueError(f"{filename} 为空、键缺失或键重复 {keys}")
        for col in set(cols) - {"model", "reference_truth", "method"}:
            df[col] = pd.to_numeric(df[col], errors="raise")
            if np.isinf(df[col]).any():
                raise ValueError(f"{filename} / {col} 含无限值")
        if set(df.missing_rate) != set(RATES):
            raise ValueError(f"{filename} 缺失率档位不符合契约")
    models = [m for m in MODELS if m in set(cv.model)]
    if not set(MODELS[:4]).issubset(models):
        raise ValueError("缺少必需消融模型 B0 / A1 / Full / A3")
    for name in models:
        part = cv.loc[cv.model == name]
        if set(part.missing_rate) != set(RATES):
            raise ValueError(f"{name} 缺少档位")
        metrics = ["style_top1", "core40_mae", "core40_r2", "defect_roc_auc"]
        for m in metrics:
            if part[[m+"_mean",m+"_std"]].isna().any().any() or (part[m+"_std"] < 0).any():
                raise ValueError(f"{name} / {m} 均值或标准差无效")
        if part.loc[part.missing_rate == .7, PDR].isna().any().any():
            raise ValueError(f"{name} 70% PDR 缺值")
        ps = part[list(PVAL.values())].stack()
        if ((ps<0)|(ps>1)).any():
            raise ValueError(f"{name} 的 Wilcoxon p 值超出 [0,1]")
    required = [CAL[i] for i in (1,3,4,7,8,9,10,12,13,14)]
    if cal[required].isna().any().any():
        raise ValueError("覆盖率、宽度、集合大小或分流占比缺值")
    shares = cal[['triage_green_rate', 'triage_yellow_rate', 'triage_red_rate']]
    if (shares < 0).any().any() or not np.allclose(shares.sum(axis=1), 1., atol=.001):
        raise ValueError("三色分流占比须非负且合计为 1")
    if not set(eb.reference_truth).issubset(TRUTHS) or not set(eb.method).issubset(METHODS):
        raise ValueError("EB 参照或方法键无效")
    if batch["missing_rate_demo"] not in RATES or not batch["cases"]:
        raise ValueError("批次缺失率无效或案例列表为空")
    for c in batch["cases"]:
        if c["defect_risk"]["triage"] not in ("GREEN","YELLOW","RED"):
            raise ValueError(f"Beer #{c['beer_id']} 分流键无效")
        for h in c["sensory_highlights"]:
            v = [h[key] for key in ("lower","upper","pred","true")]
            if not np.isfinite(v).all() or v[0] > v[1]:
                raise ValueError(f"Beer #{c['beer_id']} 感官数据无效")
        for t in c["top3_retest_compounds"]:
            if not np.isfinite(t["uncertainty_reduction_score"]) or t["uncertainty_reduction_score"] < 0:
                raise ValueError(f"Beer #{c['beer_id']} 补测得分无效")
    return models


def configure():
    # Some Windows font caches contain only the light and bold YaHei faces.
    regular = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts/msyh.ttc"
    if regular.exists():
        fm.fontManager.addfont(regular)
    faces = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    if not any(e.name in faces[:2] for e in fm.fontManager.ttflist):
        raise ValueError("请安装 Microsoft YaHei 或 SimHei 后再导出中文图")
    mpl.rcParams.update({
        "font.family":"sans-serif", "font.sans-serif":faces, "axes.unicode_minus":False,
        "pdf.fonttype":42, "figure.facecolor":BG, "axes.facecolor":BG, "savefig.facecolor":BG,
        "text.color":NAVY, "axes.labelcolor":NAVY, "axes.edgecolor":GRAY,
        "xtick.color":GRAY, "ytick.color":GRAY, "axes.spines.top":False,
        "axes.spines.right":False, "axes.linewidth":.65, "font.size":10,
        "axes.labelsize":10, "xtick.labelsize":9, "ytick.labelsize":9,
        "legend.frameon":False, "legend.fontsize":9, "lines.solid_capstyle":"round",
    })
    return fm.findfont(fm.FontProperties(family=faces))


def header(fig, n, title, subtitle, demo):
    fig.text(.047,.952, f"图 {n:02d}", fontsize=13, weight="bold", color=TEAL, va="center")
    fig.text(.118,.952,title,fontsize=19,weight="bold",va="center")
    fig.text(.953,.952,"合成示例 · 仅供验图" if demo else "问题二  /  复赛",ha="right",
             va="center",fontsize=10,color=AMBER if demo else GRAY)
    fig.text(.048,.901,subtitle,fontsize=10,color=GRAY,va="center")
    fig.add_artist(Line2D([.048,.953],[.873,.873],transform=fig.transFigure,color=TEAL,lw=1))


def heading(fig,x,y,letter,title):
    fig.text(x,y,letter,fontsize=12,weight="bold",color=TEAL,va="center")
    fig.text(x+.033,y,title,fontsize=13,weight="bold",va="center")


def chart(fig,rect, rates=False):
    ax = fig.add_axes(rect)
    ax.grid(axis="y", color=GRAY, alpha=.18, lw=.65)
    ax.set_axisbelow(True)
    ax.tick_params(width=.6, length=3, pad=4)
    if rates:
        ax.set(xticks=RATES, xlim=(-.035,.735), xlabel="缺失率")
        ax.xaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    return ax


def architecture(demo):
    fig = plt.figure(figsize=(13,5.2))
    header(fig,5,"三模态融合与共形预警架构","TriModal-BrewGuard Lite    /    从化学谱补全到批次风险分流与补测决策",demo)
    ax = fig.add_axes([.04,.04,.92,.79],xlim=(0,12),ylim=(0,4.4))
    ax.axis("off")

    def box(x,y,w,h,col,label,fs=11):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.01,rounding_size=.09",
                     ec=col,fc=mpl.colors.to_rgba(col,.045),lw=1.05))
        ax.text(x+.15,y+h/2,label,va="center",fontsize=fs,linespacing=1.4)
    def arrow(start,end):
        ax.add_patch(FancyArrowPatch(start,end,arrowstyle="-|>",mutation_scale=11,
                                    color=GRAY,lw=1.05,shrinkA=1,shrinkB=1))
    for x, label in [(0,"01  /  模态输入"),(3.77,"02  /  融合与校正"),(8.61,"03  /  闭环输出")]:
        ax.text(x,4.14,label,fontsize=12,weight="bold",color=TEAL)
    ys = [3.27,2.00,.72]
    inputs = ["模态 1  ·  附件 1\n231 维谱 + 折内 LOD 标记",
              "模态 2  ·  附件 2\n231×231 Spearman 图 + 9 社区",
              "模态 3  ·  附件 3\n6→24 父子评分卡拓扑"]
    blocks = ["非参数高斯 Copula 补全\n与解析方差 $\\sigma^2_{\\mathrm{imp}}$",
              "双空间风格与收缩原型\n逐维 SVR、六组树模型与 Full-50 组合\n五项稀疏缺陷概率 + Noisy-OR",
              "附件 3  ·  6 语义块\n父子门控 OOF 岭校正"]
    for i,y in enumerate(ys):
        box(.02,y-.44,3.25,.88,GRAY,inputs[i])
        h = 1.10 if i==1 else .88
        box(3.78,y-h/2,4.04,h,TEAL,blocks[i])
        arrow((3.28,y),(3.76,y))
    # The attachment-2 graph also informs the fold-fitted Copula prior.
    ax.plot([3.48,3.48],[ys[1],ys[0]-.20],color=GRAY,lw=1.05)
    arrow((3.48,ys[0]-.20),(3.76,ys[0]-.20))
    arrow((5.80,ys[0]-.45),(5.80,ys[1]+.56))
    arrow((5.80,ys[1]-.56),(5.80,ys[2]+.45))
    outs = ["①  RAPS 风格预测集","②  感官强度校准边际区间\n     Core-40 联合预测带",
            "③  五缺陷并集 / EB 风险\n     五缺陷归因与 OAV 溯源","④  独立 Mondrian 三色分流\n     黄灯 Top-3 补测推荐"]
    yo = [3.52,2.56,1.60,.64]
    # Collect the multitask heads and sensory correction before branching.
    for y in ys[1:]:
        ax.plot([7.83,8.23],[y,y],color=GRAY,lw=1)
    ax.plot([8.23,8.23],[yo[-1],yo[0]],color=GRAY,lw=1)
    for j,(y,t) in enumerate(zip(yo,outs)):
        arrow((8.23,y),(8.60,y))
        box(8.62,y-.39,3.34,.78,AMBER if j==3 else NAVY,t,10.5)
    return fig


def ablation(cv, models, demo):
    fig = plt.figure(figsize=(13.5,9.2))
    header(fig,6,"缺失压力下的多任务表现与消融比较",
           "评估均值与 ±1 标准差    /    各模型以自身 0% 缺失结果为 PDR 基线",demo)
    data = {m:cv[cv.model==m].set_index("missing_rate").loc[RATES] for m in models}
    handles = []
    for m in models:
        color, mark, ls, _ = STYLES[MODELS.index(m)]
        handles.append(Line2D([],[],label=m,color=color,marker=mark,ls=ls,lw=1.6,ms=5))
    fig.legend(handles=handles,loc="center",bbox_to_anchor=(.50,.842),ncol=len(handles))
    for x,y,k,title in [
        (.048,.788,"(a)","风格 Top-1 准确率"),(.533,.788,"(b)","Core-40 感官误差"),
        (.048,.410,"(c)","感官解释度与缺陷判别能力"),(.533,.410,"(d)","70% 缺失下的相对退化率")]:
        heading(fig,x,y,k,title)
    specs = [
        ([.087,.519,.379,.232],"style_top1","准确率",True),
        ([.589,.519,.362,.232],"core40_mae","MAE（附件4标准化评分单位）",False),
        ([.089,.125,.152,.21],"core40_r2","平均 R²",False),
        ([.322,.125,.149,.21],"defect_roc_auc","ROC-AUC",False)]
    for rect, key, ylabel, percent in specs:
        ax = chart(fig,rect,True)
        for m in models:
            c,mark,ls,_ = STYLES[MODELS.index(m)]
            df=data[m]
            ax.errorbar(RATES,df[key+"_mean"],yerr=df[key+"_std"],color=c,marker=mark,
                        ls=ls,lw=1.65,ms=4.7,capsize=2,elinewidth=.8,mec=c,mfc=BG)
        ax.set_ylabel(ylabel)
        if percent:
            ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        if key in ("core40_r2","defect_roc_auc"):
            ax.set_title("Core-40" if key=="core40_r2" else "任务③ · 缺陷",fontsize=10)
            ax.tick_params(axis="x",labelsize=8)
    ax = chart(fig,[.581,.125,.372,.227])
    w = .82/len(models)
    for i,m in enumerate(models):
        c,_,_,hatch = STYLES[MODELS.index(m)]
        row = data[m].loc[.7]
        vals = row[PDR].to_numpy(dtype=float)
        bars = ax.bar(np.arange(4)+(i-(len(models)-1)/2)*w,vals,width=.94*w,
                      facecolor=mpl.colors.to_rgba(c,.78),edgecolor=c,hatch=hatch,lw=.65)
        for b,key,v in zip(bars,PDR,vals):
            if m == "B0" or key not in PVAL:
                continue
            p = row[PVAL[key]]
            s = ("?" if pd.isna(p) else "***" if p < .001 else "**" if p < .01
                 else "*" if p < .05 else "")
            ax.annotate(s,(b.get_x()+b.get_width()/2,v),xytext=(0,2 if v>=0 else -2),
                        textcoords="offset points",ha="center",va="bottom" if v>=0 else "top",
                        fontsize=8,rotation=90,weight="bold",color=c)
    ax.margins(y=.19)
    ax.axhline(0,color=GRAY,lw=.7)
    ax.set(xticks=range(4), xticklabels=["风格 Top-1","感官 MAE","感官 R²","缺陷 AUC"],ylabel="PDR（%）")
    fig.text(.048,.048,"PDR 正值表示退化。各组柱序同上方图例。星号为 70% 档该指标相对 B0 的配对 Wilcoxon 检验，"
             "* p < 0.05，** p < 0.01，*** p < 0.001。R² 未提供检验。? 表示 p 值缺失。",fontsize=9,color=GRAY)
    return fig


def number(x, pattern):
    return "—" if pd.isna(x) else format(x,pattern)


def dashboard(cal, eb, batch, demo):
    fig = plt.figure(figsize=(14,9.8))
    header(fig,7,"共形校准、风险分流与批次补测",
           "四档缺失率下的覆盖与效率    /    批次视图连接感官预测区间和缺失化合物补测排序",demo)
    for x,y,k,title in [
        (.048,.839,"(a)","Mask-Conditional 与参照覆盖率"),(.53,.839,"(b)","区间宽度与不确定度校准"),
        (.048,.455,"(c)","Mondrian 三色分流"),(.53,.455,"(d)","典型批次的区间与补测优先级")]:
        heading(fig,x,y,k,title)
    d = cal.set_index("missing_rate").loc[RATES]
    ax = chart(fig,[.093,.548,.369,.202],True)
    for key,label,c,mark,ls in [
            ('marginal_coverage_core40',"Core-40 边际",TEAL,"o","-"),('joint_coverage_core40',"Core-40 联合",NAVY,"s","--"),
            ('aps_coverage',"RAPS 风格集",AMBER,"^","-."),('plain_cp_coverage_core40',"普通 Split-CP 边际",GRAY,"D",":")]:
        ax.plot(RATES,d[key],label=label,color=c,marker=mark,ls=ls,lw=1.7,ms=5,mfc=BG)
    ax.axhline(.90,label="90% 名义目标",color=RED,ls="--",lw=1)
    ax.set_ylabel("覆盖率")
    ax.yaxis.set_major_locator(MultipleLocator(.01))
    ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    ax.legend(loc="lower center",bbox_to_anchor=(.5,1.01),ncol=3,columnspacing=1.,fontsize=8.6)
    ax = chart(fig,[.583,.548,.365,.181],True)
    for key,label,c,mark,ls in [('mean_piw_core40',"Mask-Conditional",TEAL,"o","-"),('plain_cp_piw_core40',"普通 Split-CP",GRAY,"D","--")]:
        ax.plot(RATES,d[key],label=label,color=c,marker=mark,ls=ls,lw=1.7,ms=5)
    ax.set_ylabel("平均区间宽度 PIW")
    ax.legend(loc="upper center",bbox_to_anchor=(.50,1.19),ncol=2,fontsize=8.5)
    # Numeric strip has its own column headers; curves keep a single scale.
    strip = fig.add_axes([.546,.767,.402,.055])
    strip.axis("off")
    for j,(key,title,fmt) in enumerate([(None,"缺失率",".0%"),('width_error_spearman_core40',"宽度–误差 Spearman ρ",".2f"),
                                        ('aps_mean_set_size',"RAPS 平均集合大小",".2f")]):
        y=.86-j*.33
        strip.text(0,y,title,fontsize=8.7,va="center",color=GRAY)
        for k,r in enumerate(RATES):
            strip.text(.49+.153*k,y,number(r if key is None else d.at[r,key],fmt),
                       fontsize=8.7,ha="center",va="center")
    ax = chart(fig,[.093,.137,.369,.215])
    x = np.arange(len(RATES))
    bot = np.zeros(4)
    for key,label,c in zip(['triage_green_rate', 'triage_yellow_rate', 'triage_red_rate'],["绿灯","黄灯","红灯"],[TEAL,AMBER,RED]):
        ax.bar(x,d[key],bottom=bot,label=label,color=c,width=.55)
        bot += d[key].to_numpy()
    ax.set(xlim=(-.6,3.6),ylim=(0,1),xticks=x,xticklabels=[f"{r:.0%}" for r in RATES],
           ylabel="批次占比",xlabel="缺失率")
    ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    ax.legend(loc="upper left",bbox_to_anchor=(-.02,1.47),ncol=3,fontsize=9)
    for y,key,label in [(1.19,'triage_green_fnr',"绿灯 FNR"),(1.075,'triage_red_precision',"红灯精确率")]:
        ax.text(-.02,y,label,transform=ax.transAxes,fontsize=8.4,ha="right",va="center",color=GRAY)
        for i,value in enumerate(d[key]):
            ax.text(i,y,number(value,".1%"),transform=ax.get_xaxis_transform(),ha="center",va="center",fontsize=9)
    case_panel(fig, batch, eb)
    fig.text(.048,.048,"覆盖率与分流占比按缺失率分档。区间宽度以附件4标准化评分单位计。"
             "绿灯 FNR 为真实缺陷批次中分流至绿灯的比例。破折号表示指标未定义。",fontsize=9,color=GRAY)
    return fig


def case_panel(fig,batch,eb):
    rate = batch["missing_rate_demo"]
    cases = sorted(batch["cases"],key=lambda c:([2,40,223].index(c["beer_id"])
                   if c["beer_id"] in (2,40,223) else 3, c["beer_id"]))
    def core(c):
        return [h for h in c["sensory_highlights"] if h["dim"] in CORE_40][:4]
    eligible = [c for c in cases if core(c)]
    rep = next((c for c in eligible if c["defect_risk"]["triage"] == "RED"),
               next(iter(eligible), None))
    yellow = next((c for c in cases if c["defect_risk"]["triage"]=="YELLOW"
                   and c["top3_retest_compounds"]),None)
    lights={"GREEN":"绿灯","YELLOW":"黄灯","RED":"红灯"}
    for xx,c,title in [(.55,rep,"Core-40 关键感官"),(.769,yellow,"Top-3 补测化合物")]:
        fig.text(xx,.412,title,fontsize=10.8,weight="bold")
        if c:
            fig.text(xx,.385,f"Beer #{c['beer_id']}  ·  {lights[c['defect_risk']['triage']]}  ·  {rate:.0%} 缺失档",
                     fontsize=9,color=GRAY)
    def local(left,width):
        a=fig.add_axes([left,.159,width,.19])
        a.set_yticks([])
        a.spines["left"].set_visible(False)
        a.tick_params(axis="x",labelsize=8)
        a.xaxis.set_major_locator(MaxNLocator(nbins=4))
        a.grid(axis="x",alpha=.14,color=GRAY)
        a.set_axisbelow(True)
        return a
    a=local(.55,.173)
    if rep:
        hh=core(rep)
        for j,h in enumerate(hh):
            y=len(hh)-j
            a.errorbar((h["lower"]+h["upper"])/2,y,xerr=(h["upper"]-h["lower"])/2,
                       fmt="none",ecolor=TEAL,elinewidth=1.7,capsize=3)
            a.plot(h["pred"],y,"o",color=TEAL,ms=5)
            a.plot(h["true"],y,"D",mfc=BG,mec=AMBER,ms=5.5)
            a.text(.01,y+.23,h["dim"],transform=a.get_yaxis_transform(),fontsize=9)
        a.set_ylim(.63,len(hh)+.67)
        a.set_xlabel("标准化评分",fontsize=9)
        a.legend(handles=[Line2D([],[],color=TEAL,marker="o",label="预测及区间"),
                          Line2D([],[],color=AMBER,marker="D",mfc=BG,ls="",label="真值")],
                 loc="lower left",bbox_to_anchor=(-.05,.99),fontsize=8,ncol=2,columnspacing=.9)
    else:
        a.axis("off")
        a.text(0,.5,"无 Core-40 案例区间",transform=a.transAxes,color=GRAY)
    a=local(.769,.178)
    if yellow:
        rec=sorted(yellow["top3_retest_compounds"],key=lambda t:t["rank"])[:3]
        scores=[t["uncertainty_reduction_score"] for t in rec]
        a.set_xlim(0,1.35*(max(scores) or 1.))
        a.set_ylim(.55,len(rec)+.78)
        for j,(t,v) in enumerate(zip(rec,scores)):
            y=len(rec)-j
            a.barh(y,v,height=.25,color=AMBER)
            label=f"{t['rank']:d}   {t['compound']}"
            a.text(0,y+.19,label,fontsize=9,va="bottom",wrap=False)
            a.annotate(f"{v:.3g}",(v,y),xytext=(3,0),textcoords="offset points",va="center",fontsize=8)
        a.set_xlabel("边际不确定度缩减得分",fontsize=9)
    else:
        a.axis("off")
        n_yellow = sum(c["defect_risk"]["triage"] == "YELLOW" for c in cases)
        a.text(0,.6,f"该档示例共 {len(cases)} 个批次\n其中 {n_yellow} 个为黄灯",transform=a.transAxes,
               color=NAVY,fontsize=10.5,linespacing=1.7)
        a.text(0,.37,"无黄灯补测记录可展示",transform=a.transAxes,color=GRAY,fontsize=9)

    # Compare methods against the same labels and the same negative cohort.
    fig.text(.54,.091, f"{rate:.0%} 缺失档  ·  4VG 误报率（统一方法 → EB）",fontsize=9.4,weight="bold")
    parts=[]
    for ref,label in zip(TRUTHS,["统一参照","分风格参照"]):
        sub=eb[(eb.missing_rate==rate)&(eb.reference_truth==ref)].set_index("method")
        if set(METHODS).issubset(sub.index):
            u,e=sub.loc[list(METHODS)].itertuples(index=False)
            if u.focus_n_neg!=e.focus_n_neg:
                raise ValueError(f"{ref} 比较的阴性样本数不一致")
            if u.focus_n_neg and pd.notna(u.focus_x4vg_fpr) and pd.notna(e.focus_x4vg_fpr):
                parts.append(f"{label}  {u.focus_x4vg_fpr:.1%} → {e.focus_x4vg_fpr:.1%}")
                continue
        parts.append(f"{label}  无可比数据")
    fig.text(.54,.070,"     /     ".join(parts),fontsize=9,color=GRAY)


def render(demo=False, folder=OUTPUT_Q2_DIR):
    cv, eb, cal, batch = demo_inputs() if demo else read_inputs(folder)
    models=check_inputs(cv,eb,cal,batch)
    font=configure()
    folder=folder/"_demo_figs" if demo else folder
    folder.mkdir(parents=True,exist_ok=True)
    # Stage all formats before publishing so a rendering error preserves prior figures.
    with tempfile.TemporaryDirectory(dir=folder) as tmp, warnings.catch_warnings():
        warnings.filterwarnings("error",message="Glyph .* missing from font")
        for stem,make in zip(STEMS, (lambda:architecture(demo),lambda:ablation(cv,models,demo),
                                     lambda:dashboard(cal,eb,batch,demo))):
            fig=make()
            try:
                for ext in ("png","pdf"):
                    fig.savefig(Path(tmp)/f"{stem}.{ext}",dpi=300,bbox_inches=None)
            finally:
                plt.close(fig)
        for file in Path(tmp).iterdir():
            file.replace(folder/file.name)
    print(f"已生成 3 张 PNG 与 3 张 PDF  |  {folder}\n中文字体  {font}")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--demo",action="store_true",help="使用合成数据，仅输出至 _demo_figs")
    args=p.parse_args()
    try:
        render(args.demo)
    except (ValueError, KeyError, FileNotFoundError) as exc:
        p.exit(2,f"制图失败  {exc}\n")


if __name__=="__main__":
    main()


