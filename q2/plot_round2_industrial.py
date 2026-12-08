"""Plot the two industrial supplements without changing official figure numbering."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

from shared.contract_config import OUTPUT_Q2_DIR
from q2.plot_q2_figures import configure, BG, TEAL, NAVY, GRAY, RED


def render(folder=OUTPUT_Q2_DIR):
    configure()
    folder=Path(folder)
    front=pd.read_csv(folder/"q2_mondrian_alpha_frontier.csv")
    block=pd.read_csv(folder/"q2_instrument_block_missing.csv")
    fig=plt.figure(figsize=(12.8,6),facecolor=BG)
    fig.text(.055,.93,"仪器通道失效与人工复核负担",fontsize=22,fontweight="bold",color=NAVY)
    fig.text(.055,.865,"本轮工业压力测试　/　15 个外折，250 款留出啤酒",fontsize=11,color=GRAY)
    fig.text(.055,.755,"(a)  分流阈值与错误放行",fontsize=13,fontweight="bold",color=NAVY)
    fig.text(.57,.755,"(b)  整块失效后的感官预测",fontsize=13,fontweight="bold",color=NAVY)
    xs=np.array([.05,.1,.15,.2])
    for bottom,metric,ylabel in ((.473,"yellow_rate","黄灯占比"),(.17,"green_fnr","绿灯 FNR")):
        ax=fig.add_axes([.105,bottom,.35,.195])
        for r,color,mark in ((.5,TEAL,"o"),(.7,NAVY,"s")):
            d=front[front.missing_rate==r].sort_values("alpha_safe")
            if len(d)!=4:raise ValueError("Expected four alpha settings per rate")
            ax.plot(d.alpha_safe,d[metric],color=color,marker=mark,lw=2,ms=5,label=f"{r:.0%} 缺失")
        ax.set_ylabel(ylabel)
        ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        ax.set_xticks(xs)
        ax.set_xlim(.04,.21)
        ax.grid(axis="y",alpha=.18)
        if metric=="green_fnr":
            ax.axhline(.03,ls="--",lw=1,color=RED)
            ax.set_ylim(bottom=0)
            ax.set_xlabel("两类共用 α")
        else:
            ax.tick_params(labelbottom=False)
            ax.legend(loc="lower left",bbox_to_anchor=(0,1.0),ncol=2,frameon=False,fontsize=9)
    scenarios=["Basic_Lab_Only","Drop_Esters_Community","Drop_Hops_Terpenes_Community","Drop_GCMS_Identity33"]
    labels=["仅基础化验","缺酯类社区","缺酒花单萜社区","缺 33 项 GC-MS 标定"]
    models=["B0","A1","Full","A3"]
    matrix=block.pivot(index="scenario",columns="model",values="core40_r2").loc[scenarios,models].to_numpy()
    cmap=LinearSegmentedColormap.from_list("brew_r2",["#f4e5d6","#dce9ea","#5f9ea3","#244b61"])
    norm=Normalize(matrix.min(),matrix.max())
    heat=fig.add_axes([.655,.22,.294,.425])
    heat.pcolormesh(np.arange(5)-.5,np.arange(5)-.5,matrix,cmap=cmap,norm=norm,shading="flat")
    heat.set_xlim(-.5,3.5);heat.set_ylim(3.5,-.5)
    heat.set_xticks(range(4),models)
    heat.set_yticks(range(4),labels)
    heat.tick_params(length=0,labelsize=9.5)
    for i in range(4):
        for j in range(4):
            val=matrix[i,j]
            heat.text(j,i,f"{val:.3f}",ha="center",va="center",fontsize=11,
                      color="white" if norm(val)>.64 else NAVY)
    for spine in heat.spines.values():spine.set_visible(False)
    heat.set_title("Core-40 R²",loc="left",fontsize=10,pad=8,color=GRAY)
    fig.text(.055,.042,"红色虚线为 3% 绿灯 FNR。Full 基础化验按同型缺失校准，其余分块取相近 MCAR 档。覆盖仅指内部测试。",fontsize=9,color=GRAY)
    for ext in ("png","pdf"):
        fig.savefig(folder/f"round2_industrial_stress.{ext}",dpi=300,facecolor=BG)
    plt.close(fig)


if __name__=="__main__": render()

