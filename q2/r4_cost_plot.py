"""Show interval efficiency and both green-light denominators on the same held-out observations."""
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter,MultipleLocator
from shared.contract_config import OUTPUT_Q2_DIR
from q2.plot_q2_figures import configure
def main():
 configure();d=OUTPUT_Q2_DIR/'round4';c=pd.read_csv(d/'calibration_comparison.csv');t=pd.read_csv(d/'triage_generation_repeat.csv')
 tri=t.groupby(['generation','rate'])[['false_green','green','positive','n']].sum();tri['fnr']=tri.false_green/tri.positive;tri['share']=tri.false_green/tri.green
 fig,axes=plt.subplots(2,2,figsize=(11.5,6.8));fig.subplots_adjust(left=.085,right=.97,top=.82,bottom=.13,wspace=.25,hspace=.49)
 fig.suptitle('联合覆盖的代价与绿灯安全',x=.073,y=.973,ha='left',fontsize=18,weight='bold',color='#233B4A')
 fig.text(.074,.902,'同一 15 个外折。下排合并同一缺失档的阳性、绿灯与误放计数，再计算比例。',fontsize=10,color='#536572')
 panels=[('mean_joint_piw_core40','Core-40 联合区间平均宽度'),('aps_mean_set_size','RAPS 风格集合平均类数'),('fnr','误放阳性数 / 全部阳性数'),('share','误放阳性数 / 全部绿灯数')]
 for ax,(k,title) in zip(axes.flat,panels):
    for gen,col,marker,label in [('r3','#A45A21','o','Round 3'),('r4','#136B70','s','Round 4')]:
        if k in ('fnr','share'):z=tri.loc[gen,k]
        else:z=c[c.metric==k].set_index('missing_rate')['old' if gen=='r3' else 'new']
        ax.plot(z.index,z.values,label=label,color=col,marker=marker,lw=2.2,ms=5)
    ax.set_title(title,loc='left',fontsize=11,weight='bold');ax.set_xticks([0,.3,.5,.7],['0%','30%','50%','70%']);ax.grid(axis='y',alpha=.22);ax.set_axisbelow(True)
    if k in ('fnr','share'):ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0));ax.set_ylim(bottom=0);ax.yaxis.set_major_locator(MultipleLocator(.01 if k=='fnr' else .04))
    for s in ('top','right'):ax.spines[s].set_visible(False)
 fig.legend(*axes[0,0].get_legend_handles_labels(),loc='center',bbox_to_anchor=(.5,.048),ncol=2,frameon=False)
 for ext in ['pdf','png']:fig.savefig(d/('cost_and_safety.'+ext),dpi=300)
 plt.close(fig)
if __name__=='__main__':main()
