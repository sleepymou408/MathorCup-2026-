"""Render all twelve leave-one-beer-out comparisons using their exact table."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np,pandas as pd
from shared.contract_config import OUTPUT_Q2_DIR
from q2.plot_q2_figures import configure
def run():
    configure()
    root=OUTPUT_Q2_DIR/'round4/cross'
    d=pd.read_csv(root/'cross_2x2.csv')
    fig,axes=plt.subplots(1,3,figsize=(12.3,4.3),sharey=True)
    fig.subplots_adjust(left=.085,right=.975,top=.77,bottom=.21,wspace=.13)
    fig.suptitle('两代配方在两代缺陷模型下的留一预测',x=.075,ha='left',y=.967,fontsize=17,weight='bold',color='#243B53')
    fig.text(.077,.84,'每幅为同一款酒。纵轴为优化后的并集概率减去原配方概率，负值表示预测风险下降。',fontsize=10,color='#526575')
    lower=min(-.03,d.delta.min()*1.20);upper=max(.015,d.delta.max()*1.24)
    for ax,bid in zip(axes,[2,40,86]):
        for gen,color,marker,label in [('r3','#B45309','o','Round 3 配方'),('r4','#17616B','s','Round 4 配方')]:
            y=d.query('beer_id==@bid and q1_generation==@gen').set_index('q2_generation').loc[['r3','r4'],'delta'].to_numpy()
            ax.plot([0,1],y,c=color,marker=marker,lw=2,label=label)
            other='r3' if gen=='r4' else 'r4'
            y2=d[(d.beer_id==bid)&(d.q1_generation==other)].set_index('q2_generation').loc[['r3','r4'],'delta'].to_numpy()
            for k,val in enumerate(y):
                above=val>=y2[k]
                ax.annotate(f'{val:.4f}',(k,val),xytext=(0,7 if above else -7),textcoords='offset points',ha='center',va='bottom' if above else 'top',color=color,fontsize=8,bbox=dict(facecolor=fig.get_facecolor(),edgecolor='none',pad=.4))
        ax.axhline(0,c='#718096',lw=.8);ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True)
        ax.set_xticks([0,1],['Round 3 Q2','Round 4 Q2']);ax.set_xlim(-.2,1.2);ax.set_ylim(lower,upper)
        ax.set_title('Beer #'+str(bid),fontsize=12,color='#243B53')
    axes[0].set_ylabel('缺陷并集概率变化')
    fig.legend(*axes[0].get_legend_handles_labels(),loc='center',bbox_to_anchor=(.50,.075),ncol=2,frameon=False)
    for ext in ('png','pdf'):fig.savefig(root/('cross_risk.'+ext),dpi=300)
    plt.close(fig)
if __name__=='__main__':run()
