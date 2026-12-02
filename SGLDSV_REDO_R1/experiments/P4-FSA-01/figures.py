from common import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
colors=dict(P='#125181',T='#a05195',L='#91713d',MC='#39927c',FSA='#cd432c',Majority='#41464a',Oracle='#242334')
def main():
    ab=readrows(ROOT/'BUDGET_ABSOLUTES.csv');ef=readrows(ROOT/'AUX_BUDGET_EFFECTS.csv');heat=readrows(ROOT/'RANK_WEIGHTS.csv')
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':160})
    for scope,label in [('all','All eligible questions'),('n16','Questions with 16 candidates')]:
        ks=['1','2','4','8','All'];pos=np.arange(5);fig,axes=plt.subplots(3,4,figsize=(15,8.5),sharex=True)
        for col,(pool,form) in enumerate([(p,f) for p in POOLS for f in ('A','B')]):
            get=lambda k,a:next(r for r in ab if r['pool']==pool and r['form']==form and r['scope']==scope and r['source']=='equal' and r['k']==k and r['arm']==a)
            a0,a1,a2=axes[:,col];a0.set_title(pool+'\n'+('Fixed group prefixes' if form=='A' else 'Exact subset expectation'),fontsize=10)
            for arm in (*ARMS,*(('Majority',) if form=='A' else ())):
                rows=[get(k,arm) for k in ks]
                for ax,field in [(a0,'Best'),(a1,'Loss')]:ax.plot(pos,[float(r[field]) for r in rows],c=colors[arm],marker='o' if arm=='FSA' else '.',linewidth=2 if arm=='FSA' else 1.05,linestyle='--' if arm=='Majority' else '-')
            a0.plot(pos,[float(get(k,'P')['Oracle']) for k in ks],c=colors['Oracle'],ls=':',lw=1.5)
            dif=[next(r for r in ef if r['pool']==pool and r['form']==form and r['scope']==scope and r['k']==k and r['contrast']=='FSA-P' and r['field']=='Best') for k in ks]
            a2.axhline(0,c='#808080',lw=.8);a2.fill_between(pos,[float(r['lo_pp']) for r in dif],[float(r['hi_pp']) for r in dif],color=colors['FSA'],alpha=.16);a2.plot(pos,[float(r['delta_pp']) for r in dif],c=colors['FSA'],marker='o');a2.set_xticks(pos,ks);a2.set_xlabel('Candidate budget')
            for ax in axes[:,col]:ax.grid(axis='y',alpha=.18)
        for i,title in enumerate(['Best / Oracle (%)','Oracle minus Best (pp)','FSA minus P (pp)']):axes[i,0].set_ylabel(title)
        fig.suptitle('Finite candidate selection  |  '+label,fontsize=15,ha='left',x=.055)
        fig.legend(handles=[Line2D([],[],c=c,label=a,ls=':' if a=='Oracle' else '--' if a=='Majority' else '-') for a,c in colors.items()],loc='lower center',ncol=7,frameon=False)
        fig.tight_layout(rect=[0,.045,1,.95]);fig.savefig(path(f'FIGURES/budget_{scope}.png'),dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(8,3.7));images=[]
    for ax,p in zip(axes,POOLS):
        a=np.zeros((16,16));rows=[r for r in heat if r['pool']==p and r['source']=='42']
        for r in rows:a[int(r['positive_rank'])-1,int(r['negative_rank'])-1]=float(r['mean_weight'])
        img=ax.imshow(a[:9,:9],vmin=0,vmax=.5,cmap='magma_r');ax.set_title(p);ax.set_xlabel('Negative rank');ax.set_ylabel('Positive rank');ax.set_xticks(range(9),range(1,10));ax.set_yticks(range(9),range(1,10));images.append(img)
    fig.subplots_adjust(right=.84,bottom=.15,wspace=.33);fig.colorbar(images[0],cax=fig.add_axes([.87,.19,.022,.62]),label='Mean pair weight');fig.savefig(path('FIGURES/rank_weights.png'),dpi=170);plt.close(fig)
if __name__=='__main__':main()
