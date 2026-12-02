from base85 import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
def num(v,n=3):
    try:return f'{float(v):.{n}f}' if np.isfinite(float(v)) else 'NA'
    except (TypeError,ValueError):return 'NA'
def mark(r):
    if r['practical_gain']=='True':return '实用优势'
    if r['practical_loss']=='True':return '实用损失'
    if r['equivalent']=='True':return '近似等效' + ('且方向为正' if r['positive']=='True' else '且方向为负' if r['negative']=='True' else '')
    if r['positive']=='True':return '正向，未达实用优势'
    if r['negative']=='True':return '反向，未达实用损失'
    if r['noninferior']=='True':return '非劣，差异方向未定'
    return '未决'
def mdtable(headers,rows):return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join('---' for _ in headers)+' |']+['| '+' | '.join(map(str,row))+' |' for row in rows])
def interval(r):return f"{float(r['point']):+.3f} [{float(r['lo']):+.3f}, {float(r['hi']):+.3f}]"
def drawcurves(rows,methods,scope,value,file,leg_title):
    labs={'GSM8K_FIXED':'GSM8K','SVAMP_OOD':'SVAMP OOD','MATH_FIXED':'MATH'}
    f,axs=plt.subplots(1,3,figsize=(12,4.5),sharey=True);cols=plt.get_cmap('tab20');ks=['1','2','4','8','16' if scope=='n16' else 'All'];colors=['#0e4d78','#c04f26','#2d8073','#855691','#87642b','#496a93','#72767b']
    for ax,p in zip(axs,POOLS):
        pool=[r for r in rows if r['pool']==p and r['scope']==scope and r['form']=='A'];n=int(pool[0]['questions'])
        for i,(m,label) in enumerate(methods):
            dd={r['k']:r[value] for r in pool if r.get('arm',r.get('method'))==m};yy=[float(dd[k]) if k in dd and dd[k]!='NA' else np.nan for k in ks]
            ax.plot(range(5),yy,'o-',ms=3,lw=1.6,color=colors[i] if i<len(colors) else cols((i*2)%20),label=label)
        ax.set_title(f'{labs[p]}  (n={n})',fontsize=11);ax.set_xticks(range(5),ks);ax.grid(axis='y',alpha=.22);ax.spines[['top','right']].set_visible(False);ax.set_xlabel('Candidate budget')
    axs[0].set_ylabel('Best (%)' if value=='Best' else 'Oracle minus Best (pp)');handles,labels=axs[0].get_legend_handles_labels();f.legend(handles,labels,loc='lower center',ncol=min(6,len(methods)),frameon=False,fontsize=8)
    f.suptitle(leg_title,fontsize=12);f.tight_layout(rect=(0,.17,1,.94));f.savefig(dest('FIGURES/'+file+'.pdf'),bbox_inches='tight');plt.close(f)
