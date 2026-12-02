"""Pointwise supplementary intervals and transparent ties-at-cut sensitivity on sealed data."""
from core72 import *
from stats72 import weighted_auc,weights_boot
def contrasts(vals):
    p=vals['P','H0']-vals['P','F'];z=vals['FSA','H0']-vals['FSA','F'];df=vals['FSA','F']-vals['P','F'];dh=vals['FSA','H0']-vals['P','H0']
    return {'H_FSA-F_FSA':z,'H_P-F_P':p,'Delta_F':df,'Delta_H0':dh,'J0':dh-df}
def ci(v):return np.quantile(v,[.025,.975])
def main():
    tic=time.perf_counter();rat=[];ties=[];metrics=[];qa=[];tot=np.zeros((10000,3));pnt=np.zeros(3);sens=np.zeros((2,3));agg_t=np.zeros((2,3))
    for pool in POOLS:
        d=data(pool);N=len(d['n']);weights,_=weights_boot(N,BOOT[pool]);scr=npz(R/f'SCORES/{pool}.npz');lst=npz(R/f'LISTS/{pool}.npz');q=npz(R/f'QUESTION/{pool}.npz');y=d['y'];owner=np.empty(len(y),'i4')
        for j,r in enumerate(d['rows']):owner[r]=j
        per={}
        for s in SEEDS:
            sm={};pt={}
            for hd in HEADS:
                for name in ('F','H0'):
                    z=scr[f'{s}/{hd}/{name}'];pair=pairvec(z,y,d['rows']);a=weighted_auc(z,y,owner,weights);sm[hd,name]=np.column_stack((weights@pair/N,a));pt[hd,name]=np.array([pair.mean(),area(z,y)])
            per[s]=(sm,pt)
        per['equal']=({k:np.mean([per[s][0][k] for s in SEEDS],0) for k in sm},{k:np.mean([per[s][1][k] for s in SEEDS],0) for k in pt})
        for s,(sm,pt) in per.items():
            Pt=contrasts(pt)
            for cmp,val in contrasts(sm).items():
                for j,met in enumerate(('Pair','AUROC')):
                    lo,hi=ci(val[:,j]*100);metrics.append(dict(pool=pool,source=s,metric=met,contrast=cmp,point=Pt[cmp][j]*100,lo95=lo,hi95=hi))
        for hd in HEADS:
            c=q[hd+'/c'];Rmask=lst[hd+'/R_mask'];Dmask=lst[hd+'/D_mask'];qmat=np.column_stack((c,c*Rmask,c*Dmask));rep=weights@qmat/N;ex=qmat.mean(0);tot+=rep;pnt+=ex
            def emit(k,ev,rv):
                lo,hi=ci(rv);rat.append(dict(pool=pool,head=hd,metric=k,point_pct=ev*100,lo95=lo*100,hi95=hi*100))
            if ex[0]>0:
                for key,j in [('R_capture',1),('D_capture',2)]:emit(key,ex[j]/ex[0],rep[:,j]/rep[:,0])
                emit('R_minus_D_capture_pp',(ex[1]-ex[2])/ex[0],(rep[:,1]-rep[:,2])/rep[:,0])
            for tn,(tp,vals,mask) in enumerate([('R',sum(lst[f'{s}/{hd}/riskunits'] for s in SEEDS),Rmask),('D',lst['Dbar'],Dmask)]):
                cutoff=vals[mask].min();high=vals>cutoff;boundary=vals==cutoff;days=int(mask.sum()-high.sum());base=c[high].sum();t=np.sort(c[boundary])
                un=(base+t.sum()*days/len(t))/N;l=(base+t[:days].sum())/N;u=(base+t[len(t)-days:].sum())/N if days else base/N
                agg_t[tn]+=[un,l,u];ties.append(dict(pool=pool,head=hd,ranking=tp,N=N,selected=mask.sum(),strictly_above=high.sum(),tied_at_cut=boundary.sum(),chosen_from_cut=days,tied_share_of_selected=days/mask.sum(),tie_neutral_capture=un/ex[0] if ex[0] else 'NA',lowest_possible_capture=l/ex[0] if ex[0] else 'NA',highest_possible_capture=u/ex[0] if ex[0] else 'NA',locked_capture=c[mask].sum()/N/ex[0] if ex[0] else 'NA',expected_mass=un,lowest_mass=l,highest_mass=u))
    if pnt[0]>0:
        for k,num,mu in [('R_capture',tot[:,1],pnt[1]),('D_capture',tot[:,2],pnt[2]),('R_minus_D_capture_pp',tot[:,1]-tot[:,2],pnt[1]-pnt[2])]:
            lo,hi=ci(100*num/tot[:,0]);rat.append(dict(pool='ALL_SIX',head='P+FSA',metric=k,point_pct=100*mu/pnt[0],lo95=lo,hi95=hi))
        for tn,tp in enumerate(('R','D')):ties.append(dict(pool='ALL_SIX',head='P+FSA',ranking=tp,tie_neutral_capture=agg_t[tn,0]/pnt[0],lowest_possible_capture=agg_t[tn,1]/pnt[0],highest_possible_capture=agg_t[tn,2]/pnt[0],locked_capture=pnt[1+tn]/pnt[0]))
    table('P68_CAPTURE_CI.csv',rat);table('P68_TIE_SENSITIVITY.csv',ties);table('AUX_PAIR_AUROC_CONTRASTS.csv',metrics)
    # Quadrature-free, exact tie-block uniform K sensitivity includes small inputs with all-equal scores.
    save('AUX_RECEIPT.json',dict(status='PASS',source=ref(R/'H0_SEAL.json'),main_untouched=ref(R/'PRIMARY_SIM5.csv'),roster_untouched=ref(R/'PRELOCK.json'),new_model_evaluations=0,elapsed_s=time.perf_counter()-tic))
if __name__=='__main__':main()
