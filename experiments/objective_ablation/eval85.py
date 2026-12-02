from ablcore import *
from common85 import *

def receipt(domain,s,arm):
    return J((par(domain)/f'FIT/{s}/{OLD[arm]}' if arm in OLD else R/f'FIT/{domain}/{s}/{arm}')/'RECEIPT.json')
def epoch(domain,s,arm,e):
    return (par(domain)/f'FIT/{s}/{OLD[arm]}' if arm in OLD else R/f'FIT/{domain}/{s}/{arm}')/f'e{e:02}.npz'
def main():
    torchenv();tic=time.perf_counter();chkcode();fits=J(R/'FITS_DONE.json');eq(fits['updates'],70380,'updates');bag=defaultdict(list)
    # Commit the weights and executable scoring path before creating any new target stream.
    files={n:ref(R/n) for n in ['PRELOCK.json','G0.json','FITS_DONE.json','ablcore.py','base85.py','eval85.py','common85.py','ind85.py']}
    sel={f'{ds}/{s}/{arm}':ref(select(ds,s,arm)) for ds in ('gsm8k','math') for s in SEEDS for arm in ARMS}
    seal=dict(files=files,selected=sel,main='K8',new_heads=18,reused_heads=18)
    if (R/'SELECTED_SEAL.json').exists():eq(J(R/'SELECTED_SEAL.json'),seal,'same seal')
    else:save('SELECTED_SEAL.json',seal)
    for p in POOLS:
        d=data(p);y=d['y'];g=d['groups'];eq(g,regen(d['names'],d['rows']),'slots');qz=dict(question_ids=d['names']);raw={};v={};primary=[];parentdraw=npz(par(p)/f'BOOTSTRAP/{p}.npz','question_indices')['question_indices'];old=npz(par(p)/f'RAW/{p}.npz');bud={};outsource=[]
        for arm in ARMS:
            for s in SEEDS:
                z=score32(X(p,s),list(npz(select(dom(p),s,arm),*RHO).values()));key=f'{arm}/{s}';raw[key]=z
                if arm in OLD:eq(z,old[f'{s}/{OLD[arm]}'],'parent scores')
                b=groupscore(z,y,g)[0].mean(1);pv=pairvec(z,y,d['rows']);u=area(z,y);r=dict(pool=p,arm=arm,source=s,selected_epoch=receipt(dom(p),s,arm)['selected_epoch'],Best=b.mean()*100,Pair=pv.mean()*100,AUROC=u*100,head_params=6337,readout_params=469473)
                outsource.append(r);qz[key+'/Pair']=pv
                for k in KS:
                    aa=groupscore(z,y,choices(k,d))[0].mean(1);bb=all_uniform(z,y,d,k if k!='16' else 'All');bud[arm,s,k,'A']=aa;bud[arm,s,k,'B']=bb
                    qz[key+'/A/'+k]=aa;qz[key+'/B/'+k]=bb
                    if k in ('All','16'):near(aa,bb,'all endpoints')
        bag['PER_SOURCE']+=outsource
        for arm in ARMS:
            mm=[r for r in outsource if r['arm']==arm];bag['ABLATION_MAIN'].append(dict(pool=p,arm=arm,sources='42/123/456',**{m:np.mean([r[m] for r in mm]) for m in ('Best','Pair','AUROC')},head_params=6337,readout_params=469473))
        aux=defaultdict(list)
        for k in KS:
            a,b,info=oracle(d,k);bag['GROUP_COVERAGE']+=cover(p,k,d,info)
            vote=old['vote'+('All' if k=='16' else k)];qsc=y[vote].mean(axis=1) if vote.ndim==2 else y[vote]
            for sc,mask in populations(p,d,k):
                bag['SC_REFERENCE'].append(dict(pool=p,k=k,scope=sc,questions=int(mask.sum()),Best=100*qsc[mask].mean()))
                for form,orc in [('A',a),('B',b)]:
                    vs={arm:np.mean([bud[arm,s,k,form] for s in SEEDS],axis=0) for arm in ARMS}
                    for arm,vec in vs.items():
                        r=dict(pool=p,arm=arm,form=form,k=k,scope=sc,questions=int(mask.sum()),Best=100*vec[mask].mean(),Oracle=100*orc[mask].mean(),selection_loss=100*(orc[mask]-vec[mask]).mean())
                        bag['BUDGET_ABSOLUTES'].append(r)
                        if arm in ('K2','K4','K8','KAll'):bag['TRAIN_EVAL_K_MATRIX'].append(r.copy())
                        if k=='1':near(orc,vec,'@1')
                        for refarm in ('K8','K2'):
                            if arm!=refarm:aux[sc].append((dict(scope=sc,form=form,k=k,left=arm,right=refarm), (vec-vs[refarm])[mask]))
                    if (sc,form,k)==('all','A','8'):
                        primary=[(dict(left='K8',right=arm),vs['K8']-vs[arm]) for arm in NEW]
        for sc,items in aux.items():
            out,_=statsrows(p,items,10000,1,parentdraw if sc=='all' else None);bag['AUX_BUDGET_EFFECTS']+=out
        main,h=statsrows(p,primary,10000,9,parentdraw,True);bag['PRIMARY_SIM9']+=main
        save('BOOT/'+p+'.json',dict(source=ref(par(p)/f'BOOTSTRAP/{p}.npz'),seed=BOOT[p],reps=10000,hash=h));pack('RAW/'+p+'.npz',question=d['q'],candidate=d['cid'],labels=y,groups=g,**raw);pack('QUESTION/'+p+'.npz',**qz)
    for ds in ('gsm8k','math'):
        for split in ('train','val'):
            p=ds+'_'+split;d=data(p)
            for s in SEEDS:
                x=X(p,s)
                for arm in ARMS:
                    for label,e in [('selected',receipt(ds,s,arm)['selected_epoch']),('last',20)]:
                        ew=npz(epoch(ds,s,arm,e));z=score32(x,[ew[key] for key in RHO]);unif=all_uniform(z,d['y'],d,'8');off=groupscore(z,d['y'],d['groups'])[0].mean()*100 if split=='val' else 'NA';gn=ew.get('batch_grad',ew.get('batch_grad_before_clip'))
                        r=dict(domain=ds,split=split,source=s,arm=arm,state=label,epoch=e,official_DEV_Best=off,uniform_Best8=100*unif.mean(),score_sd=z.std(),score_min=z.min(),score_max=z.max(),preclip_norm_mean=np.mean(gn) if gn is not None else 'NA',mean_class_max_gap=np.mean([z[ix][d['y'][ix]].max()-z[ix][~d['y'][ix]].max() for ix in d['rows']]))
                        for metric in ('K2','K4','K8','KAll','AllPos'):r['loss_'+metric]=common_l(z,d,metric).mean()
                        bag['TRAIN_DEV_DIAGNOSTICS'].append(r)
            if split=='train':
                hist=Counter((len(ix),int(d['y'][ix].sum())) for ix in d['rows'])
                for (n,pos),number in sorted(hist.items()):
                    neg=n-pos
                    for arm in ARMS:
                        k=kk(arm,n);W=matrix(pos,neg,k,arm=='AllPos');wp=W.sum(1);wn=W.sum(0);bag['RANK_WEIGHT_DIAGNOSTICS'].append(dict(domain=ds,n=n,positive=pos,negative=neg,questions=number,arm=arm,actual_k=k,mixed_subsets=B(n,k)-B(pos,k)-B(neg,k),max_pair_weight=W[0,0],pos_top=wp[0],neg_top=wn[0],pair_HHI=np.square(W).sum(),pos_HHI=np.square(wp).sum(),neg_HHI=np.square(wn).sum(),effective_pairs=1/np.square(W).sum(),effective_pos=1/np.square(wp).sum(),effective_neg=1/np.square(wn).sum(),pos_supported=np.count_nonzero(wp),neg_supported=np.count_nonzero(wn),positive_pairs=np.count_nonzero(W)))
    for ds in ('gsm8k','math'):
        for path in sorted(par(ds).glob('PRIMARY_SIM*.csv')):
            for row in readcsv(path):bag['PARENT_INTERVALS'].append(dict(original_family=path.name,domain=ds,origin=str(path),**row))
    appendtables(bag);save('EVALUATION_DONE.json',dict(status='PASS',elapsed_s=time.perf_counter()-tic,time=ts(),new_target_streams=27,old_streams=27));log('evaluation pass')
if __name__=='__main__':main()
