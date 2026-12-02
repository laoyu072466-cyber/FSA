from core72 import *
import shutil
def prelock():
    ck(J(R/'G0.json')['status']=='PASS','G0');ck(not (R/'PRELOCK.json').exists() and not (R/'SCORES').exists(),'pre-disclosure')
    files=[p for p in R.glob('*.py') if p.name not in ('report72.py','release72.py')]+[R/'TASK_v72.md',R/'ASSETS.json',R/'LINEAGE.csv',R/'G0.json',R/'G0_MATH.json']
    save('CODE_LOCK.json',dict(time=ts(),files={p.name:sha(p) for p in sorted(files)}))
    forecast=dict(numeric_limit_seconds=1800,additional_disk_limit_bytes=2**30,forecast_numeric_s=1050,forecast_directory_and_temporary_bytes=640*2**20,free_disk_bytes=shutil.disk_usage(R).free,processes=1,threads_each=1,fp32_H0_scores=216240,fp32_F_scores=216240,original_R9_group_observations=118250*6,estimate_scope='一次 CPU 读出、数值和独立复算并顺序执行，输入大压缩档按字段读取；输出保留逐候选、逐组诊断，无逐对大矩阵。')
    ck(forecast['free_disk_bytes']>forecast['forecast_directory_and_temporary_bytes'],'disk')
    save('PLAN.json',dict(method='64→96→ReLU→1; μ preserved; F calibration; P/FSA; no fit',time=ts(),primary=['Z1 GSM H0-FSA minus F-FSA','Z2 SVAMP H0-FSA minus F-FSA','Z3 MATH H0-FSA minus F-FSA','Z4 SVAMP H0-FSA minus H0-P','Z5 SVAMP (H0-FSA minus H0-P) minus (F-FSA minus F-P)'],thresholds=['lower > -1 pp','lower > -1 pp','lower > -1 pp','lower > +1 pp','both endpoints within closed [-1,+1] pp'],alpha=.025,percentiles=[.0025,.9975],reps=10000,seeds=BOOT,aux='per-question paired .025/.975, simultaneous only for five main contrasts',radius='min of spectral norm and sum of absolute hidden directional contributions; primary box at FP64 normalized original summaries; separately validate FP64 on rounded inputs and actual parent FP32',top_rule='highest ceil(.2*N); exact R9 risk ranking integer units 1/(3*50*840), Dbar candidate-mean of mean(D/c^2); exact ties sorted ascending numeric original ID',capture='mean over all questions of abs movement times frozen list indicator divided by all-question mean; sum six means before overall division; conditional selected mean also reported',saturation='report modal/tied-at-cut fraction, number of distinct R, raw maximum share, equality to full mixed-group width; no scientific credit from arbitrary ID ties or universal full-mixed saturation',representative='FP32 top and strongest opposite label; ties: smallest actual candidate ID for path diagnostics only; pure groups excluded from cross-label margins; all ties retained for official outcomes',U='original FP64 scores from ideal summary; strict uniform ranking only on untied questions; fixed groups with a unique leader, pure groups exact; tied mixed R9 groups use conservative [0,1]. Paired widths on common support.',resource=forecast))
def main():
    prelock();tic=time.perf_counter();roster=[];art=[];dis=[];identity={}
    for p in POOLS:
        d=data(p);y=d['y'];g=d['groups'];n=len(d['names']);packet={};qpack={};dr=[];rr={h:[] for h in HEADS};mixed=(y[g.clip(min=0)]&(g>=0)).any(-1)&((~y[g.clip(min=0)])&(g>=0)).any(-1)
        for s in SEEDS:
            f,h,q,D,c=inp(p,s);fr=f.astype('f4').astype('d');hr=h.astype('f4').astype('d');qr=fr[:,32:]-hr[:,32:];key=str(s)+'/';packet[key+'q']=q;packet[key+'D']=D;packet[key+'q_rounded']=qr
            dbar=np.array([(D[r]/(c[32:]**2)).mean() for r in d['rows']]);dr.append(dbar);qpack[key+'Dbar']=dbar
            for hd in HEADS:
                k=f'{s}/{hd}/';w=weights(p,s,hd);sref=score64(f,w);e=radius(q,w);sr=score64(fr,w);er=radius(qr,w);lo,hi=sides(sref,e,y)
                down=units(lo,y,g);up=units(hi,y,g);v=(up-down).sum(1);ck(np.all(v>=0),'risk width');rr[hd].append(v);qpack[k+'riskunits']=v
                packet.update({k+'F_ideal':sref,k+'radius':e,k+'F_roundref':sr,k+'radius_roundref':er})
        Dmean=np.mean(dr,axis=0);qpack['Dbar']=Dmean;qpack['mixed']=mixed.mean(1)
        for hd in HEADS:
            rank=np.asarray(rr[hd]).sum(0);risk=rank/(3*50*840);qpack[hd+'/R']=risk;kr=topidx(d['names'],rank);kd=topidx(d['names'],Dmean)
            for typ,ii,metric in [('R',kr,rank),('D',kd,Dmean)]:
                key=hd+'/'+typ+'_mask';mask=np.zeros(n,bool);mask[ii]=True;qpack[key]=mask
                ids=d['names'][ii].tolist();identity[p+'/'+key]=hashlib.sha256(('\n'.join(ids)+'\n').encode()).hexdigest()
                for j,i in enumerate(ii):roster.append(dict(pool=p,head=hd,list=typ,rank=j+1,question_id=d['names'][i],risk=risk[i],Dbar=Dmean[i]))
                _,cnt=np.unique(metric,return_counts=True);cut=metric[ii[-1]]
                dis.append(dict(pool=p,head=hd,list=typ,N=n,selected=len(ii),unique_values=len(cnt),modal_count=cnt.max(),modal_fraction=cnt.max()/n,boundary_value=(cut/(3*50*840) if typ=='R' else cut),boundary_tied=(metric==cut).sum(),boundary_fraction=np.mean(metric==cut),selected_from_boundary=((metric[ii])==cut).sum(),fraction_at_observed_max=np.mean(metric==metric.max()),fraction_full_mixed_width=np.mean(rank==mixed.sum(1)*840*3) if typ=='R' else 'NA',fraction_R_equal_one=np.mean(risk==1) if typ=='R' else 'NA'))
        art+=[ref(pack(f'PRERISK/{p}.npz',**packet)),ref(pack(f'LISTS/{p}.npz',questions=d['names'],**qpack))]
    table('RISK_LISTS.csv',roster);table('RISK_DISCRIMINATION.csv',dis);art.extend(ref(R/n) for n in ('CODE_LOCK.json','PLAN.json','RISK_LISTS.csv','RISK_DISCRIMINATION.csv','LINEAGE.csv','ASSETS.json'))
    save('PRELOCK.json',dict(status='SEALED_BEFORE_H0',time=ts(),files=art,ordered_id_sha256=identity,obs_target_H0=0,elapsed_s=time.perf_counter()-tic))
if __name__=='__main__':main()
