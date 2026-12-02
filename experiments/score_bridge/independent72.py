"""Independent replay of original summary and readout bytes, diagnostic ranks and interventions."""
from core72 import *
import itertools
def ref32(X,wt):
    import torch
    model=torch.nn.Sequential(torch.nn.Linear(64,96),torch.nn.ReLU(),torch.nn.Linear(96,1)).eval()
    state=dict(zip(('0.weight','0.bias','2.weight','2.bias'),[torch.from_numpy(np.array(v,copy=True)) for v in wt]));model.load_state_dict(state)
    with torch.inference_mode():return model(torch.as_tensor(np.asarray(X,dtype='f4',order='C'))).numpy()[:,0].copy()
def calcgroups(z,ix,mask,y):
    arr=np.where(mask,z[ix],-np.inf);v=np.equal(arr,np.max(arr,axis=2)[:,:,None])&mask;den=np.sum(v,axis=2);ret=np.sum(v*y[ix],axis=2)*(840//den);return ret.astype('i4'),np.packbits(v,axis=2,bitorder='little')[:,:,0]
def math_ind():
    checks=0
    for lab in itertools.product((0,1),repeat=3):
        y=np.array(lab);v=np.array([3.,2.,1.]);e=np.array([3.,0.,1.]);lo=np.where(y,v-e,v+e);hi=np.where(y,v+e,v-e)
        for k in (1,2,3):
            sets=list(itertools.combinations(range(3),k))
            def val(s):return np.mean([np.mean(y[list(g)][s[list(g)]==max(s[list(g)])]) for g in sets])
            points=[val(np.array(j)) for j in itertools.product(*zip(v-e,v,v+e))];near(min(points),val(lo),'independent minimum');near(max(points),val(hi),'independent maximum');checks+=1
    return checks
def main():
    torchenv();tic=time.perf_counter();res={};mainrows=readcsv(R/'PRIMARY_SIM5.csv');pr=dict((r['pool']+'/'+r['head'],r) for r in readcsv(R/'P68_3.csv'));total=np.zeros(3);cm=math_ind()
    for po in POOLS:
        bind=parents(po)['splits'][po]['binding'];bb=npz(pin(bind));names=bb['questions'].astype(str);cids=bb['candidate_index'];q=bb['problem_id'].astype(str);y=bb['labels'].astype(bool);N=len(names);groups=[];rows=[]
        for name in names:
            rr=np.flatnonzero(q==name);rr=rr[np.argsort(cids[rr])];rows.append(rr);gen=random.Random(2024+8*1009+int(name)*1000003);k=min(8,len(rr));gs=[gen.sample(range(len(rr)),k) for j in range(50)];groups.append(np.pad(rr[np.asarray(gs)],((0,0),(0,8-k)),constant_values=-1))
        g=np.stack(groups);eq(g,bb['plan'],'independent R9 slots');ix=g.clip(min=0);mask=g>=0
        sealed=npz(R/f'SCORES/{po}.npz');qq=npz(R/f'QUESTION/{po}.npz');risk=npz(R/f'LISTS/{po}.npz');before=npz(R/f'PRERISK/{po}.npz');old=npz(par(po)/f'RAW/{po}.npz');regs={hd:[] for hd in HEADS};dd=[];original={};scoreerr=0.;pth=0.;erisk=0.;qer=0.
        for seed in SEEDS:
            pref=f'LEARNED/{seed}/';src=npz(pin(parents(po)['splits'][po]['summary']),*[pref+k for k in ('M','S','p','a','v_plus')]);M,S,p,a,v=[src[pref+k] for k in ('M','S','p','a','v_plus')]
            cal=npz(par(po)/f'NORMS/{seed}.npz');mean=cal['mean'];den=np.where(cal['sd']<1e-6,1.,cal['sd']);eq(den,cal['denom'],'original scale')
            s0=a*np.sqrt(p*(1.-p));D=p*v;Q=(S-s0)/den[32:];F=(np.concatenate((M,S),axis=1)-mean)/den;H=(np.concatenate((M,s0),axis=1)-mean)/den
            eq(D,before[f'{seed}/D'],'D independently reconstructed');eq(Q,before[f'{seed}/q'],'q independently reconstructed');dv=(D/(den[32:]*den[32:])).mean(1);dd.append(np.array([dv[r].mean() for r in rows]))
            for hd in HEADS:
                k=f'{seed}/{hd}/';wt=weights(po,seed,hd);F32=ref32(F,wt);H32=ref32(H,wt);eq(F32,sealed[k+'F'],'independent F32');eq(F32,old[f'{seed}/{hd}'],'parent F32');eq(H32,sealed[k+'H0'],'independent H32')
                W,b,A,d=tuple(t.astype(float) for t in wt);A=A.flatten()
                # Independently evaluate the score at the start, and the predeclared bounds by contractions.
                pre=F@W.T+b;sref=np.maximum(pre,0.)@A+d[0];e1=np.linalg.svd(W[:,32:],compute_uv=False)[0]*np.sqrt((A*A).sum())*np.sqrt(np.sum(Q*Q,axis=1));e2=np.abs(Q@W[:,32:].T)@np.abs(A);e=np.minimum(e1,e2)
                erisk=max(erisk,near(e,before[k+'radius'],'independent radius'));near(sref,before[k+'F_ideal'],'independent raw ideal')
                lower=np.where(y,sref-e,sref+e);upper=np.where(y,sref+e,sref-e);u1,_=calcgroups(lower,ix,mask,y);u2,_=calcgroups(upper,ix,mask,y);ru=(u2-u1).sum(1);eq(ru,risk[k+'riskunits'],'risk units');regs[hd].append(ru)
                de32=H.astype('f4').astype('d')-F.astype('f4').astype('d');a0=F.astype('f4').astype('d')@W.T+b
                step=de32@W.T;a1=a0+step;div=np.divide(np.maximum(a1,0)-np.maximum(a0,0),step,out=(a0>0).astype('d'),where=step!=0)
                delta=np.sum((div*A)*step,axis=1);refdelta=(np.maximum(a1,0.)-np.maximum(a0,0.))@A;pth=max(pth,near(delta,refdelta,'independent ReLU integration'))
                actualdelta=sealed[k+'H_roundref']-before[k+'F_roundref'];near(delta,actualdelta,'actual rounded input path')
                vf,bitF=calcgroups(F32,ix,mask,y);vh,bitH=calcgroups(H32,ix,mask,y);audit=npz(R/f'GROUP_DIAG/{po}/{seed}_{hd}.npz','F_winners_slot_mask','H0_winners_slot_mask','F_correct_units_840','H0_correct_units_840');eq(bitF,audit['F_winners_slot_mask'],'winner sets F');eq(bitH,audit['H0_winners_slot_mask'],'winner sets H');eq(vf,audit['F_correct_units_840'],'F units');eq(vh,audit['H0_correct_units_840'],'H units')
                for cond,val in [('F',vf.mean(1)/840),('H0',vh.mean(1)/840),('c',np.abs(vh-vf).mean(1)/840)]:
                    qer=max(qer,near(val,qq[k+cond],'independent group vector'));original.setdefault((hd,cond),[]).append(val)
        dv=np.mean(dd,axis=0);near(dv,risk['Dbar'],'independent distortion')
        for hd in HEADS:
            cvec=np.mean(original[hd,'c'],axis=0);v=np.sum(regs[hd],axis=0);caps=[]
            for typ,z in [('R',v),('D',dv)]:
                ranked=sorted(range(N),key=lambda j:(-z[j],int(names[j])))[:(N+4)//5];sel=set(ranked);m=np.array([j in sel for j in range(N)]);eq(m,risk[hd+'/'+typ+'_mask'],'preselected list '+typ);caps.append(np.mean(cvec*m))
                expect=J(R/'PRELOCK.json')['ordered_id_sha256'][po+'/'+hd+'/'+typ+'_mask'];eq(hashlib.sha256(('\n'.join(names[ranked])+'\n').encode()).hexdigest(),expect,'ordered list hash')
            target=pr[po+'/'+hd];near(caps,[float(target['R_captured_allq_mean']),float(target['D_captured_allq_mean'])],'captured movement');near(cvec.mean(),float(target['total_mean']),'total movement');total+=(*caps,cvec.mean())
        Fq=lambda h,k:np.mean(original[h,k],axis=0);Z=Fq('FSA','H0')-Fq('FSA','F');DH=Fq('FSA','H0')-Fq('P','H0');Ji=DH-(Fq('FSA','F')-Fq('P','F'));rr=[r for r in mainrows if r['pool']==po];dm=np.column_stack([{'Z4':DH,'Z5':Ji}.get(r['Z'],Z)*100 for r in rr]);rng=np.random.Generator(np.random.PCG64(BOOT[po]));boot=[];prior=npz(par(po)/f'BOOTSTRAP/{po}.npz','question_indices')['question_indices']
        for j in range(0,10000,50):
            ii=rng.integers(N,size=(50,N),dtype=np.int64);eq(ii,prior[j:j+50],'independent bootstrap');boot.append(dm[ii].mean(1))
        lo,hi=np.quantile(np.vstack(boot),[.0025,.9975],axis=0);err=max(max(abs(u-float(r[k])) for u,k in [(dm[:,j].mean(),'point'),(lo[j],'sim_lo'),(hi[j],'sim_hi')]) for j,r in enumerate(rr));ck(err<1e-9,'independent endpoints')
        res[po]=dict(streams_each=6,H0_score_bitwise=True,F_score_bitwise=True,every_R9_slot_and_winner_set=True,all_ordered_lists=True,all_bootstrap_indices=True,question_error=qer,primary_effect_interval_max_pp=err,radius_max_error=erisk,path_check_max_error=pth);log('INDEPENDENT',po)
    ov=pr['ALL_SIX/P+FSA'];ce=0. if total[2]==0 else near(total[:2]/total[2],[float(ov['R_capture']),float(ov['D_capture'])],'overall capture')
    save('INDEPENDENT.json',dict(status='PASS',time=ts(),pools=res,independent_box_checks=cm,primary=5,prediction_cells=6,total_capture_error=ce,elapsed_s=time.perf_counter()-tic,scope='从原始候选摘要/封存头独立复算全部 F/H0、槽位、并列集合、五项区间、六组定位与数学检查；未训练。'))
if __name__=='__main__':main()
