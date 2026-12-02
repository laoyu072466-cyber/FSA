from core72 import *
def main():
    torchenv();tic=time.perf_counter();pr=J(R/'PRELOCK.json');ck(pr['status']=='SEALED_BEFORE_H0' and not (R/'H0_SEAL.json').exists(),'premature or duplicate H0')
    for r in pr['files']:pin(r)
    for n,h in J(R/'CODE_LOCK.json')['files'].items():ck(sha(R/n)==h,'code lock')
    notes=[];outputs=[];total=0
    for p in POOLS:
        d=data(p);original=npz(par(p)/f'RAW/{p}.npz');src=npz(R/f'PRERISK/{p}.npz');raw={};dg={}
        for s in SEEDS:
            f,h,q,D,c=inp(p,s);fr=f.astype('f4').astype('d');hr=h.astype('f4').astype('d');qr=fr[:,32:]-hr[:,32:];eq(qr,src[f'{s}/q_rounded'],'rounded displacement')
            for hd in HEADS:
                k=f'{s}/{hd}/';w=weights(p,s,hd);a=score32(f,w);b=score32(h,w);eq(a,original[f'{s}/{hd}'],'F original bitwise');ck(np.isfinite(b).all(),'H finite')
                du,gg,er=path64(f,h,q,w);du2,gg2,er2=path64(fr,hr,qr,w);sref=src[k+'F_ideal'];sround=src[k+'F_roundref'];hi=score64(h,w);hrf=score64(hr,w);eq(score64(f,w),sref,'risk origin');eq(score64(fr,w),sround,'rounded origin')
                ei=src[k+'radius'];ef=src[k+'radius_roundref'];err1=np.maximum(abs(du)-ei,0);err2=np.maximum(abs(du2)-ef,0);near(err1,0,'ideal radius');near(err2,0,'rounded reference radius')
                raw.update({k+'F':a,k+'H0':b,k+'H_ideal':hi,k+'H_roundref':hrf});dg[k+'g_rounded']=gg2
                notes.append(dict(pool=p,seed=s,head=hd,candidates=len(a),F_sha=ah(a),H0_sha=ah(b),weight_sha=sha(par(p)/f'SELECTED/{s}_{hd}.npz'),F_fp32_vs_roundedref=float(abs(a-sround).max()),H_fp32_vs_roundedref=float(abs(b-hrf).max()),ideal_path_error=er,rounded_input_path_error=er2,ideal_radius_violation_max=float(err1.max()),roundedref_radius_violation_max=float(err2.max()),actual_FP32_outside_ideal_interval=int(np.sum(np.abs(b.astype('d')-sref)>ei)),max_FP32_excess_ideal_radius=float(np.maximum(np.abs(b.astype('d')-sref)-ei,0).max()),max_q_rounding=float(abs(qr-q).max()),actual_F_to_H_absmean=float(np.mean(abs(b.astype('d')-a))),actual_F_to_H_meanshift=float(np.mean(b.astype('d')-a)),radius_mean=float(ei.mean())))
                total+=len(b)
        outputs.append(ref(pack(f'SCORES/{p}.npz',questions=d['names'],question=d['q'],candidate_id=d['cid'],label=d['y'],n=d['n'],groups=d['groups'].astype('i4'),**raw)))
        outputs.append(ref(pack(f'GRADIENT/{p}.npz',**dg)));log('G1',p)
    ck(total==216240,'18 target H0 streams');table('SCORE_AUDIT.csv',notes);save('H0_SEAL.json',dict(status='ALL_TARGETS_SEALED',time=ts(),n_streams=len(notes),H0_candidate_scores=total,F_candidate_scores=total,new_fits=0,prelock=ref(R/'PRELOCK.json'),files=outputs,elapsed_s=time.perf_counter()-tic))
if __name__=='__main__':main()
