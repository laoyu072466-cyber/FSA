"""Seal all twelve chosen models and evaluation code, then compare narrow raw order and ties."""
from cap_model import *
def main():
    setup();verify_lock('CODE_LOCK.json');fits=js(ROOT/'ALL_FITS.json')['conditions']
    check(js(ROOT/'TRAIN_DEV_DONE.json')['status']=='PASS' and len(fits)==12,'ready for scoring')
    edge=[]
    for r in fits:
        par=pin(r['selected']);pin(r['order']);pin(r['initial']);edge.append(ref(par))
    entries=[ref(ROOT/'CODE_LOCK.json'),ref(ROOT/'PRELOCK.json'),ref(ROOT/'ALL_FITS.json'),ref(ROOT/'ASSETS.json'),*edge]
    entries += [ref(ROOT/f'NORMS/{s}.npz') for s in SEEDS]
    save('TARGET_SEAL.json',dict(status='WEIGHTS_AND_EVAL_LOCKED',at=clock(),conditions=CONDS,contrasts=EFFECTS,primary_family=8,locked=entries))
    records=[];narrow_audit=[]
    for pool in POOLS:
        d=Data(pool,False);old=readz(PARENT/f'RAW/{pool}.npz');g=readz(PARENT/f'GROUPS/{pool}.npz')
        check(np.array_equal(d.q,old['question']) and np.array_equal(d.cid,old['candidate_id']) and np.array_equal(d.names,old['questions']) and np.array_equal(g['official8'],d.g),'target identity')
        out=dict(question=d.q,candidate_id=d.cid,questions=d.names)
        out.update({k:old[k] for k in ('vote1','vote2','vote4','vote8','voteAll')})
        for src in SEEDS:
            x=X(pool,src)
            for c in CONDS:
                z=score(x,fromfile(selected_path(src,c)));check(np.isfinite(z).all(),'finite targets');out[f'{src}/{c}']=z
                if width(c)==96:
                    refscore=old[f'{src}/{parent_arm(c)}'];diff=float(np.max(np.abs(z.astype('d')-refscore)))
                    ordering=0;ties=0;total_ties=0
                    for ix in d.rows:
                        a=z[ix];b=refscore[ix];i,j=np.triu_indices(len(ix),1)
                        signs=lambda v:(v[i]>v[j]).astype('i1')-(v[i]<v[j]).astype('i1')
                        sa,sb=signs(a),signs(b);ordering+=int((sa!=sb).sum());ties+=int(((sa==0)!=(sb==0)).sum());total_ties+=int((sb==0).sum())
                    tops=lambda v:(v[d.g]==v[d.g].max(-1,keepdims=True))
                    top_changed=int((tops(z)!=tops(refscore)).any(-1).sum())
                    record=dict(pool=pool,source=src,condition=c,max_abs_score=diff,changed_strict_or_tie=ordering,changed_ties=ties,parent_tied_candidate_pairs=total_ties,changed_R9_top_sets=top_changed,bitwise=bool(np.array_equal(z,refscore)))
                    narrow_audit.append(record);save('NARROW_TARGET_REPLAY.json',dict(records=narrow_audit))
                    check(ordering==0 and top_changed==0 and np.allclose(z,refscore,atol=2e-5,rtol=2e-5),'narrow ranking/tie/score discrepancy; pause '+str(record))
        records.append(ref(pack(f'RAW/{pool}.npz',**out)))
    save('PREDICTIONS_SEALED.json',dict(status='ALL_PREDICTIONS_LOCKED',total=24,new=12,narrow=12,raw=records,end=clock()))
    log('PREDICTIONS_SEALED')
if __name__=='__main__':main()
