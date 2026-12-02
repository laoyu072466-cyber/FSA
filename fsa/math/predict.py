from common import *
from metrics import ballots
def main():
    setup();check(not (ROOT/'PREDICTIONS_SEALED.json').exists(),'scores already sealed');verify_lock('TRAIN_CODE_LOCK.json');A=assets();fits=js(ROOT/'ALL_FITS.json')['selected'];check(len(fits)==15,'all fits')
    files=['common.py','criteria.py','metrics.py','predict.py','evaluate.py','independent.py','aux_audit.py','g0_real.py','train.py','TASK_v63.md','PRELOCK.json','ASSETS.json','ALL_FITS.json','G0_GATE.json','TRAIN_CODE_LOCK.json']+[f'GROUPS/{p}.npz' for p in SPLITS[1:]]+[f'NORMS/{s}.npz' for s in SEEDS]+[f'SELECTED/{s}_{a}.npz' for s in SEEDS for a in ARMS]
    for p in SPLITS:pin(A['splits'][p]['summary']);pin(A['splits'][p]['binding']);pin(A['splits'][p]['canonical']);pin(A['splits'][p]['group'])
    for f in fits:pin(f['selected'])
    seal_names('EVAL_CODE_WEIGHTS_LOCK.json',files);verify_lock('EVAL_CODE_WEIGHTS_LOCK.json');start=clock();tic=time.perf_counter();rout=[]
    for pool in POOLS:
        d=Data(pool,False);zout=dict(question=d.q,candidate_id=d.cid,questions=d.names);g=readz(ROOT/f'GROUPS/{pool}.npz')
        parent=next(r for r in js(SCCR/'G1_G2/TARGET_SEAL.json')['raw'] if r['pool']==pool);par=readz(pin(parent['file']),'answer_codes','choice','candidate_question','candidate_index','r9_members');codes=par['answer_codes']
        check(np.array_equal(par['candidate_index'],d.cid) and np.array_equal(par['candidate_question'],d.q) and np.array_equal(par['r9_members'],g['official8'].reshape(-1,8)),'original raw vote binding')
        for k in (1,2,4,8):zout[f'vote{k}']=ballots(codes,d.cid,g[f'K{k}']).astype('i4')
        check(np.array_equal(zout['vote8'].ravel(),par['choice']),'official K8 vote exactly unchanged');zout['voteAll']=ballots(codes,d.cid,d.full).astype('i4')
        for s in SEEDS:
            x=X(pool,s)
            for arm in ARMS:
                sc=score(x,fromfile(ROOT/f'SELECTED/{s}_{arm}.npz'));check(len(sc)==len(d.q) and np.isfinite(sc).all(),'valid logits');zout[f'{s}/{arm}']=sc
        rout.append(ref(pack(f'RAW/{pool}.npz',**zout)));log('SEALED_RAW',pool)
    save('PREDICTIONS_SEALED.json',dict(status='ALL_PREDICTIONS_LOCKED',start=start,end=clock(),elapsed=time.perf_counter()-tic,raw=rout,lock=ref(ROOT/'EVAL_CODE_WEIGHTS_LOCK.json'),streams=15,majority=1))
if __name__=='__main__':main()
