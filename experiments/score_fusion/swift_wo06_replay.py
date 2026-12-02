"""Replay the already-published SWIFT L21 fixed-alpha archive. Run on the original AutoDL project."""
import csv,hashlib,json,sys,time
from collections import defaultdict
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
EX=ROOT.parent
W=EX.parent.parent/'SGLDSV_REDO'
OLD=W/'analysis/sc_fusion_7b'
OUT=ROOT/'LEGACY/SWIFT_WO06'
POOLS={'gsm8k':'GSM8K_FIXED','svamp':'SVAMP_OOD','math':'MATH_FIXED'}
SEEDS=(42,123,456)
KS=('2','4','8','All')
FIELDS=('best_at_2','best_at_4','best_at_8','best_at_full')
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_text())
def csvs(p):
    with p.open() as f:return list(csv.DictReader(f))
def table(p,rows):
    with p.open('w',newline='') as f:
        writer=csv.DictWriter(f,rows[0].keys(),lineterminator='\n');writer.writeheader();writer.writerows(rows)
def assert_close(x,y):
    err=float(np.max(abs(np.asarray(x)-np.asarray(y))));assert err<1e-12,err
    return err
def normalized(v,mask):
    lo=np.where(mask,v,np.inf).min(-1,keepdims=True);hi=np.where(mask,v,-np.inf).max(-1,keepdims=True)
    return np.divide(v-lo,hi-lo,out=np.zeros_like(v,dtype='d'),where=(hi>lo)&mask)
def replay_group(scores,y,answers,g,a):
    ix=g.clip(min=0);ok=g>=0;v=scores[ix];keys=answers[ix];counts=np.zeros(g.shape,dtype='int16')
    for j in range(g.shape[-1]):counts+=(keys==keys[...,j,None])&ok[...,j,None]
    shares=counts/ok.sum(-1,keepdims=True)
    def q(score):
        win=ok&(score==np.where(ok,score,-np.inf).max(-1,keepdims=True));return ((y[ix]&win).sum(-1)/win.sum(-1)).mean(1)
    return q(v),q(a*normalized(v,ok)+(1-a)*normalized(shares,ok))
def make_groups(met,plan,ordered):
    result={}
    for k in KS:
        width=int(k) if k!='All' else max(map(len,ordered));out=np.full((len(ordered),1 if k=='All' else 50,width),-1,'i4')
        for i,(nm,rr) in enumerate(zip(met['questions'],ordered)):
            historical=plan[str(nm)];assert historical['candidate_count']==len(rr)
            assert np.array_equal(met['candidate_id'][rr],np.array(historical['candidate_indices']).astype('i8'))
            sets=[list(range(len(rr)))] if k=='All' else historical['subsets'][k]
            assert len(sets)==out.shape[1]
            for j,sub in enumerate(sets):out[i,j,:len(sub)]=rr[sub]
        result[k]=out
    np.testing.assert_array_equal(result['8'],met['groups'])
    return result
def main():
    start=time.perf_counter();OUT.mkdir(parents=True,exist_ok=True);source=read(OLD/'sc_fusion_results.json');assert source['status']=='PASS' and source['alpha']==.5
    sf=W/'analysis/frozen_subsets.json';assert sha(sf)==source['frozen_subsets_sha256']
    frozen=read(sf)['datasets'];meta=read(OLD/'per_problem_index.json');assert tuple(meta['metrics'])==FIELDS
    per=csvs(OLD/'per_run_best_metrics.csv');ss=csvs(OLD/'fusion_summary.csv');compar=csvs(ROOT/'FUSION_MAIN.csv');dev=csvs(ROOT/'SC_SELECTED_ALPHA.csv');assert all(r['method'] not in ('SW21__QM','SW28__QM') for r in dev)
    hist={path:dig for dig,path in [line.split(None,1) for line in (W/'manifests/wo06_sha256.txt').read_text().splitlines() if line.strip()]};assert sha(OLD/'sc_fusion_results.json')==hist[str(OLD/'sc_fusion_results.json')]
    config=W/'vfrm/wo06_config.py';assert 'FUSION_ALPHA = 0.5' in config.read_text()
    inputs=[config,W/'vfrm/sc_fusion_7b.py',W/'vfrm/sc_grouping.py',W/'manifests/wo06_sha256.txt',W/'manifests/wo06_score_input_lock.json',sf]+[OLD/n for n in ['fusion_summary.csv','per_run_best_metrics.csv','per_problem_index.json','per_problem_metrics.npz','sc_fusion_results.json']]
    assert sha(W/'manifests/wo06_score_input_lock.json')==source['input_lock_sha256']
    flat=[];summary=[];scope=[];run_count=0;qcount=0;maxerr=0.;subset_total=0
    with np.load(OLD/'per_problem_metrics.npz',allow_pickle=False) as matrix:
        for ds,p in POOLS.items():
            bfile=ROOT/f'GROUPS/{p}.npz';inputs.append(bfile)
            with np.load(bfile) as fp:b={k:fp[k] for k in fp.files}
            ids={(str(q),int(c)):i for i,(q,c) in enumerate(zip(b['question'],b['candidate_id']))};assert len(ids)==len(b['labels'])
            byq=defaultdict(list)
            for i,q in enumerate(b['question']):byq[str(q)].append(i)
            rr=[np.array(sorted(byq[str(q)],key=lambda j:b['candidate_id'][j])) for q in b['questions']]
            plan={str(v['problem_id']):v for v in frozen[ds]['problems']};groups=make_groups(b,plan,rr);subset_total+=groups['8'].shape[0]*groups['8'].shape[1]
            for k in ('2','4','8'):
                gg=groups[k];pref=b['groups'][:,:,:int(k)];ordered_match=(gg==pref).all(2)
                scope.append(dict(pool=p,k=k,historical_groups=ordered_match.size,ordered_group_matches_to_v85_prefix=ordered_match.sum(),all_groups_and_order_match=bool(ordered_match.all())))
            oldids=list(map(str,meta['datasets'][ds]['problem_ids']));assert set(oldids)==set(map(str,b['questions']))
            imap={q:i for i,q in enumerate(oldids)};order=[imap[str(q)] for q in b['questions']]
            bag=defaultdict(list);arc=dict(questions=b['questions'])
            with np.load(EX/f'P4-EXT-01/FROZEN_SCORES/{p}.npz') as vs:
                for seed in SEEDS:
                    f=W/f'scores/7b/{ds}/{ds}_test__swift_l21__seed_{seed}.jsonl';inputs.append(f);scores=np.full(len(b['labels']),np.nan)
                    with f.open() as h:
                        head=json.loads(next(h))['__metadata__'];assert head['backbone']=='Qwen2.5-Math-7B' and head['dataset_family_head']==('math' if ds=='math' else 'gsm8k');cp=Path(head['source_path']);assert sha(cp)==head['checkpoint_sha256'];inputs.append(cp)
                        for l in h:
                            v=json.loads(l);i=ids[str(v['problem_id']),int(v['candidate_index'])];assert not np.isfinite(scores[i]);scores[i]=float(v['score'])
                    assert np.isfinite(scores).all();np.testing.assert_array_equal(scores,vs[f'SW21__QM/{seed}'])
                    for k,field in zip(KS,FIELDS):
                        nat,fu=replay_group(scores,b['labels'].astype(bool),b['answer_code'],groups[k],source['alpha'])
                        for m,vec in [('swift_l21',nat),('swift_l21+sc',fu)]:
                            rec=next(r for r in per if (r['dataset'],r['method'],r['seed'])==(ds,m,str(seed)));maxerr=max(maxerr,assert_close(vec.mean(),float(rec[field])))
                            arc[f'{m}/{seed}/{k}']=vec;bag[m,k].append(vec);run_count+=1
                            flat.append(dict(pool=p,method=m,source=seed,budget=k,Best_pct=vec.mean()*100,origin='WO06 original subsets',alpha=.5 if m.endswith('+sc') else 'NA'))
            for m in ('swift_l21','swift_l21+sc'):
                source_key=next(k['npz_key'] for k in meta['records'] if k['dataset']==ds and k['method']==m)
                for j,(k,field) in enumerate(zip(KS,FIELDS)):
                    v=np.mean(bag[m,k],axis=0);maxerr=max(maxerr,assert_close(v,matrix[source_key][order,j]));ref=next(row for row in ss if (row['dataset'],row['method'])==(ds,m));maxerr=max(maxerr,assert_close(v.mean(),float(ref[field+'_mean'])));qcount+=1
                    arc[f'{m}/equal/{k}']=v
            np.savez_compressed(OUT/(p+'.npz'),**arc)
            def vget(m):
                return next(v for v in compar if v['method']==m and v['pool']==p)
            q=float(arc['swift_l21+sc/equal/8'].mean()*100);native=float(vget('SW21__QM')['native_Best']);fsa=float(vget('FSA96')['fused_Best']);assert vget('SW21__QM')['fused_Best']==vget('SW28__QM')['fused_Best']=='NA'
            summary.append(dict(pool=p,questions=len(rr),SWIFT_L21_native_Best8=native,SWIFT_L28_native_Best8=float(vget('SW28__QM')['native_Best']),SWIFT_L21_WO06_fixed_alpha0_5_Best8=q,WO06_gain_over_SWIFT_L21_native_pp=q-native,FSA96_native_Best8=float(vget('FSA96')['native_Best']),FSA96_v85_DEV_alpha_Best8=fsa,FSA96_v85_alpha=vget('FSA96')['alpha'],SWIFT_L21_v85_DEV_selected_Best8='NA',SWIFT_L28_v85_DEV_selected_Best8='NA'))
    table(OUT/'SWIFT_BEST8.csv',summary);table(OUT/'PER_SOURCE_BUDGETS.csv',flat);table(OUT/'GROUP_IDENTITY.csv',scope)
    result=dict(status='PASS',alpha=.5,source_fit='WO06 global constant',hashes=[dict(path=str(p),sha256=sha(p)) for p in dict.fromkeys(inputs)],source_metric_checks=run_count,historical_source_averaged_question_vectors=qcount,max_error_proportion=maxerr,verified_ordered_Best8_groups=subset_total,model_forwards=0,fits=0,elapsed_seconds=time.perf_counter()-start)
    (OUT/'REPLAY.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print('replayed',run_count,qcount,maxerr,subset_total)
if __name__=='__main__':main()
