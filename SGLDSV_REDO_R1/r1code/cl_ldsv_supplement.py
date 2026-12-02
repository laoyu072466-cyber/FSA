from __future__ import annotations
import argparse, importlib, json, math, os, sys, time, hashlib
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

R1=Path('/root/autodl-tmp/SGLDSV_REDO_R1')
V2=Path('/root/autodl-tmp/SGLDSV_REDO')
MODEL=Path('/root/autodl-tmp/SGLDSV_MODELS/external_prm/ReasonFlux-PRM-7B')
SUBSETS=V2/'analysis'/'frozen_subsets.json'
EXPECTED_SHA='be1240890b16be0be7d7ef64d6bb7036e54d5fa5a22e0e34aaa030daf17a62b8'
DATASETS=('gsm8k','math','svamp')
EXPECTED={'gsm8k':17925,'math':4174,'svamp':13941}
OUT=R1/'analysis'/'cl_ldsv_supplement'
STATUS=R1/'status'/'cl_ldsv_supplement_status.json'
SHARD=256

def sha256(p:Path):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()

def atomic_json(p:Path,obj):
    p.parent.mkdir(parents=True,exist_ok=True); t=p.with_name('.'+p.name+'.tmp')
    t.write_text(json.dumps(obj,indent=2,sort_keys=True)+'\n'); os.replace(t,p)

def set_status(stage,detail,status='RUNNING',**extra):
    atomic_json(STATUS,{'stage':'CL-LDSV-SUPP-1','phase':stage,'detail':detail,'status':status,'updated':time.strftime('%Y-%m-%dT%H:%M:%S%z'),**extra})

def preflight():
    if sha256(SUBSETS)!=EXPECTED_SHA: raise RuntimeError('frozen subset drift')
    if not MODEL.is_dir(): raise RuntimeError('ReasonFlux-PRM-7B missing')
    OUT.mkdir(parents=True,exist_ok=True)

def load_rows(ds):
    p=V2/'data_canonical'/f'{ds}_test.jsonl'; rows=[]
    with p.open() as f:
        for line in f:
            o=json.loads(line)
            if '__metadata__' not in o: rows.append(o)
    if len(rows)!=EXPECTED[ds]: raise RuntimeError(f'{ds} row count {len(rows)}')
    return rows

def grouped(rows):
    g=defaultdict(list)
    for i,r in enumerate(rows): g[int(r['problem_id'])].append((int(r['candidate_index']),i,r))
    for k in g: g[k].sort()
    return g

def tie_expected(labels,scores):
    m=max(scores); ids=[i for i,x in enumerate(scores) if x==m]
    return float(np.mean([labels[i] for i in ids]))

def sc_subset(items,subset):
    ans=[items[i][2]['answer_key'] for i in subset]; lab=[int(items[i][2]['label']) for i in subset]
    c=Counter(ans); m=max(c.values()); winners=[a for a,n in c.items() if n==m]
    vals=[]
    for a in winners:
        ids=[i for i,x in enumerate(ans) if x==a]; vals.append(float(np.mean([lab[i] for i in ids])))
    return float(np.mean(vals))

def run_sc():
    preflight(); set_status('S1_SC','computing pure self-consistency')
    manifest=json.loads(SUBSETS.read_text()); out=[]
    for ds in DATASETS:
        rows=load_rows(ds); groups=grouped(rows); plans=manifest['datasets'][ds]['problems']
        for n in (2,4,8):
            per_problem=[]
            for p in plans:
                items=groups[int(p['problem_id'])]
                per_problem.append(float(np.mean([sc_subset(items,s) for s in p['subsets'][str(n)]])))
            out.append({'dataset':ds,'metric':f'best_at_{n}','value':float(np.mean(per_problem))})
        per_problem=[]
        for p in plans:
            items=groups[int(p['problem_id'])]; per_problem.append(sc_subset(items,list(range(len(items)))))
        out.append({'dataset':ds,'metric':'best_at_full','value':float(np.mean(per_problem))})
    atomic_json(OUT/'self_consistency.json',{'status':'PASS','method':'Self-Consistency','rows':out,'subset_sha256':EXPECTED_SHA})
    set_status('S1_SC','pure self-consistency complete','PASS',artifact=str(OUT/'self_consistency.json'))
    print('SUPP_S1_SC_PASS',flush=True)

def load_helper():
    lock=json.loads((V2/'manifests'/'wo07_model_input_lock.json').read_text())
    hp=Path(lock['reasonflux_helper_path']); root=hp.parent.parent; sys.path.insert(0,str(root))
    try: mod=importlib.import_module('utils.rm_utils')
    finally: sys.path.pop(0)
    if Path(mod.__file__).resolve()!=hp.resolve(): raise RuntimeError('wrong ReasonFlux helper')
    return mod

def output_tensor(o):
    import torch
    if isinstance(o,torch.Tensor): return o
    if hasattr(o,'logits'): return o.logits
    if isinstance(o,(tuple,list)) and o and isinstance(o[0],torch.Tensor): return o[0]
    try:
        if isinstance(o[0],torch.Tensor): return o[0]
    except Exception: pass
    raise RuntimeError(f'cannot extract tensor from {type(o)}')

def extract_prm_min():
    preflight(); set_status('S2_PRM_EXTRACT','extracting ReasonFlux-PRM-7B minimum step rewards')
    import torch
    from transformers import AutoModel, AutoTokenizer
    helper=load_helper(); tok=AutoTokenizer.from_pretrained(MODEL,trust_remote_code=True,local_files_only=True)
    if tok.pad_token_id is None: tok.pad_token=tok.eos_token
    model=AutoModel.from_pretrained(MODEL,trust_remote_code=True,local_files_only=True,torch_dtype=torch.bfloat16).to('cuda').eval()
    if hasattr(model.config,'use_cache'): model.config.use_cache=False
    ids=tok.encode('<extra_0>',add_special_tokens=False)
    if len(ids)!=1: raise RuntimeError('<extra_0> not single token')
    sep=ids[0]
    for ds in DATASETS:
        rows=load_rows(ds); prog=OUT/'reasonflux_min_progress'/ds; prog.mkdir(parents=True,exist_ok=True)
        chunks=(len(rows)+SHARD-1)//SHARD
        for ci in range(chunks):
            p=prog/f'shard_{ci:04d}.json'
            if p.exists(): continue
            a=ci*SHARD; b=min(len(rows),(ci+1)*SHARD); vals=[]
            for r in rows[a:b]:
                steps=r['solution_text'].split('\n\n')
                msgs=[{'role':'user','content':r['problem']},{'role':'assistant','content':'<extra_0>'.join(steps)+'<extra_0>'}]
                text=tok.apply_chat_template(msgs,tokenize=False,add_generation_prompt=False)
                enc=tok(text,return_tensors='pt',truncation=False).to('cuda'); masks=enc['input_ids']==sep
                if torch.any(masks.sum(dim=1)==0): raise RuntimeError('zero step separators')
                with torch.inference_mode(): logits=output_tensor(model(**enc))
                rewards=helper.make_step_rewards(logits,masks)
                arr=np.asarray(rewards[0].detach().float().cpu() if hasattr(rewards[0],'detach') else rewards[0],dtype=np.float64).reshape(-1)
                if len(arr)==0 or not np.isfinite(arr).all(): raise RuntimeError('bad step rewards')
                vals.append(float(arr.min()))
            atomic_json(p,{'dataset':ds,'start':a,'end':b,'min_step_rewards':vals})
            set_status('S2_PRM_EXTRACT',f'{ds} shard {ci+1}/{chunks}',dataset=ds,shard=ci+1,shards=chunks)
            print(f'PRM_MIN_PROGRESS {ds} {ci+1}/{chunks}',flush=True)
        allv=[]
        for ci in range(chunks): allv.extend(json.loads((prog/f'shard_{ci:04d}.json').read_text())['min_step_rewards'])
        if len(allv)!=len(rows): raise RuntimeError('assembled reward count mismatch')
        atomic_json(OUT/f'reasonflux_min_{ds}.json',{'status':'PASS','dataset':ds,'values':allv,'count':len(allv)})
    set_status('S2_PRM_EXTRACT','minimum step reward extraction complete','PASS')
    print('SUPP_S2_PRM_MIN_PASS',flush=True)

def minmax(x):
    x=np.asarray(x,dtype=np.float64); lo=float(x.min()); hi=float(x.max())
    return np.zeros_like(x) if hi<=lo else (x-lo)/(hi-lo)

def hmr_subset(items,subset,rewards):
    ans=[items[i][2]['answer_key'] for i in subset]; lab=[int(items[i][2]['label']) for i in subset]
    c=Counter(ans); m=max(c.values()); modes=[a for a,n in c.items() if n==m]
    if m>=len(subset)/2:
        vals=[]
        for a in modes:
            ids=[i for i,x in enumerate(ans) if x==a]; vals.append(float(np.mean([lab[i] for i in ids])))
        return float(np.mean(vals))
    rs=[rewards[items[i][1]] for i in subset]
    return tie_expected(lab,rs)

def wrf_subset(items,subset,rewards):
    ans=[items[i][2]['answer_key'] for i in subset]; lab=[int(items[i][2]['label']) for i in subset]
    uniq=sorted(set(ans)); freq=[]; meanr=[]; acc=[]
    for a in uniq:
        ids=[i for i,x in enumerate(ans) if x==a]
        freq.append(len(ids)); meanr.append(float(np.mean([rewards[items[subset[i]][1]] for i in ids])))
        acc.append(float(np.mean([lab[i] for i in ids])))
    score=0.5*minmax(meanr)+0.5*minmax(freq)
    return tie_expected(acc,score.tolist())

def run_aggregation():
    preflight(); set_status('S3_HMR_WRF','evaluating HMR and WRF on frozen subsets')
    manifest=json.loads(SUBSETS.read_text()); rows_out=[]
    for ds in DATASETS:
        rows=load_rows(ds); groups=grouped(rows); plans=manifest['datasets'][ds]['problems']
        rp=OUT/f'reasonflux_min_{ds}.json'
        if not rp.exists(): raise RuntimeError(f'missing {rp}')
        rewards=json.loads(rp.read_text())['values']
        for method,fn in [('HMR',hmr_subset),('WRF',wrf_subset)]:
            for n in (2,4,8):
                vals=[]
                for p in plans:
                    items=groups[int(p['problem_id'])]
                    vals.append(float(np.mean([fn(items,s,rewards) for s in p['subsets'][str(n)]])))
                rows_out.append({'method':method,'dataset':ds,'metric':f'best_at_{n}','value':float(np.mean(vals))})
            vals=[]
            for p in plans:
                items=groups[int(p['problem_id'])]; vals.append(fn(items,list(range(len(items))),rewards))
            rows_out.append({'method':method,'dataset':ds,'metric':'best_at_full','value':float(np.mean(vals))})
    atomic_json(OUT/'hmr_wrf.json',{'status':'PASS','source_prm':'ReasonFlux-PRM-7B','solution_reward':'min_step_reward','wrf_alpha':0.5,'rows':rows_out,'subset_sha256':EXPECTED_SHA})
    set_status('S3_HMR_WRF','HMR/WRF complete','PASS',artifact=str(OUT/'hmr_wrf.json'))
    print('SUPP_S3_HMR_WRF_PASS',flush=True)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--mode',choices=['sc','extract','aggregate','all'],required=True); a=ap.parse_args()
    if a.mode in ('sc','all'): run_sc()
    if a.mode in ('extract','all'): extract_prm_min()
    if a.mode in ('aggregate','all'): run_aggregation()

if __name__=='__main__': main()
