import argparse
import json
import os
import random
import re
import statistics
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from transformers import AutoTokenizer

from r1code import r4_llama as base
from r1code import r6_layer_sensitivity as r6
from r1code import cl_ldsv_p1_val as p1a
from r1code import cl_ldsv_p1_test_eval as p1test
from r1code import common

V2_ROOT = Path('/root/autodl-tmp/SGLDSV_REDO')
R1_ROOT = Path('/root/autodl-tmp/SGLDSV_REDO_R1')
MODEL_ROOT = Path('/root/autodl-tmp/SGLDSV_MODELS')
PROTOCOL = R1_ROOT/'CL_LDSV_EXTERNAL_METHODS_PROTOCOL.md'
SCALES = ('1p5b','7b')
FAMILIES = ('gsm8k','math')
DATASETS = ('gsm8k','math','svamp')
SEEDS = (42,123,456)
D_MODEL = 256
NHEAD = 4
N_LAYERS = 2
FFN = 1024
DROPOUT = 0.1
PROBLEM_BATCH = 8
GRAD_STEPS = 1000
VAL_EVERY = 100
LR = 1e-4
WD = base.WEIGHT_DECAY
GRAD_CLIP = base.GRADIENT_CLIP
STEP_RE = re.compile(r'(?:\.\n\n|:\n\n|\n\n|\.\n|:\n|\n)')
SPECS = p1a.SPECS


def status(**kw):
    payload={'stage':'CL-LDSV-EXT-1','method':'HSRM-matched','updated':time.strftime('%Y-%m-%dT%H:%M:%S%z'),**kw}
    base.atomic_json(R1_ROOT/'status'/'hsrm_matched_status.json',payload)


def train_cache(scale: str, dataset: str, split: str) -> r6.Cache:
    return r6.Cache(p1a.cache_dir(scale,dataset,split,28),28)


def test_cache(scale: str, dataset: str) -> r6.Cache:
    return r6.Cache(p1test.test_cache_dir(scale,dataset,28),28)


def canonical(dataset: str, split: str) -> list[dict[str,Any]]:
    return base.read_canonical(dataset,split)
def boundary_path(scale: str, dataset: str, split: str) -> Path:
    return R1_ROOT/'analysis'/'hsrm_matched'/'boundaries'/scale/f'{dataset}_{split}.npz'


def model_path(scale: str) -> Path:
    label = SPECS[scale]['label']
    return MODEL_ROOT/'backbones'/label


def build_boundaries(scale: str, dataset: str, split: str, cache: r6.Cache) -> tuple[np.ndarray,np.ndarray]:
    path=boundary_path(scale,dataset,split)
    if path.exists():
        x=np.load(path,allow_pickle=False)
        offs,idx=x['offsets'],x['indices']
        if offs.shape==(len(cache.metadata)+1,) and int(offs[-1])==len(idx): return offs,idx
    rows=canonical(dataset,split)
    base.validate_identity(cache,dataset,split,rows)
    tok=AutoTokenizer.from_pretrained(model_path(scale),local_files_only=True,trust_remote_code=True,use_fast=True)
    all_idx=[]; offs=[0]
    for start in range(0,len(rows),256):
        texts=[r['solution_text'] for r in rows[start:start+256]]
        enc=tok(texts,add_special_tokens=False,return_offsets_mapping=True)
        for j,(text,ids,omap) in enumerate(zip(texts,enc['input_ids'],enc['offset_mapping'])):
            row=start+j
            if len(ids)!=int(cache.lengths[row]):
                raise RuntimeError(f'token length mismatch {scale}/{dataset}/{split} row={row}: {len(ids)} != {cache.lengths[row]}')
            ends=[int(e) for _,e in omap]
            b=[]
            for m in STEP_RE.finditer(text):
                pos=m.start(); k=np.searchsorted(ends,pos,side='right')-1
                if k>=0: b.append(int(k))
            b.append(len(ids)-1); b=sorted(set(b))
            all_idx.extend(b); offs.append(len(all_idx))
    path.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(path,offsets=np.asarray(offs,dtype=np.int64),indices=np.asarray(all_idx,dtype=np.int32))
    return np.asarray(offs,dtype=np.int64),np.asarray(all_idx,dtype=np.int32)
class HSRM(nn.Module):
    def __init__(self,d_gen: int):
        super().__init__()
        self.proj=nn.Linear(d_gen,D_MODEL)
        layer=nn.TransformerEncoderLayer(d_model=D_MODEL,nhead=NHEAD,dim_feedforward=FFN,
                                         dropout=DROPOUT,batch_first=True)
        self.encoder=nn.TransformerEncoder(layer,num_layers=N_LAYERS,enable_nested_tensor=False)
        self.ln=nn.LayerNorm(D_MODEL)
        self.readout=nn.Linear(D_MODEL,1)

    def forward(self,h: torch.Tensor,mask: torch.Tensor) -> torch.Tensor:
        z=self.proj(h)
        z=self.encoder(z,src_key_padding_mask=~mask)
        w=mask.float().unsqueeze(-1)
        pooled=(z*w).sum(1)/w.sum(1).clamp_min(1.0)
        return self.readout(self.ln(pooled)).squeeze(-1)


def collate(cache: r6.Cache, boffs: np.ndarray, bidx: np.ndarray, rows: Sequence[int]):
    seqs=[]; lengths=[]
    for r in rows:
        idx=np.asarray(bidx[int(boffs[r]):int(boffs[r+1])],dtype=np.int64)
        h=np.array(cache.sequence(r)[idx],dtype=np.float32,copy=True)
        seqs.append(h); lengths.append(len(h))
    maxlen=max(lengths)
    H=torch.zeros((len(rows),maxlen,cache.hidden_size),dtype=torch.float32)
    mask=torch.zeros((len(rows),maxlen),dtype=torch.bool)
    for i,(h,n) in enumerate(zip(seqs,lengths)):
        H[i,:n]=torch.from_numpy(h); mask[i,:n]=True
    return H,mask


def score_all(cache,boffs,bidx,head,device,batch_size=96):
    out=np.empty(len(cache.metadata),dtype=np.float64); head.eval()
    with torch.inference_mode():
        for s in range(0,len(cache.metadata),batch_size):
            e=min(len(cache.metadata),s+batch_size)
            H,M=collate(cache,boffs,bidx,list(range(s,e)))
            v=head(H.to(device),M.to(device)).detach().cpu().double().numpy()
            if not np.isfinite(v).all(): raise FloatingPointError('nonfinite HSRM scores')
            out[s:e]=v
    return out
def run_paths(scale,dataset,seed):
    root=R1_ROOT/'checkpoints'/'hsrm_matched'/scale/dataset/f'seed_{seed}'
    return {'root':root,'best':root/'best.pt','result':root/'run_result.json',
            'log':R1_ROOT/'logs'/'hsrm_matched'/f'{scale}_{dataset}_seed_{seed}.jsonl'}


def save_ckpt(path,head,opt,scale,dataset,seed,step,history,val_macro,val_micro):
    payload={'schema_version':'CL_LDSV_HSRM_MATCHED_V2','stage':'CL-LDSV-EXT-1','method':'HSRM-matched',
             'scale':scale,'dataset':dataset,'seed':seed,'gradient_step':step,'history':history,
             'head_state_dict':head.state_dict(),'optimizer_state_dict':opt.state_dict(),
             'val_pair_macro':val_macro,'val_pair_micro':val_micro,
             'training_recipe':{'optimizer':'AdamW','learning_rate':LR,'problem_batch_size':PROBLEM_BATCH,
                                'gradient_steps':GRAD_STEPS,'weight_decay':WD,'grad_clip':GRAD_CLIP},
             'protocol_sha256':base.sha256_file(PROTOCOL),'test_accessed':False}
    path.parent.mkdir(parents=True,exist_ok=True); base.atomic_torch(path,payload)


def mixed_problem_groups(metadata):
    grouped={}
    for row,item in enumerate(metadata):
        key=base.problem_key(item['problem_id'])
        if key not in grouped: grouped[key]={'key':key,'pos':[],'neg':[]}
        grouped[key]['pos' if int(item['label'])==1 else 'neg'].append(row)
    out=[]
    for key in sorted(grouped):
        g=grouped[key]
        if g['pos'] and g['neg']:
            out.append(g)
    if not out: raise RuntimeError('no mixed-label problems for HSRM training')
    return out


def problem_batch_rows(groups):
    rows=[]; spans=[]
    for g in groups:
        a=len(rows); rows.extend(g['pos']); m=len(rows); rows.extend(g['neg']); b=len(rows)
        spans.append((a,m,b,g['key']))
    return rows,spans


def train_one(scale: str,dataset: str,seed: int):
    paths=run_paths(scale,dataset,seed); proto_sha=base.sha256_file(PROTOCOL)
    if paths['result'].exists():
        x=json.loads(paths['result'].read_text())
        if x.get('status')=='PASS' and x.get('protocol_sha256')==proto_sha: return x
    train=train_cache(scale,dataset,'train'); val=train_cache(scale,dataset,'val')
    tr_o,tr_i=build_boundaries(scale,dataset,'train',train)
    va_o,va_i=build_boundaries(scale,dataset,'val',val)
    groups=mixed_problem_groups(train.metadata)
    vpairs,va_stats=base.build_pairs(val.metadata,seed)
    base.seed_everything(seed); device=torch.device('cuda')
    head=HSRM(train.hidden_size).to(device); opt=torch.optim.AdamW(head.parameters(),lr=LR,weight_decay=WD)
    rng=random.Random(seed); order=list(range(len(groups))); rng.shuffle(order); cursor=0
    history=[]; recent_losses=[]; last_macro=float('nan'); last_micro=float('nan')
    t0=time.monotonic()
    for step in range(1,GRAD_STEPS+1):
        if cursor+PROBLEM_BATCH>len(order):
            rng.shuffle(order); cursor=0
        batch_groups=[groups[i] for i in order[cursor:cursor+PROBLEM_BATCH]]; cursor+=PROBLEM_BATCH
        rows,spans=problem_batch_rows(batch_groups)
        H,M=collate(train,tr_o,tr_i,rows); scores=head(H.to(device),M.to(device))
        losses=[]
        for a,m,b,_ in spans:
            pos=scores[a:m]; neg=scores[m:b]
            losses.append(F.softplus(-(pos[:,None]-neg[None,:])).mean())
        loss=torch.stack(losses).mean()
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError(f'nonfinite HSRM train loss step={step} {scale}/{dataset}/seed={seed}')
        opt.zero_grad(set_to_none=True); loss.backward()
        grad_norm=torch.nn.utils.clip_grad_norm_(head.parameters(),GRAD_CLIP)
        if not bool(torch.isfinite(grad_norm)):
            raise FloatingPointError(f'nonfinite HSRM grad norm step={step} {scale}/{dataset}/seed={seed}')
        opt.step(); recent_losses.append(float(loss.detach().cpu()))
        if step%25==0:
            status(status='RUNNING',phase='TRAIN',scale=scale,dataset=dataset,seed=seed,
                   gradient_step=step,total_steps=GRAD_STEPS,learning_rate=LR,test_accessed=False)
        if step%VAL_EVERY==0 or step==GRAD_STEPS:
            val_scores=score_all(val,va_o,va_i,head,device)
            last_macro,last_micro=base.pair_metrics_selection(val_scores,vpairs)
            row={'gradient_step':step,'wall_seconds':time.monotonic()-t0,
                 'train_loss_recent':float(np.mean(recent_losses[-VAL_EVERY:])),
                 'val_pair_macro':last_macro,'val_pair_micro':last_micro,
                 'grad_norm_last':float(grad_norm.detach().cpu()),'learning_rate':LR,
                 'scale':scale,'dataset':dataset,'seed':seed,'method':'HSRM-matched'}
            history.append(row)
            paths['log'].parent.mkdir(parents=True,exist_ok=True)
            base.atomic_text(paths['log'],''.join(json.dumps(x,sort_keys=True)+'\n' for x in history))
            print(f'HSRM_TRAIN {scale}/{dataset}/seed={seed} step={step} val={last_macro:.6f}',flush=True)
    save_ckpt(paths['best'],head,opt,scale,dataset,seed,GRAD_STEPS,history,last_macro,last_micro)
    rec={'status':'PASS','stage':'CL-LDSV-EXT-1','method':'HSRM-matched','scale':scale,
         'dataset':dataset,'seed':seed,'final_step':GRAD_STEPS,'val_pair_macro':last_macro,
         'val_pair_micro':last_micro,'train_problem_count':len(groups),'val_pair_stats':va_stats,
         'checkpoint_policy':'fixed_step_1000_no_val_selection','checkpoint':str(paths['best']),
         'checkpoint_sha256':base.sha256_file(paths['best']),'protocol_sha256':proto_sha,
         'test_accessed':False}
    base.atomic_json(paths['result'],rec)
    return rec

def train_all():
    if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
    proto_sha=base.sha256_file(PROTOCOL)
    status(status='RUNNING',phase='PREFLIGHT',detail='building step-boundary caches',
           protocol_sha256=proto_sha,test_accessed=False)
    records=[]
    for scale in SCALES:
        for dataset in FAMILIES:
            for seed in SEEDS:
                records.append(train_one(scale,dataset,seed))
    if len(records)!=12: raise RuntimeError('HSRM run arithmetic != 12')
    frozen={'status':'FROZEN','schema_version':'CL_LDSV_HSRM_SELECTION_V1',
            'stage':'CL-LDSV-EXT-1','method':'HSRM-matched','created_utc':base.utc_now(),
            'protocol_sha256':proto_sha,'test_accessed':False,'records':records}
    mp=R1_ROOT/'manifests'/'HSRM_MATCHED'/'selection_frozen.json'
    base.atomic_json(mp,frozen)
    status(status='FROZEN',phase='SELECTION_FROZEN',detail='12/12 train-val runs complete',
           selection_manifest=str(mp),selection_sha256=base.sha256_file(mp),test_accessed=False)
    print(f'HSRM_SELECTION_FROZEN sha256={base.sha256_file(mp)}',flush=True)
    return frozen


def checkpoint_for(scale: str,dataset: str,seed: int) -> Path:
    family='gsm8k' if dataset=='svamp' else dataset
    return run_paths(scale,family,seed)['best']


def test_score_path(scale: str,dataset: str,seed: int) -> Path:
    return R1_ROOT/'scores'/'hsrm_matched'/scale/dataset/f'{dataset}_test__hsrm_matched__seed_{seed}.jsonl'
def write_test_scores(path: Path,cache: r6.Cache,values: np.ndarray,scale: str,dataset: str,seed: int,ckpt: Path):
    path.parent.mkdir(parents=True,exist_ok=True)
    header={'__metadata__':{'schema_version':'CL_LDSV_HSRM_SCORE_V1','method':'HSRM-matched',
                           'scale':scale,'dataset':dataset,'seed':seed,
                           'checkpoint_sha256':base.sha256_file(ckpt),
                           'protocol_sha256':base.sha256_file(PROTOCOL)}}
    tmp=path.with_name(f'.{path.name}.tmp.{os.getpid()}')
    with tmp.open('w',encoding='utf-8') as f:
        f.write(json.dumps(header,separators=(',',':'))+'\n')
        for meta,v in zip(cache.metadata,values):
            row={'dataset':dataset,'split':'test','problem_id':meta['problem_id'],
                 'candidate_index':int(meta['candidate_index']),'label':int(meta['label']),
                 'method':'HSRM-matched','seed':seed,'score':float(v)}
            f.write(json.dumps(row,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n')
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp,path)


def eval_all():
    sel_path=R1_ROOT/'manifests'/'HSRM_MATCHED'/'selection_frozen.json'
    if not sel_path.exists(): raise RuntimeError('HSRM selection must be frozen before test')
    sel=json.loads(sel_path.read_text())
    if sel.get('status')!='FROZEN' or sel.get('test_accessed') is not False:
        raise RuntimeError('invalid HSRM frozen selection manifest')
    subsets=json.loads((V2_ROOT/'analysis'/'frozen_subsets.json').read_text())
    device=torch.device('cuda'); per=[]
    for scale in SCALES:
        for dataset in DATASETS:
            cache=test_cache(scale,dataset)
            bo,bi=build_boundaries(scale,dataset,'test',cache)
            cache21=common.HiddenCache(scale,dataset,'test')
            for seed in SEEDS:
                ckpt=checkpoint_for(scale,dataset,seed)
                payload=torch.load(ckpt,map_location='cpu',weights_only=False)
                head=HSRM(cache.hidden_size)
                head.load_state_dict(payload['head_state_dict'],strict=True)
                head=head.to(device).eval()
                scores=score_all(cache,bo,bi,head,device)
                sp=test_score_path(scale,dataset,seed); write_test_scores(sp,cache,scores,scale,dataset,seed,ckpt)
                metrics=common.compute_v2_metrics(scale,cache21,scores)
                raw,_=p1test.eval_matrices(cache.metadata,canonical(dataset,'test'),scores,
                                           subsets['datasets'][dataset],None)
                rec={'scale':scale,'dataset':dataset,'seed':seed,
                     'best_at_2':float(raw[:,0].mean()),'best_at_4':float(raw[:,1].mean()),
                     'best_at_8':float(raw[:,2].mean()),'best_at_full':float(raw[:,3].mean()),
                     'pair_macro':float(metrics['pair_macro']),'pair_micro':float(metrics['pair_micro']),
                     'auroc_candidate':float(metrics['auroc_candidate']),
                     'score_path':str(sp),'score_sha256':base.sha256_file(sp)}
                per.append(rec)
                status(status='RUNNING',phase='TEST_EVAL',scale=scale,dataset=dataset,seed=seed,
                       completed_cells=len(per),logical_cells=18,test_accessed=True)
                print(f"HSRM_TEST {scale}/{dataset}/seed={seed} b8={rec['best_at_8']:.6f}",flush=True)
                del head; torch.cuda.empty_cache()
    summary=[]
    for scale in SCALES:
        for dataset in DATASETS:
            rows=[r for r in per if r['scale']==scale and r['dataset']==dataset]
            out={'scale':scale,'dataset':dataset}
            for key in ('best_at_2','best_at_4','best_at_8','best_at_full','pair_macro','pair_micro','auroc_candidate'):
                vals=[float(r[key]) for r in rows]
                out[key+'_mean']=float(np.mean(vals)); out[key+'_sd']=float(statistics.stdev(vals))
            summary.append(out)
    lines=['# HSRM matched adaptation · Qwen frozen-candidate evaluation','',
           '> Method family: HSRM (Li & Zhu, 2026); matched adaptation to the frozen CL-LDSV protocol.','',
           '| Scale | Dataset | Best@8 mean ± SD | Pair-Macro | AUROC |','|---|---|---:|---:|---:|']
    for r in summary:
        lines.append(f"| {r['scale']} | {r['dataset']} | {r['best_at_8_mean']:.6f} ± {r['best_at_8_sd']:.6f} | {r['pair_macro_mean']:.6f} | {r['auroc_candidate_mean']:.6f} |")
    lines += ['','No external reward model is used. Generator checkpoints are frozen; only the small HSRM verifier is trained.']
    rp=R1_ROOT/'reports'/'HSRM_MATCHED'/'TEST_REPORT.md'; base.atomic_text(rp,'\n'.join(lines)+'\n')
    manifest={'status':'PASS','schema_version':'CL_LDSV_HSRM_TEST_V1','stage':'CL-LDSV-EXT-1',
              'method':'HSRM-matched','completed_utc':base.utc_now(),'test_accessed':True,
              'selection_manifest_sha256':base.sha256_file(sel_path),'protocol_sha256':base.sha256_file(PROTOCOL),
              'per_run':per,'summary':summary,'report':str(rp),'report_sha256':base.sha256_file(rp)}
    mp=R1_ROOT/'manifests'/'HSRM_MATCHED'/'test_eval_manifest.json'; base.atomic_json(mp,manifest)
    status(status='PASS',phase='COMPLETE',detail='HSRM_MATCHED_TEST_PASS',test_accessed=True,
           manifest=str(mp),report=str(rp))
    print('HSRM_MATCHED_TEST_PASS',flush=True); print(rp,flush=True)
    return manifest
def main():
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument('--mode',choices=('train','eval','all'),required=True)
    args=ap.parse_args()
    if args.mode in ('train','all'): train_all()
    if args.mode in ('eval','all'): eval_all()


if __name__=='__main__':
    main()
