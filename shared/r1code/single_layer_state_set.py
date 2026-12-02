from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from r1code import r4_llama as base
from r1code import r6_layer_sensitivity as r6
from r1code import cl_ldsv_p1_test_eval as p1test
from r1code import common
from vfrm.heads import trainable_parameter_count

V2_ROOT=Path('/root/autodl-tmp/SGLDSV_REDO')
R1_ROOT=Path('/root/autodl-tmp/SGLDSV_REDO_R1')
PROTOCOL=R1_ROOT/'CL_LDSV_STATE_SET_PROTOCOL.md'
SEEDS=(42,123,456)
SCALES=('1p5b','7b')
TRAIN_DATASETS=('gsm8k','math')
TEST_DATASETS=('gsm8k','math','svamp')
SPECS={
 '1p5b':{'label':'Qwen2.5-Math-1.5B','hidden_size':1536,'train_ns':'qwen25math_multidepth_1p5b'},
 '7b':{'label':'Qwen2.5-Math-7B','hidden_size':3584,'train_ns':'qwen25math_multidepth_7b'},
}
LR=base.LEARNING_RATE
WD=base.WEIGHT_DECAY
PAIR_BATCH=base.PAIR_BATCH_SIZE
MAX_EPOCHS=base.MAX_EPOCHS
PATIENCE=base.PATIENCE
GRAD_CLIP=base.GRADIENT_CLIP


class StateSetHead(nn.Module):
    def __init__(self,d:int):
        super().__init__()
        self.proj=nn.Linear(d,128,bias=False)
        self.proj_ln=nn.LayerNorm(128)
        self.phi=nn.Sequential(nn.Linear(128,32),nn.ReLU())
        self.rho=nn.Sequential(nn.Linear(64,96),nn.ReLU(),nn.Linear(96,1))

    def forward(self,H:torch.Tensor,mask:torch.Tensor)->dict[str,torch.Tensor]:
        z=self.proj_ln(self.proj(H))
        content=self.phi(z)
        w=mask.float()
        denom=w.sum(dim=1,keepdim=True).clamp_min(1.0)
        mean=(w.unsqueeze(-1)*content).sum(dim=1)/denom
        var=(w.unsqueeze(-1)*(content-mean.unsqueeze(1)).square()).sum(dim=1)/denom
        std=torch.sqrt(var+1e-6)
        score=self.rho(torch.cat([mean,std],dim=-1)).squeeze(-1)
        return {'score':score}
def train_cache_dir(scale:str,dataset:str,split:str)->Path:
    if split not in ('train','val'): raise RuntimeError('train cache split gate')
    return R1_ROOT/'caches'/SPECS[scale]['train_ns']/'block_28'/f'{dataset}_{split}'


def test_cache_dir(scale:str,dataset:str)->Path:
    return p1test.test_cache_dir(scale,dataset,28)


def cache(scale:str,dataset:str,split:str)->r6.Cache:
    p=train_cache_dir(scale,dataset,split) if split!='test' else test_cache_dir(scale,dataset)
    c=r6.Cache(p,28)
    c.dataset=dataset
    c.split=split
    if c.hidden_size!=SPECS[scale]['hidden_size']: raise RuntimeError('hidden size drift')
    base.validate_identity(c,dataset,split)
    return c


def collate(c:r6.Cache,rows:Sequence[int]):
    lengths=[int(c.lengths[r]) for r in rows]; maxlen=max(lengths)
    H=torch.zeros((len(rows),maxlen,c.hidden_size),dtype=torch.float32)
    M=torch.zeros((len(rows),maxlen),dtype=torch.bool)
    for i,(r,n) in enumerate(zip(rows,lengths)):
        H[i,:n]=torch.from_numpy(np.array(c.sequence(r),dtype=np.float32,copy=True))
        M[i,:n]=True
    return H,M


def score_all(c:r6.Cache,head:StateSetHead,device:torch.device,batch_size:int=48)->np.ndarray:
    out=np.empty(len(c.metadata),dtype=np.float64); head.eval()
    with torch.inference_mode():
        for s in range(0,len(c.metadata),batch_size):
            e=min(len(c.metadata),s+batch_size)
            H,M=collate(c,list(range(s,e)))
            v=head(H.to(device),M.to(device))['score'].detach().cpu().double().numpy()
            if not np.isfinite(v).all(): raise FloatingPointError('nonfinite StateSet score')
            out[s:e]=v
    return out
def run_paths(scale:str,dataset:str,seed:int)->dict[str,Path]:
    root=R1_ROOT/'checkpoints'/'single_layer_state_set'/scale/dataset/f'seed_{seed}'
    return {'root':root,'best':root/'best.pt','last':root/'last.pt',
            'result':root/'run_result.json',
            'log':R1_ROOT/'logs'/'single_layer_state_set'/f'{scale}_{dataset}_seed_{seed}.jsonl'}


def write_history(path:Path,rows:list[dict[str,Any]]):
    base.atomic_text(path,''.join(json.dumps(x,sort_keys=True,allow_nan=False)+'\n' for x in rows))


def payload(head,opt,scale,dataset,seed,epoch,history,best_epoch,best_macro,best_micro,stale):
    return {'schema_version':'CL_LDSV_STATE_SET_CKPT_V1','stage':'CL-LDSV-ABL-STATESET',
            'method':'single_layer_state_set','scale':scale,'dataset':dataset,'seed':seed,
            'backbone':SPECS[scale]['label'],'hidden_size':SPECS[scale]['hidden_size'],
            'depth':28,'endpoint_branch':False,'epoch':epoch,
            'head_state_dict':head.state_dict(),'optimizer_state_dict':opt.state_dict(),
            'history':history,'best_epoch':best_epoch,'best_val_pair_macro':best_macro,
            'best_val_pair_micro':best_micro,'stale_epochs':stale,
            'selection_metric':'val_pair_macro','tie_break':'earliest_epoch',
            'protocol_sha256':base.sha256_file(PROTOCOL),'evaluation_split':'val',
            'test_accessed':False}


def train_one(scale:str,dataset:str,seed:int)->dict[str,Any]:
    paths=run_paths(scale,dataset,seed)
    if paths['result'].is_file():
        x=json.loads(paths['result'].read_text())
        if x.get('status')=='PASS' and x.get('protocol_sha256')==base.sha256_file(PROTOCOL):
            print(f'SKIP {scale}/{dataset}/seed={seed}',flush=True); return x
        raise RuntimeError(f'inconsistent existing result {paths["result"]}')
    tc=cache(scale,dataset,'train'); vc=cache(scale,dataset,'val')
    train_pairs,train_stats=base.build_pairs(tc.metadata,seed)
    val_pairs,val_stats=base.build_pairs(vc.metadata,seed)
    device=torch.device('cuda:0'); base.seed_everything(seed)
    head=StateSetHead(tc.hidden_size).to(device,dtype=torch.float32)
    opt=torch.optim.AdamW(head.parameters(),lr=LR,weight_decay=WD)
    history=[]; best_epoch=0; best_macro=-math.inf; best_micro=-math.inf; stale=0
    paths['root'].mkdir(parents=True,exist_ok=True)
    for epoch in range(1,MAX_EPOCHS+1):
        shuffled=list(train_pairs); random.Random(seed+epoch*1_000_003).shuffle(shuffled)
        head.train(); loss_sum=0.0; count=0; t0=time.monotonic()
        for s in range(0,len(shuffled),PAIR_BATCH):
            batch=shuffled[s:s+PAIR_BATCH]
            rows=[p for p,_n,_k in batch]+[n for _p,n,_k in batch]
            H,M=collate(tc,rows); n=len(batch)
            opt.zero_grad(set_to_none=True)
            scores=head(H.to(device),M.to(device))['score']
            loss=F.softplus(-(scores[:n]-scores[n:])).mean()
            if not bool(torch.isfinite(loss)): raise FloatingPointError('nonfinite loss')
            loss.backward(); grad=torch.nn.utils.clip_grad_norm_(head.parameters(),GRAD_CLIP)
            if not bool(torch.isfinite(grad)): raise FloatingPointError('nonfinite grad')
            opt.step(); loss_sum+=float(loss.detach().cpu())*n; count+=n
        vs=score_all(vc,head,device)
        macro,micro=base.pair_metrics_selection(vs,val_pairs)
        rec={'scale':scale,'dataset':dataset,'seed':seed,'epoch':epoch,
             'train_loss':loss_sum/count,'val_pair_macro':macro,'val_pair_micro':micro,
             'lr':LR,'epoch_wall_seconds':time.monotonic()-t0}
        history.append(rec); improved=macro>best_macro
        if improved:
            best_epoch=epoch; best_macro=macro; best_micro=micro; stale=0
        else: stale+=1
        ck=payload(head,opt,scale,dataset,seed,epoch,history,best_epoch,best_macro,best_micro,stale)
        base.atomic_torch(paths['last'],ck)
        if improved: base.atomic_torch(paths['best'],ck)
        write_history(paths['log'],history)
        print(f'STATESET {scale}/{dataset}/seed={seed} epoch={epoch} val={macro:.6f}',flush=True)
        if stale>=PATIENCE: break
        torch.cuda.empty_cache()
    best=torch.load(paths['best'],map_location='cpu',weights_only=False)
    rec={'status':'PASS','schema_version':'CL_LDSV_STATE_SET_RUN_V1',
         'stage':'CL-LDSV-ABL-STATESET','method':'single_layer_state_set',
         'scale':scale,'dataset':dataset,'seed':seed,'backbone':SPECS[scale]['label'],
         'depth':28,'endpoint_branch':False,'trainable_parameters':trainable_parameter_count(head),
         'train_pairs':train_stats,'validation_pairs':val_stats,
         'epochs_completed':len(history),'best_epoch':best_epoch,
         'best_val_pair_macro':best_macro,'best_val_pair_micro':best_micro,
         'best_checkpoint':str(paths['best']),'best_checkpoint_sha256':base.sha256_file(paths['best']),
         'last_checkpoint':str(paths['last']),'last_checkpoint_sha256':base.sha256_file(paths['last']),
         'protocol_sha256':base.sha256_file(PROTOCOL),'evaluation_split':'val','test_accessed':False,
         'wall_seconds':sum(float(x['epoch_wall_seconds']) for x in history)}
    if int(best['best_epoch'])!=best_epoch: raise RuntimeError('best checkpoint mismatch')
    base.atomic_json(paths['result'],rec); return rec


def train_all():
    protocol_sha=base.sha256_file(PROTOCOL); rows=[]
    common.atomic_json(R1_ROOT/'status'/'single_layer_state_set.json',
        {'stage':'CL-LDSV-ABL-STATESET','status':'RUNNING','phase':'TRAIN_VAL',
         'completed_runs':0,'logical_runs':12,'test_accessed':False,'protocol_sha256':protocol_sha})
    for scale in SCALES:
        for dataset in TRAIN_DATASETS:
            for seed in SEEDS:
                rows.append(train_one(scale,dataset,seed))
                common.atomic_json(R1_ROOT/'status'/'single_layer_state_set.json',
                    {'stage':'CL-LDSV-ABL-STATESET','status':'RUNNING','phase':'TRAIN_VAL',
                     'completed_runs':len(rows),'logical_runs':12,'current_scale':scale,
                     'current_dataset':dataset,'current_seed':seed,'test_accessed':False,
                     'protocol_sha256':protocol_sha})
    if len(rows)!=12 or any(x.get('status')!='PASS' for x in rows):
        raise RuntimeError('StateSet train/val incomplete')
    manifest={'status':'FROZEN','schema_version':'CL_LDSV_STATE_SET_SELECTION_V1',
              'stage':'CL-LDSV-ABL-STATESET','created_utc':base.utc_now(),
              'method':'single_layer_state_set','depth':28,'endpoint_branch':False,
              'architecture':'proj d->128 + LN; phi 128->32 ReLU; mean/std; rho 64->96->1',
              'seeds':list(SEEDS),'train_datasets':list(TRAIN_DATASETS),
              'svamp_rule':'same-scale GSM8K checkpoint','test_accessed':False,
              'selection_metric':'val_pair_macro','tie_break':'earliest_epoch',
              'protocol_sha256':protocol_sha,
              'runs':[{'scale':x['scale'],'dataset':x['dataset'],'seed':x['seed'],
                       'best_epoch':x['best_epoch'],'best_val_pair_macro':x['best_val_pair_macro'],
                       'best_checkpoint':x['best_checkpoint'],
                       'best_checkpoint_sha256':x['best_checkpoint_sha256']} for x in rows]}
    mp=R1_ROOT/'manifests'/'SINGLE_LAYER_STATE_SET'/'selection_frozen.json'
    base.atomic_json(mp,manifest)
    common.atomic_json(R1_ROOT/'status'/'single_layer_state_set.json',
        {'stage':'CL-LDSV-ABL-STATESET','status':'FROZEN','phase':'SELECTION_FROZEN',
         'detail':'12/12 train-val runs complete','selection_manifest':str(mp),
         'selection_sha256':base.sha256_file(mp),'test_accessed':False})
    print('STATESET_SELECTION_FROZEN',flush=True)


def source_family(dataset:str)->str:
    return 'gsm8k' if dataset in ('gsm8k','svamp') else 'math'


def score_path(scale,dataset,seed):
    return R1_ROOT/'scores'/'single_layer_state_set'/scale/dataset/f'{dataset}_test__single_layer_state_set__seed_{seed}.jsonl'
def write_scores(path:Path,c:r6.Cache,values:np.ndarray,scale,dataset,seed,ckpt:Path):
    header={'__metadata__':{'stage':'CL-LDSV-ABL-STATESET','method':'single_layer_state_set',
              'scale':scale,'dataset':dataset,'split':'test','seed':seed,'depth':28,
              'endpoint_branch':False,'checkpoint':str(ckpt),
              'checkpoint_sha256':base.sha256_file(ckpt)}}
    lines=[json.dumps(header,sort_keys=True)]
    for m,v in zip(c.metadata,values):
        lines.append(json.dumps({'dataset':dataset,'split':'test','problem_id':m['problem_id'],
            'candidate_index':int(m['candidate_index']),'label':int(m['label']),
            'method':'single_layer_state_set','seed':seed,'score':float(v)},sort_keys=True))
    base.atomic_text(path,'\n'.join(lines)+'\n')


def eval_all():
    mp=R1_ROOT/'manifests'/'SINGLE_LAYER_STATE_SET'/'selection_frozen.json'
    sel=json.loads(mp.read_text())
    if sel.get('status')!='FROZEN' or sel.get('test_accessed') is not False:
        raise RuntimeError('selection freeze gate failed')
    protocol_sha=base.sha256_file(PROTOCOL)
    if sel.get('protocol_sha256')!=protocol_sha: raise RuntimeError('protocol drift')
    common.atomic_json(R1_ROOT/'status'/'single_layer_state_set.json',
        {'stage':'CL-LDSV-ABL-STATESET','status':'RUNNING','phase':'TEST_EVAL',
         'completed_cells':0,'logical_cells':18,'test_accessed':True,
         'selection_sha256':base.sha256_file(mp)})
    device=torch.device('cuda:0'); per=[]; cells=0
    for scale in SCALES:
        for dataset in TEST_DATASETS:
            c=cache(scale,dataset,'test'); fam=source_family(dataset)
            for seed in SEEDS:
                rp=run_paths(scale,fam,seed)
                rr=json.loads(rp['result'].read_text()); ckpt=rp['best']
                if rr['best_checkpoint_sha256']!=base.sha256_file(ckpt):
                    raise RuntimeError('checkpoint hash drift')
                payload=torch.load(ckpt,map_location='cpu',weights_only=False)
                head=StateSetHead(c.hidden_size).to(device,dtype=torch.float32)
                head.load_state_dict(payload['head_state_dict'],strict=True)
                scores=score_all(c,head,device)
                sp=score_path(scale,dataset,seed); write_scores(sp,c,scores,scale,dataset,seed,ckpt)
                metrics=common.compute_v2_metrics(scale,c,scores)
                rec={'scale':scale,'dataset':dataset,'seed':seed,
                     'source_family':fam,'best_at_2':metrics['best_at_2'],
                     'best_at_4':metrics['best_at_4'],'best_at_8':metrics['best_at_8'],
                     'best_at_full':metrics['best_at_full'],
                     'pair_macro':metrics['pair_macro'],'pair_micro':metrics['pair_micro'],
                     'auroc_candidate':metrics['auroc_candidate'],
                     'score_path':str(sp),'score_sha256':base.sha256_file(sp)}
                per.append(rec); cells+=1
                common.atomic_json(R1_ROOT/'status'/'single_layer_state_set.json',
                    {'stage':'CL-LDSV-ABL-STATESET','status':'RUNNING','phase':'TEST_EVAL',
                     'completed_cells':cells,'logical_cells':18,'current_scale':scale,
                     'current_dataset':dataset,'current_seed':seed,'test_accessed':True})
                print(f'STATESET_TEST {scale}/{dataset}/seed={seed} Best8={metrics["best_at_8"]:.6f}',flush=True)
                del head; torch.cuda.empty_cache()
    summary=[]
    for scale in SCALES:
        for dataset in TEST_DATASETS:
            rr=[x for x in per if x['scale']==scale and x['dataset']==dataset]
            summary.append({'scale':scale,'dataset':dataset,
                'best_at_8_mean':statistics.mean(x['best_at_8'] for x in rr),
                'best_at_8_sd':statistics.stdev(x['best_at_8'] for x in rr),
                'pair_macro_mean':statistics.mean(x['pair_macro'] for x in rr),
                'pair_macro_sd':statistics.stdev(x['pair_macro'] for x in rr),
                'auroc_mean':statistics.mean(x['auroc_candidate'] for x in rr),
                'auroc_sd':statistics.stdev(x['auroc_candidate'] for x in rr)})
    out=R1_ROOT/'analysis'/'single_layer_state_set'; out.mkdir(parents=True,exist_ok=True)
    base.atomic_csv(out/'per_run_test.csv',list(per[0]),per)
    base.atomic_csv(out/'summary.csv',list(summary[0]),summary)
    lines=['# Single-Layer State-Set Baseline','',
           'Block 28 raw response hidden states; projection + token map + mean/std pooling; **no separate endpoint branch**.','',
           '| Scale | Dataset | Best@8 mean±SD | Pair-Macro | AUROC |',
           '|---|---|---:|---:|---:|']
    for r in summary:
        lines.append(f"| {r['scale']} | {r['dataset']} | {r['best_at_8_mean']:.6f} ± {r['best_at_8_sd']:.6f} | "
                     f"{r['pair_macro_mean']:.6f} | {r['auroc_mean']:.6f} |")
    report=R1_ROOT/'reports'/'SINGLE_LAYER_STATE_SET.md'
    base.atomic_text(report,'\n'.join(lines)+'\n')
    manifest={'status':'PASS','schema_version':'CL_LDSV_STATE_SET_TEST_V1',
              'stage':'CL-LDSV-ABL-STATESET','completed_utc':base.utc_now(),
              'method':'single_layer_state_set','depth':28,'endpoint_branch':False,
              'selection_manifest':str(mp),'selection_manifest_sha256':base.sha256_file(mp),
              'protocol_sha256':protocol_sha,'test_accessed':True,
              'per_run':per,'summary':summary,'report':str(report),
              'report_sha256':base.sha256_file(report)}
    tm=R1_ROOT/'manifests'/'SINGLE_LAYER_STATE_SET'/'test_manifest.json'
    base.atomic_json(tm,manifest)
    common.atomic_json(R1_ROOT/'status'/'single_layer_state_set.json',
        {'stage':'CL-LDSV-ABL-STATESET','status':'PASS','phase':'COMPLETE',
         'completed_cells':18,'logical_cells':18,'test_accessed':True,
         'report':str(report),'manifest':str(tm)})
    print('STATESET_TEST_PASS',flush=True)
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--mode',choices=('train','eval'),required=True)
    a=ap.parse_args()
    if a.mode=='train': train_all()
    else: eval_all()


if __name__=='__main__':
    main()
