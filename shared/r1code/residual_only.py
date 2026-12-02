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
from r1code import cl_ldsv_p1_val as p1val
from r1code import cl_ldsv_p1_test_eval as p1test
from r1code import common
from vfrm.heads import trainable_parameter_count

V2_ROOT=Path('/root/autodl-tmp/SGLDSV_REDO')
R1_ROOT=Path('/root/autodl-tmp/SGLDSV_REDO_R1')
PROTOCOL=R1_ROOT/'CL_LDSV_RESIDUAL_ONLY_PROTOCOL.md'
DEPTHS=(14,21,28)
SEEDS=(42,123,456)
SCALES=('1p5b','7b')
TRAIN_DATASETS=('gsm8k','math')
TEST_DATASETS=('gsm8k','math','svamp')
SPECS=p1val.SPECS
LR=base.LEARNING_RATE
WD=base.WEIGHT_DECAY
PAIR_BATCH=base.PAIR_BATCH_SIZE
MAX_EPOCHS=base.MAX_EPOCHS
PATIENCE=base.PATIENCE
GRAD_CLIP=base.GRADIENT_CLIP


class ResidualOnlyHead(nn.Module):
    def __init__(self,d:int):
        super().__init__()
        self.proj=nn.Linear(d,128,bias=False)
        self.proj_ln=nn.LayerNorm(128)
        self.phi=nn.Sequential(nn.Linear(128,32),nn.ReLU())
        self.mlp=nn.Sequential(nn.Linear(128,96),nn.ReLU(),nn.Linear(96,1))

    def projected(self,x:torch.Tensor)->torch.Tensor:
        return self.proj_ln(self.proj(x))

    @staticmethod
    def moments(content:torch.Tensor,mask:torch.Tensor)->torch.Tensor:
        w=mask.float()
        denom=w.sum(dim=1,keepdim=True).clamp_min(1.0)
        mean=(w.unsqueeze(-1)*content).sum(dim=1)/denom
        var=(w.unsqueeze(-1)*(content-mean.unsqueeze(1)).square()).sum(dim=1)/denom
        support=mask.any(dim=1,keepdim=True).float()
        return torch.cat([mean,torch.sqrt(var+1e-6)],dim=-1)*support

    def forward(self,hs:dict[int,torch.Tensor],mask:torch.Tensor)->dict[str,torch.Tensor]:
        if not bool(mask.any(dim=1).all()):
            raise RuntimeError("empty response sequence")
        z={d:self.projected(hs[d]) for d in DEPTHS}
        r1=self.phi(z[21]-z[14])
        r2=self.phi(z[28]-z[21])
        pooled=torch.cat([self.moments(r1,mask),self.moments(r2,mask)],dim=-1)
        score=self.mlp(pooled).squeeze(-1)
        return {"score":score}


def cache(scale:str,dataset:str,split:str):
    if split in ('train','val'):
        c=p1val.MultiCache(scale,dataset,split)
    elif split=='test':
        c=p1test.MultiCacheTest(scale,dataset)
    else:
        raise RuntimeError(f'bad split {split}')
    c.scale=scale; c.dataset=dataset; c.split=split
    c.caches[21].dataset=dataset
    return c


def collate(c,rows:Sequence[int]):
    lengths=[int(c.lengths[r]) for r in rows]; maxlen=max(lengths)
    mask=torch.zeros((len(rows),maxlen),dtype=torch.bool)
    hs={d:torch.zeros((len(rows),maxlen,c.hidden_size),dtype=torch.float32) for d in DEPTHS}
    for i,(r,n) in enumerate(zip(rows,lengths)):
        mask[i,:n]=True
        for d in DEPTHS:
            hs[d][i,:n]=torch.from_numpy(np.array(c.sequence(d,r),dtype=np.float32,copy=True))
    return hs,mask


def score_all(c,head:ResidualOnlyHead,device:torch.device,batch_size:int=32)->np.ndarray:
    out=np.empty(len(c.metadata),dtype=np.float64); head.eval()
    with torch.inference_mode():
        for s in range(0,len(c.metadata),batch_size):
            e=min(len(c.metadata),s+batch_size)
            hs,mask=collate(c,list(range(s,e)))
            hs={d:x.to(device=device,dtype=torch.float32,non_blocking=True) for d,x in hs.items()}
            v=head(hs,mask.to(device,non_blocking=True))['score'].detach().cpu().double().numpy()
            if not np.isfinite(v).all(): raise FloatingPointError('nonfinite residual-only score')
            out[s:e]=v
    return out


def run_paths(scale:str,dataset:str,seed:int)->dict[str,Path]:
    root=R1_ROOT/'checkpoints'/'residual_only'/scale/dataset/f'seed_{seed}'
    return {'root':root,'best':root/'best.pt','last':root/'last.pt',
            'result':root/'run_result.json',
            'log':R1_ROOT/'logs'/'residual_only'/f'{scale}_{dataset}_seed_{seed}.jsonl'}


def write_history(path:Path,rows:list[dict[str,Any]]):
    base.atomic_text(path,''.join(json.dumps(x,sort_keys=True,allow_nan=False)+'\n' for x in rows))


def payload(head,opt,scale,dataset,seed,epoch,history,best_epoch,best_macro,best_micro,stale):
    return {'schema_version':'CL_LDSV_RESIDUAL_ONLY_CKPT_V1','stage':'CL-LDSV-EXP-RESIDUAL-ONLY',
            'method':'residual_only','scale':scale,'dataset':dataset,'seed':seed,
            'backbone':SPECS[scale]['label'],'hidden_size':SPECS[scale]['hidden_size'],
            'depths':list(DEPTHS),'endpoint_only':False,'cross_layer_residual_only':True,'exploratory_post_state_controls':True,'epoch':epoch,
            'head_state_dict':head.state_dict(),'optimizer_state_dict':opt.state_dict(),
            'history':history,'best_epoch':best_epoch,'best_val_pair_macro':best_macro,
            'best_val_pair_micro':best_micro,'stale_epochs':stale,
            'selection_metric':'val_pair_macro','tie_break':'earliest_epoch',
            'protocol_sha256':base.sha256_file(PROTOCOL),'evaluation_split':'val',
            'test_accessed':False}


def train_one(scale:str,dataset:str,seed:int)->dict[str,Any]:
    paths=run_paths(scale,dataset,seed)
    protocol_sha=base.sha256_file(PROTOCOL)
    if paths['result'].is_file():
        x=json.loads(paths['result'].read_text())
        if x.get('status')=='PASS' and x.get('protocol_sha256')==protocol_sha:
            print(f'SKIP {scale}/{dataset}/seed={seed}',flush=True); return x
        raise RuntimeError(f'inconsistent existing result {paths["result"]}')
    tc=cache(scale,dataset,'train'); vc=cache(scale,dataset,'val')
    spec=SPECS[scale]
    for c,split in ((tc,'train'),(vc,'val')):
        if c.hidden_size!=spec['hidden_size'] or len(c.metadata)!=base.EXPECTED_COUNTS[(dataset,split)]:
            raise RuntimeError(f'cache gate fail {scale}/{dataset}/{split}')
        base.validate_identity(c.caches[21],dataset,split)
    train_pairs,train_stats=base.build_pairs(tc.metadata,seed)
    val_pairs,val_stats=base.build_pairs(vc.metadata,seed)
    device=torch.device('cuda:0'); base.seed_everything(seed)
    head=ResidualOnlyHead(tc.hidden_size).to(device,dtype=torch.float32)
    opt=torch.optim.AdamW(head.parameters(),lr=LR,weight_decay=WD)
    history=[]; best_epoch=0; best_macro=-math.inf; best_micro=-math.inf; stale=0
    paths['root'].mkdir(parents=True,exist_ok=True)
    for epoch in range(1,MAX_EPOCHS+1):
        shuffled=list(train_pairs); random.Random(seed+epoch*1_000_003).shuffle(shuffled)
        head.train(); loss_sum=0.0; count=0; t0=time.monotonic()
        for s in range(0,len(shuffled),PAIR_BATCH):
            batch=shuffled[s:s+PAIR_BATCH]
            rows=[p for p,_n,_k in batch]+[n for _p,n,_k in batch]
            hs,mask=collate(tc,rows); n=len(batch)
            hs={d:x.to(device=device,dtype=torch.float32,non_blocking=True) for d,x in hs.items()}
            opt.zero_grad(set_to_none=True)
            scores=head(hs,mask.to(device,non_blocking=True))['score']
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
        print(f'RESIDUALONLY {scale}/{dataset}/seed={seed} epoch={epoch} val={macro:.6f}',flush=True)
        if stale>=PATIENCE: break
        torch.cuda.empty_cache()
    best=torch.load(paths['best'],map_location='cpu',weights_only=False)
    rec={'status':'PASS','schema_version':'CL_LDSV_RESIDUAL_ONLY_RUN_V1',
         'stage':'CL-LDSV-EXP-RESIDUAL-ONLY','method':'residual_only',
         'scale':scale,'dataset':dataset,'seed':seed,'backbone':SPECS[scale]['label'],
         'depths':list(DEPTHS),'endpoint_only':False,'cross_layer_residual_only':True,'exploratory_post_state_controls':True,
         'trainable_parameters':trainable_parameter_count(head),
         'train_pairs':train_stats,'validation_pairs':val_stats,
         'epochs_completed':len(history),'best_epoch':best_epoch,
         'best_val_pair_macro':best_macro,'best_val_pair_micro':best_micro,
         'best_checkpoint':str(paths['best']),'best_checkpoint_sha256':base.sha256_file(paths['best']),
         'last_checkpoint':str(paths['last']),'last_checkpoint_sha256':base.sha256_file(paths['last']),
         'protocol_sha256':protocol_sha,'evaluation_split':'val','test_accessed':False,
         'wall_seconds':sum(float(x['epoch_wall_seconds']) for x in history)}
    if int(best['best_epoch'])!=best_epoch: raise RuntimeError('best checkpoint mismatch')
    base.atomic_json(paths['result'],rec); return rec


def train_all():
    protocol_sha=base.sha256_file(PROTOCOL); rows=[]
    common.atomic_json(R1_ROOT/'status'/'residual_only.json',
        {'stage':'CL-LDSV-EXP-RESIDUAL-ONLY','status':'RUNNING','phase':'TRAIN_VAL',
         'completed_runs':0,'logical_runs':12,'test_accessed':False,'protocol_sha256':protocol_sha})
    for scale in SCALES:
        for dataset in TRAIN_DATASETS:
            for seed in SEEDS:
                rows.append(train_one(scale,dataset,seed))
                common.atomic_json(R1_ROOT/'status'/'residual_only.json',
                    {'stage':'CL-LDSV-EXP-RESIDUAL-ONLY','status':'RUNNING','phase':'TRAIN_VAL',
                     'completed_runs':len(rows),'logical_runs':12,'current_scale':scale,
                     'current_dataset':dataset,'current_seed':seed,'test_accessed':False,
                     'protocol_sha256':protocol_sha})
    if len(rows)!=12 or any(x.get('status')!='PASS' for x in rows):
        raise RuntimeError('Residual-only train/val incomplete')
    manifest={'status':'FROZEN','schema_version':'CL_LDSV_RESIDUAL_ONLY_SELECTION_V1',
              'stage':'CL-LDSV-EXP-RESIDUAL-ONLY','created_utc':base.utc_now(),
              'method':'residual_only','depths':list(DEPTHS),'endpoint_only':False,'cross_layer_residual_only':True,'exploratory_post_state_controls':True,
              'architecture':'shared proj d->128 + LN; residuals 14->21 and 21->28; shared phi 128->32 ReLU; per-stream mean/std; concat 128; MLP 128->96->1',
              'seeds':list(SEEDS),'train_datasets':list(TRAIN_DATASETS),
              'svamp_rule':'same-scale GSM8K checkpoint','test_accessed':False,
              'selection_metric':'val_pair_macro','tie_break':'earliest_epoch',
              'protocol_sha256':protocol_sha,
              'runs':[{'scale':x['scale'],'dataset':x['dataset'],'seed':x['seed'],
                       'best_epoch':x['best_epoch'],'best_val_pair_macro':x['best_val_pair_macro'],
                       'best_checkpoint':x['best_checkpoint'],
                       'best_checkpoint_sha256':x['best_checkpoint_sha256']} for x in rows]}
    mp=R1_ROOT/'manifests'/'RESIDUAL_ONLY'/'selection_frozen.json'
    base.atomic_json(mp,manifest)
    common.atomic_json(R1_ROOT/'status'/'residual_only.json',
        {'stage':'CL-LDSV-EXP-RESIDUAL-ONLY','status':'FROZEN','phase':'SELECTION_FROZEN',
         'detail':'12/12 train-val runs complete','selection_manifest':str(mp),
         'selection_sha256':base.sha256_file(mp),'test_accessed':False})
    print('RESIDUALONLY_SELECTION_FROZEN',flush=True)


def source_family(dataset:str)->str:
    return 'gsm8k' if dataset in ('gsm8k','svamp') else 'math'


def score_path(scale,dataset,seed):
    return R1_ROOT/'scores'/'residual_only'/scale/dataset/f'{dataset}_test__residual_only__seed_{seed}.jsonl'


def write_scores(path:Path,c,values:np.ndarray,scale,dataset,seed,ckpt:Path):
    header={'__metadata__':{'stage':'CL-LDSV-EXP-RESIDUAL-ONLY','method':'residual_only',
              'scale':scale,'dataset':dataset,'split':'test','seed':seed,'depths':list(DEPTHS),
              'endpoint_only':False,'cross_layer_residual_only':True,'exploratory_post_state_controls':True,'checkpoint':str(ckpt),
              'checkpoint_sha256':base.sha256_file(ckpt)}}
    lines=[json.dumps(header,sort_keys=True)]
    for m,v in zip(c.metadata,values):
        lines.append(json.dumps({'dataset':dataset,'split':'test','problem_id':m['problem_id'],
            'candidate_index':int(m['candidate_index']),'label':int(m['label']),
            'method':'residual_only','seed':seed,'score':float(v)},sort_keys=True))
    base.atomic_text(path,'\n'.join(lines)+'\n')


def eval_all():
    mp=R1_ROOT/'manifests'/'RESIDUAL_ONLY'/'selection_frozen.json'
    sel=json.loads(mp.read_text())
    if sel.get('status')!='FROZEN' or sel.get('test_accessed') is not False:
        raise RuntimeError('selection freeze gate failed')
    protocol_sha=base.sha256_file(PROTOCOL)
    if sel.get('protocol_sha256')!=protocol_sha: raise RuntimeError('protocol drift')
    common.atomic_json(R1_ROOT/'status'/'residual_only.json',
        {'stage':'CL-LDSV-EXP-RESIDUAL-ONLY','status':'RUNNING','phase':'TEST_EVAL',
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
                payload_ck=torch.load(ckpt,map_location='cpu',weights_only=False)
                head=ResidualOnlyHead(c.hidden_size).to(device,dtype=torch.float32)
                head.load_state_dict(payload_ck['head_state_dict'],strict=True)
                scores=score_all(c,head,device,batch_size=32 if scale=='1p5b' else 16)
                sp=score_path(scale,dataset,seed); write_scores(sp,c,scores,scale,dataset,seed,ckpt)
                metrics=common.compute_v2_metrics(scale,c.caches[21],scores)
                rec={'scale':scale,'dataset':dataset,'seed':seed,'source_family':fam,
                     'best_at_2':metrics['best_at_2'],'best_at_4':metrics['best_at_4'],
                     'best_at_8':metrics['best_at_8'],'best_at_full':metrics['best_at_full'],
                     'pair_macro':metrics['pair_macro'],'pair_micro':metrics['pair_micro'],
                     'auroc_candidate':metrics['auroc_candidate'],
                     'score_path':str(sp),'score_sha256':base.sha256_file(sp)}
                per.append(rec); cells+=1
                common.atomic_json(R1_ROOT/'status'/'residual_only.json',
                    {'stage':'CL-LDSV-EXP-RESIDUAL-ONLY','status':'RUNNING','phase':'TEST_EVAL',
                     'completed_cells':cells,'logical_cells':18,'current_scale':scale,
                     'current_dataset':dataset,'current_seed':seed,'test_accessed':True})
                print(f'RESIDUALONLY_TEST {scale}/{dataset}/seed={seed} Best8={metrics["best_at_8"]:.6f}',flush=True)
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
    out=R1_ROOT/'analysis'/'residual_only'; out.mkdir(parents=True,exist_ok=True)
    base.atomic_csv(out/'per_run_test.csv',list(per[0]),per)
    base.atomic_csv(out/'summary.csv',list(summary[0]),summary)
    lines=['# Cross-Layer Residual-Only Exploratory Control','',
           'Cross-layer residual streams 14→21 and 21→28 at matched response-token positions; shared projection + shared residual map; no state, endpoint, within-layer difference, or gate.','',
           '| Scale | Dataset | Best@8 mean±SD | Pair-Macro | AUROC |',
           '|---|---|---:|---:|---:|']
    for r in summary:
        lines.append(f"| {r['scale']} | {r['dataset']} | {r['best_at_8_mean']:.6f} ± {r['best_at_8_sd']:.6f} | {r['pair_macro_mean']:.6f} | {r['auroc_mean']:.6f} |")
    report=R1_ROOT/'reports'/'RESIDUAL_ONLY.md'
    base.atomic_text(report,'\n'.join(lines)+'\n')
    manifest={'status':'PASS','schema_version':'CL_LDSV_RESIDUAL_ONLY_TEST_V1',
              'stage':'CL-LDSV-EXP-RESIDUAL-ONLY','completed_utc':base.utc_now(),
              'method':'residual_only','depths':list(DEPTHS),'endpoint_only':False,'cross_layer_residual_only':True,'exploratory_post_state_controls':True,
              'selection_manifest':str(mp),'selection_manifest_sha256':base.sha256_file(mp),
              'protocol_sha256':protocol_sha,'test_accessed':True,
              'run_rows':len(per),'summary_rows':len(summary),
              'report':str(report),'report_sha256':base.sha256_file(report)}
    tm=R1_ROOT/'manifests'/'RESIDUAL_ONLY'/'test_manifest.json'
    base.atomic_json(tm,manifest)
    common.atomic_json(R1_ROOT/'status'/'residual_only.json',
        {'stage':'CL-LDSV-EXP-RESIDUAL-ONLY','status':'PASS','phase':'COMPLETE',
         'completed_cells':18,'logical_cells':18,'test_accessed':True,
         'manifest':str(tm),'report':str(report)})
    print('RESIDUALONLY_TEST_PASS',flush=True)


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--mode',choices=('train','eval'),required=True)
    a=ap.parse_args()
    if a.mode=='train': train_all()
    else: eval_all()


if __name__=='__main__':
    main()

