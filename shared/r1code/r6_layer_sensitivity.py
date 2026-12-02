from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import statistics
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from r1code import r4_llama as base

V2_ROOT = Path('/root/autodl-tmp/SGLDSV_REDO')
R1_ROOT = Path('/root/autodl-tmp/SGLDSV_REDO_R1')
MODEL_ROOT = Path('/root/autodl-tmp/SGLDSV_MODELS')
PROTOCOL_SHA = base.PROTOCOL_SHA
SUBSETS_SHA = base.SUBSETS_SHA
METHODS = base.METHODS
SEEDS = base.SEEDS
DEPTHS = (7, 14, 21, 28)
DATASETS = ('gsm8k', 'math')
LR = base.LEARNING_RATE
WD = base.WEIGHT_DECAY
PAIR_BATCH = base.PAIR_BATCH_SIZE
MAX_EPOCHS = base.MAX_EPOCHS
PATIENCE = base.PATIENCE
GRAD_CLIP = base.GRADIENT_CLIP
EXPECTED_COUNTS = base.EXPECTED_COUNTS
LOGICAL_RUNS = len(DEPTHS) * len(METHODS) * len(DATASETS) * len(SEEDS)

SPECS = {
    'gsm8k': {'scale':'1p5b','label':'Qwen2.5-Math-1.5B','hidden_size':1536,
              'r3_namespace':'qwen25math_multidepth_1p5b','v2_namespace':'qwen25math_1p5b'},
    'math': {'scale':'7b','label':'Qwen2.5-Math-7B','hidden_size':3584,
             'r3_namespace':'qwen25math_multidepth_7b','v2_namespace':'qwen25math_7b'},
}

class Cache:
    """Read-only adapter for both R3 response_hidden and V2 legacy layer21 caches."""
    def __init__(self, group_dir: Path, expected_depth: int):
        self.group_dir = group_dir
        mp = group_dir / 'cache_manifest.json'
        self.manifest = json.loads(mp.read_text(encoding='utf-8'))
        if self.manifest.get('status') != 'PASS' or self.manifest.get('dtype') != 'float16':
            raise RuntimeError(f'invalid cache manifest: {mp}')
        kind = self.manifest.get('kind')
        if expected_depth == 21:
            if kind != 'layer21':
                raise RuntimeError(f'block21 must be V2 layer21 reference: {mp}')
        else:
            if kind != 'response_hidden' or int(self.manifest.get('readout_block_one_based', -1)) != expected_depth:
                raise RuntimeError(f'R3 block mismatch depth={expected_depth}: {mp}')
        shape = self.manifest.get('shape')
        if not isinstance(shape, list) or len(shape) != 2:
            raise RuntimeError(f'cache shape invalid: {mp}')
        self.total_tokens = int(shape[0])
        self.hidden_size = int(shape[1])
        self.candidate_count = int(self.manifest['candidate_count'])
        if int(self.manifest['total_response_tokens']) != self.total_tokens:
            raise RuntimeError(f'token total mismatch: {mp}')
        self.offsets = np.load(group_dir/'offsets.npy', allow_pickle=False, mmap_mode='r')
        self.metadata = [json.loads(x) for x in (group_dir/'candidate_meta.jsonl').read_text(encoding='utf-8').splitlines() if x]
        if self.offsets.shape != (self.candidate_count + 1,) or len(self.metadata) != self.candidate_count:
            raise RuntimeError(f'cache row mismatch: {group_dir}')
        self.hidden = np.memmap(group_dir/'hidden.f16.mmap', dtype=np.dtype('<f2'), mode='r', shape=(self.total_tokens,self.hidden_size))
        self.lengths = np.diff(self.offsets).astype(np.int64)
        if np.any(self.lengths <= 0):
            raise RuntimeError(f'empty response sequence: {group_dir}')

    def sequence(self, row: int) -> np.ndarray:
        a,b = int(self.offsets[row]), int(self.offsets[row+1])
        return np.asarray(self.hidden[a:b])


def cache_dir(dataset: str, split: str, depth: int) -> Path:
    if split not in ('train','val'):
        raise RuntimeError(f'R6 forbids non-train/val split: {split}')
    spec = SPECS[dataset]
    if depth == 21:
        return V2_ROOT/'caches'/spec['v2_namespace']/f'{dataset}_{split}'
    return R1_ROOT/'caches'/spec['r3_namespace']/f'block_{depth:02d}'/f'{dataset}_{split}'


def run_paths(dataset: str, depth: int, method: str, seed: int) -> dict[str, Path]:
    root = R1_ROOT/'checkpoints'/'r6_layer_sensitivity'/SPECS[dataset]['scale']/f'block_{depth:02d}'/dataset/method/f'seed_{seed}'
    return {'root':root,'best':root/'best.pt','last':root/'last.pt','result':root/'run_result.json',
            'log':R1_ROOT/'logs'/'r6_train'/SPECS[dataset]['scale']/f'block_{depth:02d}'/f'{dataset}_{method}_seed_{seed}.jsonl'}


def write_history(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    base.atomic_text(path, ''.join(json.dumps(r, ensure_ascii=False, sort_keys=True, allow_nan=False)+'\n' for r in rows))


def checkpoint_payload(head, optimizer, dataset, depth, method, seed, epoch, history, best_epoch, best_macro, best_micro, stale):
    spec=SPECS[dataset]
    return {'schema_version':'SGLDSV_R6_LAYER_SENSITIVITY_CHECKPOINT_V1','stage':'R-6','condition':'validation-only layer sensitivity',
            'backbone':spec['label'],'scale':spec['scale'],'hidden_size':spec['hidden_size'],'dataset':dataset,'depth':depth,
            'method':method,'seed':seed,'epoch':epoch,'head_state_dict':head.state_dict(),'optimizer_state_dict':optimizer.state_dict(),
            'history':history,'best_epoch':best_epoch,'best_val_pair_macro':best_macro,'best_val_pair_micro':best_micro,
            'stale_epochs':stale,'protocol_sha256':PROTOCOL_SHA,'selection_metric':'val_pair_macro','tie_break':'earliest_epoch',
            'layer_reselection_performed':False,'evaluation_split':'val'}


def finalize(paths, state, dataset, depth, method, seed, train_stats, val_stats):
    best=torch.load(paths['best'],map_location='cpu',weights_only=False)
    if int(best['epoch']) != int(state['best_epoch']): raise RuntimeError('best checkpoint epoch mismatch')
    rec={'status':'PASS','schema_version':'SGLDSV_R6_LAYER_SENSITIVITY_RUN_V1','stage':'R-6','condition':'validation-only layer sensitivity',
         'backbone':SPECS[dataset]['label'],'scale':SPECS[dataset]['scale'],'dataset':dataset,'depth':depth,'method':method,'seed':seed,
         'trainable_parameters':state['parameter_count'],'train_pairs':train_stats,'validation_pairs':val_stats,
         'epochs_completed':len(state['history']),'best_epoch':state['best_epoch'],'best_val_pair_macro':state['best_macro'],
         'best_val_pair_micro':state['best_micro'],'final_lambda':state['history'][-1].get('lambda'),
         'wall_seconds':sum(float(x['epoch_wall_seconds']) for x in state['history']),'early_stopped':len(state['history'])<MAX_EPOCHS,
         'protocol_sha256':PROTOCOL_SHA,'evaluation_split':'val','test_accessed':False,'layer_reselection_performed':False,
         'best_checkpoint':str(paths['best']),'best_checkpoint_sha256':base.sha256_file(paths['best']),
         'last_checkpoint':str(paths['last']),'last_checkpoint_sha256':base.sha256_file(paths['last']),
         'log_path':str(paths['log']),'log_sha256':base.sha256_file(paths['log']),'nan_count':0}
    base.atomic_json(paths['result'],rec); return rec


def train_group(dataset: str, depth: int, seed: int) -> list[dict[str,Any]]:
    spec=SPECS[dataset]
    train_cache=Cache(cache_dir(dataset,'train',depth),depth); val_cache=Cache(cache_dir(dataset,'val',depth),depth)
    for cache,split in ((train_cache,'train'),(val_cache,'val')):
        if cache.hidden_size != spec['hidden_size'] or len(cache.metadata) != EXPECTED_COUNTS[(dataset,split)]:
            raise RuntimeError(f'cache gate fail {dataset}/block{depth}/{split}')
        base.validate_identity(cache,dataset,split)
    train_pairs,train_stats=base.build_pairs(train_cache.metadata,seed); val_pairs,val_stats=base.build_pairs(val_cache.metadata,seed)
    device=torch.device('cuda:0'); states={}; results=[]
    for method in METHODS:
        paths=run_paths(dataset,depth,method,seed)
        if paths['result'].is_file():
            r=json.loads(paths['result'].read_text())
            if r.get('status')=='PASS' and r.get('protocol_sha256')==PROTOCOL_SHA and r.get('depth')==depth and paths['best'].is_file() and r.get('best_checkpoint_sha256')==base.sha256_file(paths['best']):
                print(f'SKIP completed block={depth}/{dataset}/{method}/seed={seed}',flush=True); results.append(r); continue
            raise RuntimeError(f'inconsistent existing R6 result {paths["result"]}')
        base.seed_everything(seed)
        head=base.create_head(method,d=spec['hidden_size']).to(device=device,dtype=torch.float32)
        opt=torch.optim.AdamW(head.parameters(),lr=LR,weight_decay=WD)
        st={'head':head,'optimizer':opt,'history':[],'best_epoch':0,'best_macro':-math.inf,'best_micro':-math.inf,
            'stale':0,'next_epoch':1,'parameter_count':base.trainable_parameter_count(head),'paths':paths}
        if paths['last'].is_file():
            ck=torch.load(paths['last'],map_location='cpu',weights_only=False)
            expected=(dataset,depth,method,seed,spec['hidden_size'],PROTOCOL_SHA)
            observed=(ck.get('dataset'),ck.get('depth'),ck.get('method'),ck.get('seed'),ck.get('hidden_size'),ck.get('protocol_sha256'))
            if observed != expected: raise RuntimeError(f'incompatible resume {paths["last"]}')
            head.load_state_dict(ck['head_state_dict']); opt.load_state_dict(ck['optimizer_state_dict'])
            st.update(history=list(ck['history']),best_epoch=int(ck['best_epoch']),best_macro=float(ck['best_val_pair_macro']),
                      best_micro=float(ck['best_val_pair_micro']),stale=int(ck['stale_epochs']),next_epoch=int(ck['epoch'])+1)
            if not paths['best'].is_file(): raise RuntimeError('resume missing best checkpoint')
            print(f'RESUME block={depth}/{dataset}/{method}/seed={seed} epoch={st["next_epoch"]}',flush=True)
        states[method]=st
    for m,st in list(states.items()):
        if st['stale']>=PATIENCE or st['next_epoch']>MAX_EPOCHS:
            results.append(finalize(st['paths'],st,dataset,depth,m,seed,train_stats,val_stats)); del states[m]
    for epoch in range(1,MAX_EPOCHS+1):
        active=[m for m,s in states.items() if s['next_epoch']==epoch and s['stale']<PATIENCE]
        if not active: continue
        shuffled=list(train_pairs); random.Random(seed+epoch*1_000_003).shuffle(shuffled); t0=time.monotonic()
        loss_sums={m:0.0 for m in active}; pair_counts={m:0 for m in active}
        for m in active: states[m]['head'].train()
        for start in range(0,len(shuffled),PAIR_BATCH):
            batch=shuffled[start:start+PAIR_BATCH]; rows=[p for p,n,k in batch]+[n for p,n,k in batch]
            H,mask=base.collate(train_cache,rows); H=H.to(device=device,dtype=torch.float32); mask=mask.to(device=device); n=len(batch)
            for m in active:
                st=states[m]; st['optimizer'].zero_grad(set_to_none=True); out=st['head'](H,mask); values=out['score']
                loss=F.softplus(-(values[:n]-values[n:])).mean()
                if not bool(torch.isfinite(loss)): raise FloatingPointError('nonfinite loss')
                loss.backward(); grad=torch.nn.utils.clip_grad_norm_(st['head'].parameters(),GRAD_CLIP)
                if not bool(torch.isfinite(grad)): raise FloatingPointError('nonfinite grad')
                st['optimizer'].step(); loss_sums[m]+=float(loss.detach().cpu())*n; pair_counts[m]+=n
            del H,mask
        val_scores,val_gates=base.score_heads(val_cache,{m:states[m]['head'] for m in active},device,batch_size=64,capture_gates=True)
        elapsed=time.monotonic()-t0
        for m in active:
            st=states[m]; macro,micro=base.pair_metrics_selection(val_scores[m],val_pairs); train_loss=loss_sums[m]/pair_counts[m]
            rec={'dataset':dataset,'depth':depth,'method':m,'seed':seed,'epoch':epoch,'train_loss':train_loss,'val_pair_macro':macro,'val_pair_micro':micro,
                 'lambda':float(st['head'].lambda_local.detach().cpu()) if base.has_trainable_lambda(st['head']) else None,
                 'lr':LR,'epoch_wall_seconds':elapsed,'diagnostics':val_gates.get(m,{})}
            st['history'].append(rec); improved=macro>st['best_macro']
            if improved: st['best_epoch']=epoch; st['best_macro']=macro; st['best_micro']=micro; st['stale']=0
            else: st['stale']+=1
            payload=checkpoint_payload(st['head'],st['optimizer'],dataset,depth,m,seed,epoch,st['history'],st['best_epoch'],st['best_macro'],st['best_micro'],st['stale'])
            base.atomic_torch(st['paths']['last'],payload)
            if improved: base.atomic_torch(st['paths']['best'],payload)
            write_history(st['paths']['log'],st['history']); st['next_epoch']=epoch+1
            print(f'EPOCH block={depth} {dataset}/{m}/seed={seed} {epoch}/{MAX_EPOCHS} loss={train_loss:.8f} val_macro={macro:.8f}',flush=True)
        for m in list(active):
            st=states[m]
            if st['stale']>=PATIENCE or epoch==MAX_EPOCHS:
                if st['stale']>=PATIENCE: print(f'EARLY_STOP block={depth} {dataset}/{m}/seed={seed} stale={st["stale"]}',flush=True)
                results.append(finalize(st['paths'],st,dataset,depth,m,seed,train_stats,val_stats)); del states[m]
        torch.cuda.empty_cache()
    if states or len(results)!=4: raise RuntimeError(f'unfinished/missing results {dataset}/block{depth}/seed{seed}')
    return results


def r3_manifest() -> dict[str,Any]:
    p=R1_ROOT/'manifests'/'R3'/'extraction_manifest.json'
    if not p.is_file(): raise RuntimeError('R3 extraction manifest missing')
    x=json.loads(p.read_text())
    if x.get('status')!='PASS' or x.get('gate')!='R3_MULTIDEPTH_TRAINVAL_PASS' or x.get('cache_manifest_count')!=24:
        raise RuntimeError('R3 extraction not accepted')
    return x


def preflight() -> dict[str,Any]:
    if LOGICAL_RUNS != 96: raise RuntimeError(f'R6 arithmetic fail {LOGICAL_RUNS}')
    if base.sha256_file(V2_ROOT/'configs'/'protocol_frozen.json')!=PROTOCOL_SHA: raise RuntimeError('protocol hash drift')
    if base.sha256_file(V2_ROOT/'analysis'/'frozen_subsets.json')!=SUBSETS_SHA: raise RuntimeError('subsets hash drift')
    r3=r3_manifest(); refs={(r['scale'],r['dataset'],r['split']):r for r in r3.get('v2_block21_references',[])}
    if len(refs)!=8: raise RuntimeError('R3 block21 reference count != 8')
    cache_records=[]
    for dataset in DATASETS:
        spec=SPECS[dataset]
        for depth in DEPTHS:
            for split in ('train','val'):
                p=cache_dir(dataset,split,depth); c=Cache(p,depth)
                if c.hidden_size!=spec['hidden_size'] or len(c.metadata)!=EXPECTED_COUNTS[(dataset,split)]: raise RuntimeError(f'cache gate {dataset}/{depth}/{split}')
                base.validate_identity(c,dataset,split)
                mp=p/'cache_manifest.json'; record={'dataset':dataset,'scale':spec['scale'],'depth':depth,'split':split,'path':str(mp),'sha256':base.sha256_file(mp),'candidate_count':len(c.metadata)}
                if depth==21:
                    ref=refs.get((spec['scale'],dataset,split))
                    if not ref or Path(ref['path'])!=mp or ref['sha256']!=record['sha256']: raise RuntimeError(f'block21 reference mismatch {dataset}/{split}')
                    record['source']='V2_READONLY_REFERENCE'
                else: record['source']='R3_CACHE'
                cache_records.append(record)
    forbidden=list((R1_ROOT/'caches').glob('qwen25math_multidepth_*/block_21'))
    if forbidden: raise RuntimeError(f'forbidden R1 block21 copies: {forbidden}')
    if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
    before={'stage':'R-6','condition':'validation-only layer sensitivity','created_utc':base.utc_now(),'status':'PASS',
            'logical_runs':LOGICAL_RUNS,'depths':list(DEPTHS),'methods':list(METHODS),'datasets':list(DATASETS),'seeds':list(SEEDS),
            'evaluation_split':'val','layer_reselection_performed':False,'test_accessed':False,'block21_mode':'V2_READONLY_REFERENCE',
            'protocol_sha256':PROTOCOL_SHA,'frozen_subsets_sha256':SUBSETS_SHA,'v2':base.metadata_snapshot(V2_ROOT),'models':base.metadata_snapshot(MODEL_ROOT),
            'cache_inputs':cache_records,'free_gib':shutil.disk_usage(R1_ROOT).free/2**30,'gpu':torch.cuda.get_device_name(0)}
    base.atomic_json(R1_ROOT/'status'/'r6_preflight.json',before)
    base.atomic_json(R1_ROOT/'status'/'r6_status.json',{'stage':'R-6','status':'RUNNING','phase':'training-val','detail':'R6_LAYER_SENSITIVITY_RUNNING','updated_utc':base.utc_now()})
    print(f'R6_PREFLIGHT_PASS logical_runs={LOGICAL_RUNS} cache_inputs={len(cache_records)} block21_refs=4',flush=True)
    return before


def readonly_after(before: dict[str,Any]) -> dict[str,Any]:
    after={'stage':'R-6','condition':'validation-only layer sensitivity','created_utc':base.utc_now(),'v2':base.metadata_snapshot(V2_ROOT),'models':base.metadata_snapshot(MODEL_ROOT),
           'protocol_sha256':base.sha256_file(V2_ROOT/'configs'/'protocol_frozen.json'),'frozen_subsets_sha256':base.sha256_file(V2_ROOT/'analysis'/'frozen_subsets.json')}
    diff={k:{'before':before.get(k),'after':after.get(k)} for k in ('v2','models','protocol_sha256','frozen_subsets_sha256') if before.get(k)!=after.get(k)}
    after['unchanged']=not diff; after['differences']=diff; base.atomic_json(R1_ROOT/'status'/'r6_readonly_after.json',after)
    if diff: raise RuntimeError(f'R6 readonly guard fail {diff}')
    print('R6_READONLY_GUARD_PASS',flush=True); return after


def summarize() -> tuple[list[dict[str,Any]],list[dict[str,Any]]]:
    per=[]
    for dataset in DATASETS:
        for depth in DEPTHS:
            for method in METHODS:
                for seed in SEEDS:
                    p=run_paths(dataset,depth,method,seed)['result']; r=json.loads(p.read_text())
                    if r.get('status')!='PASS': raise RuntimeError(f'run not PASS {p}')
                    per.append({'backbone':SPECS[dataset]['label'],'dataset':dataset,'depth':depth,'method':method,'seed':seed,
                                'best_epoch':int(r['best_epoch']),'val_pair_macro':float(r['best_val_pair_macro']),'val_pair_micro':float(r['best_val_pair_micro'])})
    if len(per)!=96: raise RuntimeError(f'per-run rows {len(per)} !=96')
    summary=[]
    for dataset in DATASETS:
        for depth in DEPTHS:
            for method in METHODS:
                rows=[r for r in per if r['dataset']==dataset and r['depth']==depth and r['method']==method]
                vals=[r['val_pair_macro'] for r in rows]
                seedmap={int(r['seed']):float(r['val_pair_macro']) for r in rows}
                summary.append({'backbone':SPECS[dataset]['label'],'dataset':dataset,'depth':depth,'method':method,'n':3,
                                'seed_42':seedmap[42],'seed_123':seedmap[123],'seed_456':seedmap[456],
                                'val_pair_macro_mean':statistics.mean(vals),'val_pair_macro_std':statistics.stdev(vals)})
    if len(summary)!=32: raise RuntimeError('summary rows !=32')
    out=R1_ROOT/'analysis'/'r6_layer_sensitivity'; base.atomic_csv(out/'per_run_val_pair_macro.csv',list(per[0]),per); base.atomic_csv(out/'summary_val_pair_macro.csv',list(summary[0]),summary)
    return per,summary


def render_report(summary: Sequence[dict[str,Any]]) -> str:
    lines=['# Stage R-6 · Validation-only layer sensitivity','',
           '> OVERALL_STATUS: **R6_LAYER_SENSITIVITY_96RUN_PASS**','',
           '## Scope','',
           '- Depths: `{7,14,21,28}`.','- Heads: ORM / LDSV / Delta-Gated-LDSV / SG-LDSV.',
           '- Datasets: GSM8K and MATH only.','- Seeds: 42 / 123 / 456.',
           '- Logical grid: 4 depths × 4 heads × 2 datasets × 3 seeds = **96 runs**.',
           '- Training uses the corresponding train cache; evaluation/checkpointing uses **validation only**.',
           '- Test access/scoring: **NO**.','- Layer reselection/adoption: **NO**; this stage reports sensitivity only.',
           '- Block 21: **V2 read-only reference**; no R1 block-21 cache copy.',
           '- Blocks 7/14/28: R-3 train+val caches.','- Checkpoint metric: validation Pair-Macro; earliest epoch on ties.',
           '- Frozen V2 hyperparameters: AdamW lr=1e-3, weight decay=1e-4, pair batch=32, max epochs=5, patience=2, gradient clip=1.0, pair cap=256.',
           f'- Protocol SHA256: `{PROTOCOL_SHA}`','',
           '## Validation Pair-Macro summary (three seeds)','',
           '| Dataset | Depth | Head | Val Pair-Macro mean ± SD |','|---|---:|---|---:|']
    for r in summary:
        lines.append(f'| {r["dataset"]} | {r["depth"]} | {r["method"]} | {r["val_pair_macro_mean"]:.6f} ± {r["val_pair_macro_std"]:.6f} |')
    lines += ['', '## Audit notes','',
              '- No best depth is selected, promoted, or written back to any main result.',
              '- No test cache is an allowed input to the R-6 cache resolver.',
              '- The 21-depth rows are trained/evaluated directly against the accepted V2 layer-21 train/val caches by read-only reference.',
              '', 'OPEN_QUESTIONS: none.','']
    return '\n'.join(lines)


def append_index() -> None:
    p=R1_ROOT/'CODEBASE_INDEX.md'; text=p.read_text(encoding='utf-8'); marker='## R-6 validation-only layer sensitivity'
    if marker not in text:
        block=f'''\n{marker}\n\n| Path | Role | Entry | Inputs | Outputs | Dependencies | Status |\n|---|---|---|---|---|---|---|\n| `r1code/r6_layer_sensitivity.py` | 96-run depth sensitivity; val-only; no depth reselection | `python -m r1code.r6_layer_sensitivity --run` | R3 blocks 7/14/28 + V2 block21 train/val | checkpoints/r6_layer_sensitivity, analysis/r6_layer_sensitivity, reports/R6 | `r1code.r4_llama` | R-6 implementation |\n| `start_r6_layer_sensitivity_96runs.sh` | Guarded/queued R-6 launcher | `bash start_r6_layer_sensitivity_96runs.sh` | R-6 module + shared GPU lock | logs/r6_layer_sensitivity.log, status/R6 | bash, flock | R-6 implementation |\n'''
        base.atomic_text(p,text+block)


def run_all() -> None:
    started=time.monotonic(); before=preflight(); results=[]
    for depth in DEPTHS:
        for dataset in DATASETS:
            for seed in SEEDS:
                results.extend(train_group(dataset,depth,seed))
                passed=sum(1 for r in results if r.get('status')=='PASS')
                base.atomic_json(R1_ROOT/'status'/'r6_status.json',{'stage':'R-6','status':'RUNNING','phase':'training-val','detail':'R6_LAYER_SENSITIVITY_RUNNING',
                                'completed_runs':passed,'logical_runs':96,'current_depth':depth,'current_dataset':dataset,'current_seed':seed,'updated_utc':base.utc_now()})
    if len(results)!=96: raise RuntimeError(f'training results {len(results)} !=96')
    per,summary=summarize(); report=render_report(summary); rp=R1_ROOT/'reports'/'R6'/'STAGE_REPORT_R6.md'; base.atomic_text(rp,report)
    after=readonly_after(before); r3=r3_manifest()
    refs=[r for r in r3['v2_block21_references'] if r['dataset'] in DATASETS and r['split'] in ('train','val') and r['scale']==SPECS[r['dataset']]['scale']]
    stage={'status':'PASS','schema_version':'SGLDSV_R6_LAYER_SENSITIVITY_STAGE_V1','stage':'R-6','condition':'validation-only layer sensitivity',
           'completed_utc':base.utc_now(),'logical_runs':96,'per_run_rows':len(per),'summary_rows':len(summary),'depths':list(DEPTHS),'methods':list(METHODS),
           'datasets':list(DATASETS),'seeds':list(SEEDS),'evaluation_split':'val','test_accessed':False,'test_score_files':0,'layer_reselection_performed':False,
           'block21_mode':'V2_READONLY_REFERENCE','block21_references':refs,'protocol_sha256':PROTOCOL_SHA,'readonly_after':after,
           'report_path':str(rp),'report_sha256':base.sha256_file(rp),'summary_path':str(R1_ROOT/'analysis'/'r6_layer_sensitivity'/'summary_val_pair_macro.csv'),
           'wall_seconds':time.monotonic()-started}
    base.atomic_json(R1_ROOT/'manifests'/'R6'/'stage_manifest.json',stage); append_index()
    base.atomic_json(R1_ROOT/'status'/'r6_status.json',{'stage':'R-6','status':'PASS','phase':'complete','detail':'R6_LAYER_SENSITIVITY_96RUN_PASS',
                    'completed_runs':96,'logical_runs':96,'updated_utc':base.utc_now(),'report':str(rp),'stage_manifest':str(R1_ROOT/'manifests'/'R6'/'stage_manifest.json')})
    print('R6_LAYER_SENSITIVITY_96RUN_PASS',flush=True); print(f'STAGE_REPORT={rp}',flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--preflight-only',action='store_true'); ap.add_argument('--run',action='store_true'); a=ap.parse_args()
    if a.preflight_only: preflight()
    elif a.run: run_all()
    else: ap.error('choose --preflight-only or --run')
