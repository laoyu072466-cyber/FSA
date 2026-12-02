from __future__ import annotations

import argparse
import json
import math
import os
import random
import statistics
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from r1code import r4_llama as base
from r1code import r6_layer_sensitivity as r6
from vfrm.heads import EndpointMLP, trainable_parameter_count

V2_ROOT = Path('/root/autodl-tmp/SGLDSV_REDO')
R1_ROOT = Path('/root/autodl-tmp/SGLDSV_REDO_R1')
MODEL_ROOT = Path('/root/autodl-tmp/SGLDSV_MODELS')
PROTOCOL_SHA = base.PROTOCOL_SHA
SUBSETS_SHA = base.SUBSETS_SHA
DEPTHS = (14, 21, 28)
DATASETS = ('gsm8k', 'math')
SEEDS = (42, 123, 456)
METHOD = 'cl_ldsv'
LOGICAL_RUNS = 6
LR = base.LEARNING_RATE
WD = base.WEIGHT_DECAY
PAIR_BATCH = base.PAIR_BATCH_SIZE
MAX_EPOCHS = base.MAX_EPOCHS
PATIENCE = base.PATIENCE
GRAD_CLIP = base.GRADIENT_CLIP
EXPECTED_COUNTS = base.EXPECTED_COUNTS
SPECS = r6.SPECS


class MultiCache:
    def __init__(self, dataset: str, split: str):
        if split not in ('train', 'val'):
            raise RuntimeError(f'CL-LDSV P0 forbids split: {split}')
        self.dataset = dataset
        self.split = split
        self.caches = {d: r6.Cache(r6.cache_dir(dataset, split, d), d) for d in DEPTHS}
        ref = self.caches[14]
        self.metadata = ref.metadata
        self.lengths = ref.lengths
        self.hidden_size = ref.hidden_size
        ref_offsets = np.asarray(ref.offsets)
        ref_ids = [(base.problem_key(x['problem_id']), int(x['candidate_index']), int(x['label'])) for x in ref.metadata]
        for depth in DEPTHS[1:]:
            c = self.caches[depth]
            ids = [(base.problem_key(x['problem_id']), int(x['candidate_index']), int(x['label'])) for x in c.metadata]
            if ids != ref_ids or not np.array_equal(np.asarray(c.offsets), ref_offsets):
                raise RuntimeError(f'cross-depth alignment mismatch {dataset}/{split}/depth{depth}')
            if c.hidden_size != self.hidden_size:
                raise RuntimeError('cross-depth hidden-size mismatch')

    def sequence(self, depth: int, row: int) -> np.ndarray:
        return self.caches[depth].sequence(row)


def collate_multi(cache: MultiCache, rows: Sequence[int]) -> tuple[dict[int, torch.Tensor], torch.Tensor]:
    lengths = [int(cache.lengths[row]) for row in rows]
    max_len = max(lengths)
    mask = torch.zeros((len(rows), max_len), dtype=torch.bool)
    values = {d: torch.zeros((len(rows), max_len, cache.hidden_size), dtype=torch.float32) for d in DEPTHS}
    for i, (row, length) in enumerate(zip(rows, lengths)):
        mask[i, :length] = True
        for depth in DEPTHS:
            arr = np.array(cache.sequence(depth, row), dtype=np.float32, copy=True)
            values[depth][i, :length] = torch.from_numpy(arr)
    return values, mask


class CLLDSVHead(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.proj = nn.Linear(d, 128, bias=False)
        self.proj_ln = nn.LayerNorm(128)
        self.phi_token = nn.Sequential(nn.Linear(128, 32), nn.ReLU())
        self.phi_depth = nn.Sequential(nn.Linear(128, 32), nn.ReLU())
        self.rho = nn.Sequential(nn.Linear(320, 96), nn.ReLU(), nn.Linear(96, 1))
        self.endpoint = EndpointMLP(d)
        self.lambda_local = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))

    def projected(self, h: torch.Tensor) -> torch.Tensor:
        return self.proj_ln(self.proj(h))

    @staticmethod
    def moments(content: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        weights = valid.float()
        denom = weights.sum(dim=1, keepdim=True).clamp_min(1.0)
        mean = (weights.unsqueeze(-1) * content).sum(dim=1) / denom
        centered = content - mean.unsqueeze(1)
        var = (weights.unsqueeze(-1) * centered.square()).sum(dim=1) / denom
        std = torch.sqrt(var + 1e-6)
        support = valid.any(dim=1, keepdim=True).float()
        return torch.cat([mean, std], dim=-1) * support

    def forward(self, hs: dict[int, torch.Tensor], mask: torch.Tensor) -> dict[str, torch.Tensor]:
        z = {d: self.projected(hs[d]) for d in DEPTHS}
        trans_mask = mask[:, 1:] & mask[:, :-1]
        blocks = []
        for depth in DEPTHS:
            delta = z[depth][:, 1:] - z[depth][:, :-1]
            blocks.append(self.moments(self.phi_token(delta), trans_mask))
        blocks.append(self.moments(self.phi_depth(z[21] - z[14]), mask))
        blocks.append(self.moments(self.phi_depth(z[28] - z[21]), mask))
        local = self.rho(torch.cat(blocks, dim=-1)).squeeze(-1)
        last_idx = mask.shape[1] - 1 - torch.flip(mask, dims=[1]).float().argmax(dim=1)
        row_idx = torch.arange(mask.shape[0], device=mask.device)
        endpoint = self.endpoint(hs[28][row_idx, last_idx]).squeeze(-1)
        score = endpoint + self.lambda_local * local
        return {'score': score, 'endpoint_score': endpoint, 'local_score': local,
                'lambda': self.lambda_local.expand_as(score)}


def run_paths(dataset: str, seed: int) -> dict[str, Path]:
    scale = SPECS[dataset]['scale']
    root = R1_ROOT/'checkpoints'/'cl_ldsv_p0'/scale/dataset/f'seed_{seed}'
    return {'root': root, 'best': root/'best.pt', 'last': root/'last.pt',
            'result': root/'run_result.json',
            'log': R1_ROOT/'logs'/'cl_ldsv_p0'/f'{scale}_{dataset}_seed_{seed}.jsonl'}


def write_history(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    text = ''.join(json.dumps(r, ensure_ascii=False, sort_keys=True, allow_nan=False)+'\n' for r in rows)
    base.atomic_text(path, text)


def checkpoint_payload(head, optimizer, dataset, seed, epoch, history, best_epoch, best_macro, best_micro, stale):
    return {
        'schema_version': 'SGLDSV_CL_LDSV_P0_CHECKPOINT_V1',
        'stage': 'CL-LDSV-P0', 'condition': 'validation-only cross-layer go/no-go',
        'dataset': dataset, 'scale': SPECS[dataset]['scale'], 'backbone': SPECS[dataset]['label'],
        'hidden_size': SPECS[dataset]['hidden_size'], 'depths': list(DEPTHS), 'method': METHOD,
        'seed': seed, 'epoch': epoch, 'head_state_dict': head.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(), 'history': history,
        'best_epoch': best_epoch, 'best_val_pair_macro': best_macro,
        'best_val_pair_micro': best_micro, 'stale_epochs': stale,
        'protocol_sha256': PROTOCOL_SHA, 'selection_metric': 'val_pair_macro',
        'tie_break': 'earliest_epoch', 'evaluation_split': 'val', 'test_accessed': False,
    }


def score_head(cache: MultiCache, head: CLLDSVHead, device: torch.device, batch_size: int = 32) -> np.ndarray:
    out = np.empty(len(cache.metadata), dtype=np.float64)
    head.eval()
    with torch.inference_mode():
        for start in range(0, len(cache.metadata), batch_size):
            end = min(len(cache.metadata), start + batch_size)
            hs, mask = collate_multi(cache, list(range(start, end)))
            hs = {d: h.to(device=device, dtype=torch.float32, non_blocking=True) for d, h in hs.items()}
            mask = mask.to(device=device, non_blocking=True)
            values = head(hs, mask)['score'].detach().cpu().to(torch.float64).numpy()
            if not np.isfinite(values).all():
                raise FloatingPointError('nonfinite CL-LDSV validation scores')
            out[start:end] = values
    return out


def finalize(paths, state, dataset, seed, train_stats, val_stats):
    best = torch.load(paths['best'], map_location='cpu', weights_only=False)
    if int(best['epoch']) != int(state['best_epoch']):
        raise RuntimeError('best checkpoint epoch mismatch')
    rec = {'status':'PASS','schema_version':'SGLDSV_CL_LDSV_P0_RUN_V1','stage':'CL-LDSV-P0',
           'condition':'validation-only cross-layer go/no-go','dataset':dataset,
           'scale':SPECS[dataset]['scale'],'backbone':SPECS[dataset]['label'],'depths':list(DEPTHS),
           'method':METHOD,'seed':seed,'trainable_parameters':state['parameter_count'],
           'train_pairs':train_stats,'validation_pairs':val_stats,'epochs_completed':len(state['history']),
           'best_epoch':state['best_epoch'],'best_val_pair_macro':state['best_macro'],
           'best_val_pair_micro':state['best_micro'],'final_lambda':state['history'][-1]['lambda'],
           'protocol_sha256':PROTOCOL_SHA,'evaluation_split':'val','test_accessed':False,
           'best_checkpoint':str(paths['best']),'best_checkpoint_sha256':base.sha256_file(paths['best'])}
    rec.update({'last_checkpoint':str(paths['last']),'last_checkpoint_sha256':base.sha256_file(paths['last']),
                'log_path':str(paths['log']),'log_sha256':base.sha256_file(paths['log']),
                'wall_seconds':sum(float(x['epoch_wall_seconds']) for x in state['history']),
                'early_stopped':len(state['history']) < MAX_EPOCHS,'nan_count':0})
    base.atomic_json(paths['result'], rec)
    return rec


def train_one(dataset: str, seed: int) -> dict[str, Any]:
    paths = run_paths(dataset, seed)
    if paths['result'].is_file():
        r = json.loads(paths['result'].read_text())
        if r.get('status') == 'PASS' and r.get('protocol_sha256') == PROTOCOL_SHA:
            print(f'SKIP completed {dataset}/seed={seed}', flush=True)
            return r
        raise RuntimeError(f'inconsistent existing result {paths["result"]}')
    train_cache = MultiCache(dataset, 'train')
    val_cache = MultiCache(dataset, 'val')
    spec = SPECS[dataset]
    for cache, split in ((train_cache,'train'),(val_cache,'val')):
        if cache.hidden_size != spec['hidden_size'] or len(cache.metadata) != EXPECTED_COUNTS[(dataset, split)]:
            raise RuntimeError(f'cache gate fail {dataset}/{split}')
        base.validate_identity(cache.caches[21], dataset, split)
    train_pairs, train_stats = base.build_pairs(train_cache.metadata, seed)
    val_pairs, val_stats = base.build_pairs(val_cache.metadata, seed)
    device = torch.device('cuda:0')
    base.seed_everything(seed)
    head = CLLDSVHead(spec['hidden_size']).to(device=device, dtype=torch.float32)
    opt = torch.optim.AdamW(head.parameters(), lr=LR, weight_decay=WD)
    state = {'head':head,'optimizer':opt,'history':[],'best_epoch':0,'best_macro':-math.inf,
             'best_micro':-math.inf,'stale':0,'next_epoch':1,
             'parameter_count':trainable_parameter_count(head),'paths':paths}
    if paths['last'].is_file():
        ck = torch.load(paths['last'], map_location='cpu', weights_only=False)
        expected = (dataset, seed, spec['hidden_size'], list(DEPTHS), PROTOCOL_SHA)
        observed = (ck.get('dataset'), ck.get('seed'), ck.get('hidden_size'), ck.get('depths'), ck.get('protocol_sha256'))
        if observed != expected:
            raise RuntimeError(f'incompatible resume {paths["last"]}')
        head.load_state_dict(ck['head_state_dict']); opt.load_state_dict(ck['optimizer_state_dict'])
        state.update(history=list(ck['history']), best_epoch=int(ck['best_epoch']),
                     best_macro=float(ck['best_val_pair_macro']), best_micro=float(ck['best_val_pair_micro']),
                     stale=int(ck['stale_epochs']), next_epoch=int(ck['epoch'])+1)
        if not paths['best'].is_file():
            raise RuntimeError('resume missing best checkpoint')
        print(f'RESUME {dataset}/seed={seed} epoch={state["next_epoch"]}', flush=True)
    if state['stale'] >= PATIENCE or state['next_epoch'] > MAX_EPOCHS:
        return finalize(paths, state, dataset, seed, train_stats, val_stats)
    for epoch in range(state['next_epoch'], MAX_EPOCHS + 1):
        shuffled = list(train_pairs)
        random.Random(seed + epoch * 1_000_003).shuffle(shuffled)
        head.train(); loss_sum = 0.0; pair_count = 0; t0 = time.monotonic()
        for start in range(0, len(shuffled), PAIR_BATCH):
            batch = shuffled[start:start+PAIR_BATCH]
            rows = [p for p, _n, _k in batch] + [n for _p, n, _k in batch]
            hs, mask = collate_multi(train_cache, rows)
            hs = {d:h.to(device=device, dtype=torch.float32, non_blocking=True) for d,h in hs.items()}
            mask = mask.to(device=device, non_blocking=True)
            n = len(batch); opt.zero_grad(set_to_none=True)
            scores = head(hs, mask)['score']
            loss = F.softplus(-(scores[:n] - scores[n:])).mean()
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError('nonfinite loss')
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(head.parameters(), GRAD_CLIP)
            if not bool(torch.isfinite(grad)):
                raise FloatingPointError('nonfinite grad')
            opt.step(); loss_sum += float(loss.detach().cpu()) * n; pair_count += n
            del hs, mask, scores, loss
        val_scores = score_head(val_cache, head, device, batch_size=32)
        macro, micro = base.pair_metrics_selection(val_scores, val_pairs)
        elapsed = time.monotonic() - t0
        rec = {'dataset':dataset,'method':METHOD,'seed':seed,'epoch':epoch,
               'train_loss':loss_sum/pair_count,'val_pair_macro':macro,'val_pair_micro':micro,
               'lambda':float(head.lambda_local.detach().cpu()),'lr':LR,
               'epoch_wall_seconds':elapsed}
        state['history'].append(rec)
        improved = macro > state['best_macro']
        if improved:
            state['best_epoch'] = epoch; state['best_macro'] = macro; state['best_micro'] = micro; state['stale'] = 0
        else:
            state['stale'] += 1
        payload = checkpoint_payload(head,opt,dataset,seed,epoch,state['history'],state['best_epoch'],
                                     state['best_macro'],state['best_micro'],state['stale'])
        base.atomic_torch(paths['last'], payload)
        if improved:
            base.atomic_torch(paths['best'], payload)
        write_history(paths['log'], state['history'])
        print(f'EPOCH {dataset}/cl_ldsv/seed={seed} {epoch}/{MAX_EPOCHS} '
              f'loss={rec["train_loss"]:.8f} val_macro={macro:.8f} val_micro={micro:.8f}', flush=True)
        if state['stale'] >= PATIENCE:
            print(f'EARLY_STOP {dataset}/seed={seed} stale={state["stale"]}', flush=True)
            break
        torch.cuda.empty_cache()
    return finalize(paths, state, dataset, seed, train_stats, val_stats)


def comparator_rows() -> list[dict[str, Any]]:
    rows = []
    for dataset in DATASETS:
        for seed in SEEDS:
            p = r6.run_paths(dataset, 28, 'sg_ldsv', seed)['result']
            if not p.is_file():
                raise RuntimeError(f'R6 comparator missing: {p}')
            x = json.loads(p.read_text())
            if x.get('status') != 'PASS' or x.get('test_accessed') is not False:
                raise RuntimeError(f'R6 comparator invalid: {p}')
            rows.append({'dataset':dataset,'seed':seed,
                         'r6_block28_sg_val_pair_macro':float(x['best_val_pair_macro']),
                         'source':str(p),'source_sha256':base.sha256_file(p)})
    return rows


def preflight() -> dict[str, Any]:
    if base.sha256_file(V2_ROOT/'configs'/'protocol_frozen.json') != PROTOCOL_SHA:
        raise RuntimeError('protocol hash drift')
    if base.sha256_file(V2_ROOT/'analysis'/'frozen_subsets.json') != SUBSETS_SHA:
        raise RuntimeError('frozen subsets hash drift')
    r3 = r6.r3_manifest()
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    cache_records = []
    for dataset in DATASETS:
        spec = SPECS[dataset]
        for split in ('train','val'):
            mc = MultiCache(dataset, split)
            if mc.hidden_size != spec['hidden_size'] or len(mc.metadata) != EXPECTED_COUNTS[(dataset, split)]:
                raise RuntimeError(f'preflight cache count/width mismatch {dataset}/{split}')
            for depth in DEPTHS:
                p = r6.cache_dir(dataset, split, depth)/'cache_manifest.json'
                cache_records.append({'dataset':dataset,'split':split,'depth':depth,
                                      'path':str(p),'sha256':base.sha256_file(p),
                                      'source':'V2_READONLY_REFERENCE' if depth == 21 else 'R3_CACHE'})
    forbidden = list((R1_ROOT/'caches').glob('qwen25math_multidepth_*/block_21'))
    if forbidden:
        raise RuntimeError(f'forbidden R1 block21 copies: {forbidden}')
    oq = (R1_ROOT/'OPEN_QUESTIONS_CL_LDSV_P0.md').read_text(encoding='utf-8')
    if 'APPROVED — CL-LDSV P0 APPROVED AS WRITTEN' not in oq:
        raise RuntimeError('CL-LDSV P0 approval record missing')
    comps = comparator_rows()
    before = {'stage':'CL-LDSV-P0','status':'PASS','created_utc':base.utc_now(),
              'condition':'validation-only cross-layer go/no-go','logical_runs':LOGICAL_RUNS,
              'datasets':list(DATASETS),'seeds':list(SEEDS),'depths':list(DEPTHS),
              'method':METHOD,'evaluation_split':'val','test_accessed':False,
              'layer_search_performed':False,'new_backbone_forward':False,
              'protocol_sha256':PROTOCOL_SHA,'frozen_subsets_sha256':SUBSETS_SHA,
              'v2':base.metadata_snapshot(V2_ROOT),'models':base.metadata_snapshot(MODEL_ROOT),
              'cache_inputs':cache_records,'r6_comparators':comps,
              'gpu':torch.cuda.get_device_name(0)}
    base.atomic_json(R1_ROOT/'status'/'cl_ldsv_p0_preflight.json', before)
    base.atomic_json(R1_ROOT/'status'/'cl_ldsv_p0_status.json',
                     {'stage':'CL-LDSV-P0','status':'RUNNING','phase':'training-val',
                      'detail':'CL_LDSV_P0_RUNNING','completed_runs':0,'logical_runs':6,
                      'updated_utc':base.utc_now()})
    print('CL_LDSV_P0_PREFLIGHT_PASS cache_inputs=12 block21_refs=4 logical_runs=6', flush=True)
    return before


def readonly_after(before: dict[str, Any]) -> dict[str, Any]:
    after = {'stage':'CL-LDSV-P0','created_utc':base.utc_now(),
             'v2':base.metadata_snapshot(V2_ROOT),'models':base.metadata_snapshot(MODEL_ROOT),
             'protocol_sha256':base.sha256_file(V2_ROOT/'configs'/'protocol_frozen.json'),
             'frozen_subsets_sha256':base.sha256_file(V2_ROOT/'analysis'/'frozen_subsets.json')}
    diff = {k:{'before':before.get(k),'after':after.get(k)}
            for k in ('v2','models','protocol_sha256','frozen_subsets_sha256')
            if before.get(k) != after.get(k)}
    after['unchanged'] = not diff; after['differences'] = diff
    base.atomic_json(R1_ROOT/'status'/'cl_ldsv_p0_readonly_after.json', after)
    if diff:
        raise RuntimeError(f'CL-LDSV readonly guard fail: {diff}')
    print('CL_LDSV_P0_READONLY_GUARD_PASS', flush=True)
    return after


def summarize(results: Sequence[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    comps = {(r['dataset'], int(r['seed'])):r for r in comparator_rows()}
    per = []
    for r in results:
        key = (r['dataset'], int(r['seed']))
        baseline = comps[key]['r6_block28_sg_val_pair_macro']
        per.append({'dataset':r['dataset'],'scale':r['scale'],'seed':int(r['seed']),
                    'cl_ldsv_val_pair_macro':float(r['best_val_pair_macro']),
                    'r6_block28_sg_val_pair_macro':baseline,
                    'gain':float(r['best_val_pair_macro'])-baseline,
                    'best_epoch':int(r['best_epoch'])})
    summary = []
    for dataset in DATASETS:
        rows = [x for x in per if x['dataset'] == dataset]
        vals = [x['cl_ldsv_val_pair_macro'] for x in rows]
        bases = [x['r6_block28_sg_val_pair_macro'] for x in rows]
        gains = [x['gain'] for x in rows]
        summary.append({'dataset':dataset,'scale':SPECS[dataset]['scale'],'n':3,
                        'cl_ldsv_mean':statistics.mean(vals),'cl_ldsv_std':statistics.stdev(vals),
                        'r6_block28_sg_mean':statistics.mean(bases),'r6_block28_sg_std':statistics.stdev(bases),
                        'gain_mean':statistics.mean(gains),'gain_std':statistics.stdev(gains)})
    dataset_gain = {x['dataset']:x['gain_mean'] for x in summary}
    overall_gain = statistics.mean(dataset_gain.values())
    verdict = 'GO' if (overall_gain >= 0.005 and all(v >= 0.0 for v in dataset_gain.values()) and len(per) == 6) else 'NO_GO'
    decision = {'status':verdict,'rule':'mean gain across GSM8K+MATH >= 0.005; neither dataset mean gain negative; 6/6 runs and audit gates PASS',
                'overall_mean_gain':overall_gain,'dataset_mean_gains':dataset_gain,
                'test_accessed':False,'test_authorized':False}
    out = R1_ROOT/'analysis'/'cl_ldsv_p0'
    base.atomic_csv(out/'per_run.csv', list(per[0]), per)
    base.atomic_csv(out/'summary.csv', list(summary[0]), summary)
    base.atomic_json(out/'verdict.json', decision)
    return per, summary, decision


def render_report(summary: Sequence[dict[str, Any]], decision: dict[str, Any]) -> str:
    lines = ['# CL-LDSV P0 · Validation-only cross-layer go/no-go','',
             f'> OVERALL_STATUS: **CL_LDSV_P0_{decision["status"]}**','',
             '## Scope','',
             '- Fixed depths: `{14,21,28}`; no layer/depth search.',
             '- GSM8K uses Qwen2.5-Math-1.5B; MATH uses Qwen2.5-Math-7B.',
             '- Seeds: 42 / 123 / 456; total **6 runs**.',
             '- Training and checkpointing use train/validation only; **test is not accessed**.',
             '- Block 21 is a V2 read-only reference; blocks 14/28 are R-3 caches.',
             '- No new backbone forward, no cache extraction, no state gate, no token gate, no SC.',
             '- Shared 128-d projection; within-layer token differences at 14/21/28 plus cross-layer residuals 14→21 and 21→28.',
             '- All five difference sets use mean/std pooling; endpoint uses the block-28 final response token.',
             '- Frozen V2 optimizer/training hyperparameters and validation Pair-Macro checkpoint rule.',
             '', '## Validation Pair-Macro vs preregistered comparator','',
             '| Dataset | CL-LDSV mean ± SD | R6 block-28 SG-LDSV mean ± SD | Gain |',
             '|---|---:|---:|---:|']
    for r in summary:
        lines.append(f'| {r["dataset"]} | {r["cl_ldsv_mean"]:.6f} ± {r["cl_ldsv_std"]:.6f} | '
                     f'{r["r6_block28_sg_mean"]:.6f} ± {r["r6_block28_sg_std"]:.6f} | {r["gain_mean"]:+.6f} |')
    lines += ['', '## Preregistered decision','',
              f'- Overall mean gain across the two datasets: `{decision["overall_mean_gain"]:+.6f}`.',
              '- GO requires overall mean gain ≥ +0.005, neither dataset mean gain < 0, and all 6 runs/audit gates PASS.',
              f'- Decision: **{decision["status"]}**.',
              '- This P0 does **not** authorize test access even if GO; a separate ruling is required.',
              '', '## Audit notes','',
              '- Candidate identity and offsets are exactly aligned across blocks 14/21/28 for all train/val routes.',
              '- No R1 block-21 cache copy is permitted.',
              '- V2 and model roots are guarded read-only by before/after metadata snapshots.',
              '', 'OPEN_QUESTIONS: none within P0 execution; test authorization remains outside P0.','']
    return '\n'.join(lines)


def run_all() -> None:
    started = time.monotonic(); before = preflight(); results = []
    for dataset in DATASETS:
        for seed in SEEDS:
            results.append(train_one(dataset, seed))
            base.atomic_json(R1_ROOT/'status'/'cl_ldsv_p0_status.json',
                             {'stage':'CL-LDSV-P0','status':'RUNNING','phase':'training-val',
                              'detail':'CL_LDSV_P0_RUNNING','completed_runs':len(results),'logical_runs':6,
                              'current_dataset':dataset,'current_seed':seed,'updated_utc':base.utc_now()})
    if len(results) != 6 or any(r.get('status') != 'PASS' for r in results):
        raise RuntimeError('CL-LDSV P0 did not complete 6/6 PASS runs')
    per, summary, decision = summarize(results)
    report = render_report(summary, decision)
    report_path = R1_ROOT/'reports'/'CL_LDSV_P0'/'STAGE_REPORT_CL_LDSV_P0.md'
    base.atomic_text(report_path, report)
    after = readonly_after(before)
    manifest = {'status':'PASS','schema_version':'SGLDSV_CL_LDSV_P0_STAGE_V1','stage':'CL-LDSV-P0',
                'decision':decision['status'],'completed_utc':base.utc_now(),'logical_runs':6,
                'completed_runs':6,'datasets':list(DATASETS),'seeds':list(SEEDS),'depths':list(DEPTHS),
                'method':METHOD,'evaluation_split':'val','test_accessed':False,'test_authorized':False,
                'layer_search_performed':False,'new_backbone_forward':False,'block21_mode':'V2_READONLY_REFERENCE',
                'protocol_sha256':PROTOCOL_SHA,'readonly_after':after,'per_run_rows':len(per),
                'summary_rows':len(summary),'decision_payload':decision,
                'report_path':str(report_path),'report_sha256':base.sha256_file(report_path),
                'wall_seconds':time.monotonic()-started}
    mp = R1_ROOT/'manifests'/'CL_LDSV_P0'/'stage_manifest.json'
    base.atomic_json(mp, manifest)
    detail = f'CL_LDSV_P0_{decision["status"]}'
    base.atomic_json(R1_ROOT/'status'/'cl_ldsv_p0_status.json',
                     {'stage':'CL-LDSV-P0','status':'PASS','phase':'complete','detail':detail,
                      'decision':decision['status'],'completed_runs':6,'logical_runs':6,
                      'test_accessed':False,'updated_utc':base.utc_now(),
                      'report':str(report_path),'stage_manifest':str(mp)})
    print(detail, flush=True); print(f'STAGE_REPORT={report_path}', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--preflight-only', action='store_true'); ap.add_argument('--run', action='store_true')
    args = ap.parse_args()
    if args.preflight_only: preflight()
    elif args.run: run_all()
    else: ap.error('choose --preflight-only or --run')
