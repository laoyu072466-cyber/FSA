from __future__ import annotations

import gc
import json
import math
import statistics
from pathlib import Path
from typing import Any

import numpy as np
import torch

from r1code import r4_llama as base
from r1code import common
from r1code import cl_ldsv_p1_val as p1a
from r1code import cl_ldsv_p1_test_eval as p1test
from r1code import cl_ldsv_posthoc_stats as pst

from vfrm import cache_io as cio15
from vfrm import cache_io_7b as cio7
from vfrm.extract_clue_features import extract_clue_group as extract15
from vfrm.extract_clue_features_7b import extract_clue_group as extract7
from vfrm.extract_layer21 import load_1p5b_model, load_local_tokenizer as tok15
from vfrm.extract_layer21_7b import load_7b_model, load_local_tokenizer as tok7

V2_ROOT=Path('/root/autodl-tmp/SGLDSV_REDO')
R1_ROOT=Path('/root/autodl-tmp/SGLDSV_REDO_R1')
MODEL_ROOT=Path('/root/autodl-tmp/SGLDSV_MODELS')
PROTOCOL=R1_ROOT/'CL_LDSV_CLUE_SC_PROTOCOL.md'
SCALES=('1p5b','7b')
FAMILIES=('gsm8k','math')
DATASETS=('gsm8k','math','svamp')
ALPHAS=tuple(round(i/10,1) for i in range(11))
def status(**kw):
    base.atomic_json(R1_ROOT/'status'/'clue_sc_supplement.json',
                     {'stage':'CL-LDSV-EXT-3','method':'CLUE+SC',
                      'updated_utc':base.utc_now(),**kw})


def model_path(scale: str) -> Path:
    return MODEL_ROOT/'backbones'/('Qwen2.5-Math-1.5B' if scale=='1p5b' else 'Qwen2.5-Math-7B')


def layer21_dir(scale: str,dataset: str) -> Path:
    ns='qwen25math_1p5b' if scale=='1p5b' else 'qwen25math_7b'
    return V2_ROOT/'caches'/ns/f'{dataset}_val'


def val_group(scale: str,dataset: str) -> Path:
    return R1_ROOT/'caches'/'clue_validation'/scale/f'{dataset}_val'


def centroid_path(scale: str,family: str) -> Path:
    return V2_ROOT/'checkpoints'/f'clue_centroids_{scale}_{family}.pt'


def make_val_cache(scale: str,dataset: str,model,tokenizer) -> dict[str,Any]:
    rows=base.read_canonical(dataset,'val')
    canonical_path=V2_ROOT/'data_canonical'/f'{dataset}_val.jsonl'
    ldir=layer21_dir(scale,dataset)
    layout21=json.loads((ldir/'cache_layout.json').read_text())
    gdir=val_group(scale,dataset)
    if scale=='1p5b':
        layout=cio15.plan_clue_cache(canonical_path=canonical_path,group_dir=gdir,
            layer21_group_dir=ldir,rows=rows,dataset=dataset,split='val',
            expected_candidates=len(rows),expected_response_tokens=int(layout21['total_response_tokens']),
            shard_size=256)
        if (gdir/'cache_manifest.json').is_file():
            manifest=cio15.finalize_cache(gdir,layout)
        else:
            manifest=extract15(model=model,tokenizer=tokenizer,rows=rows,group_dir=gdir,
                layer21_group_dir=ldir,layout=layout,batch_size=8)
    else:
        layout=cio7.plan_clue_cache(canonical_path=canonical_path,group_dir=gdir,
            layer21_group_dir=ldir,rows=rows,dataset=dataset,split='val',
            expected_candidates=len(rows),expected_response_tokens=int(layout21['total_response_tokens']),
            shard_size=256)
        if (gdir/'cache_manifest.json').is_file():
            manifest=cio7.finalize_cache(gdir,layout)
        else:
            manifest=extract7(model=model,tokenizer=tokenizer,rows=rows,group_dir=gdir,
                layer21_group_dir=ldir,layout=layout,batch_size=2)
    return manifest
def score_val(scale: str,dataset: str) -> np.ndarray:
    gdir=val_group(scale,dataset)
    manifest=json.loads((gdir/'cache_manifest.json').read_text())
    n=int(manifest['candidate_count'])
    h=1536 if scale=='1p5b' else 3584
    cp=centroid_path(scale,dataset)
    payload=torch.load(cp,map_location='cpu',weights_only=False)
    if payload.get('family')!=dataset or payload.get('input_split')!='train':
        raise RuntimeError(f'CLUE centroid identity drift: {cp}')
    pos=payload['centroid_pos'].float().numpy()
    neg=payload['centroid_neg'].float().numpy()
    if pos.shape!=(28,h) or neg.shape!=(28,h):
        raise RuntimeError('CLUE centroid shape mismatch')
    values=np.memmap(gdir/'features.f16.mmap',dtype=np.dtype('<f2'),mode='r',shape=(n,28,h))
    scores=np.empty(n,dtype=np.float64)
    for start in range(0,n,256):
        end=min(n,start+256)
        batch=np.asarray(values[start:end],dtype=np.float32)
        norm=np.linalg.norm(batch,axis=-1,keepdims=True)
        if np.any(norm<=1e-12): raise RuntimeError('zero-norm CLUE validation feature')
        batch=batch/norm
        dpos=np.linalg.norm(batch-pos[None,:,:],axis=-1).mean(axis=1)
        dneg=np.linalg.norm(batch-neg[None,:,:],axis=-1).mean(axis=1)
        scores[start:end]=(dneg-dpos).astype(np.float64)
    del values
    if not np.isfinite(scores).all(): raise FloatingPointError('nonfinite CLUE validation scores')
    return scores


def extract_and_freeze_alpha():
    subset_path=R1_ROOT/'manifests'/'r9_e8_validation_subsets_seed2024.json'
    subsets=json.loads(subset_path.read_text())
    if subsets.get('status')!='FROZEN' or subsets.get('seed')!=2024:
        raise RuntimeError('validation subset manifest invalid')
    protocol_sha=base.sha256_file(PROTOCOL)
    status(status='RUNNING',phase='VALIDATION_EXTRACTION_AND_ALPHA',
           confirmatory=False,posthoc_descriptive=True,
           test_previously_accessed=True,alpha_selection_uses_test=False,
           protocol_sha256=protocol_sha)
    extraction=[]; grid=[]; selections=[]
    for scale in SCALES:
        mp=model_path(scale)
        tokenizer=tok15(mp) if scale=='1p5b' else tok7(mp)
        model=load_1p5b_model(mp) if scale=='1p5b' else load_7b_model(mp)
        for dataset in FAMILIES:
            manifest=make_val_cache(scale,dataset,model,tokenizer)
            extraction.append({'scale':scale,'dataset':dataset,
                'cache_manifest':str(val_group(scale,dataset)/'cache_manifest.json'),
                'cache_manifest_sha256':base.sha256_file(val_group(scale,dataset)/'cache_manifest.json')})
        del model; gc.collect(); torch.cuda.empty_cache()
        for dataset in FAMILIES:
            scores=score_val(scale,dataset)
            cache=common.HiddenCache(scale,dataset,'val')
            canonical=base.read_canonical(dataset,'val')
            base.validate_identity(cache,dataset,'val',canonical)
            clue_meta=[json.loads(x) for x in (val_group(scale,dataset)/'candidate_meta.jsonl').read_text().splitlines() if x]
            ids1=[(base.problem_key(x['problem_id']),int(x['candidate_index']),int(x['label'])) for x in clue_meta]
            ids2=[(base.problem_key(x['problem_id']),int(x['candidate_index']),int(x['label'])) for x in cache.metadata]
            if ids1!=ids2: raise RuntimeError(f'CLUE validation alignment mismatch {scale}/{dataset}')
            means={}
            for alpha in ALPHAS:
                v=p1a.fused_best8(cache,canonical,scores,subsets,dataset,alpha)
                grid.append({'scale':scale,'dataset':dataset,'alpha':alpha,'val_fused_best_at_8':v})
                means[alpha]=v
            best=max(means.values())
            chosen=min(a for a,v in means.items() if math.isclose(v,best,rel_tol=0,abs_tol=1e-15))
            selections.append({'scale':scale,'family':dataset,'alpha':chosen,
                               'val_fused_best_at_8':best,'svamp_inherits':dataset=='gsm8k'})
            print(f'CLUE_SC_ALPHA {scale}/{dataset} alpha={chosen:.1f} val={best:.6f}',flush=True)
    out=R1_ROOT/'analysis'/'clue_sc_supplement'; out.mkdir(parents=True,exist_ok=True)
    base.atomic_csv(out/'alpha_grid.csv',list(grid[0]),grid)
    manifest={'status':'FROZEN','schema_version':'CL_LDSV_CLUE_SC_ALPHA_V1',
              'stage':'CL-LDSV-EXT-3','created_utc':base.utc_now(),
              'method':'CLUE+SC','alpha_grid':list(ALPHAS),
              'definition':'alpha*minmax(CLUE)+(1-alpha)*minmax(answer vote share)',
              'selection_metric':'validation fused Best@8 on frozen seed-2024 subsets',
              'tie_break':'smaller alpha','svamp_rule':'inherits same-scale GSM8K alpha',
              'test_previously_accessed_for_raw_clue':True,
              'alpha_selection_uses_test':False,'confirmatory':False,'posthoc_descriptive':True,
              'selections':selections,'validation_extraction':extraction,
              'validation_subsets_path':str(subset_path),
              'validation_subsets_sha256':base.sha256_file(subset_path),
              'protocol_sha256':protocol_sha}
    mp=R1_ROOT/'manifests'/'CLUE_SC_SUPPLEMENT'/'alpha_selection_frozen.json'
    base.atomic_json(mp,manifest)
    return manifest,mp
def alpha_for(manifest,scale,dataset):
    fam='gsm8k' if dataset=='svamp' else dataset
    rows=[r for r in manifest['selections'] if r['scale']==scale and r['family']==fam]
    if len(rows)!=1: raise RuntimeError('CLUE alpha selection missing')
    return float(rows[0]['alpha'])


def load_clue_test(scale,dataset,metadata):
    p=V2_ROOT/'scores'/scale/dataset/f'{dataset}_test__clue__seed_null.jsonl'
    vals=np.empty(len(metadata),dtype=np.float64)
    with p.open() as f:
        header=json.loads(f.readline())
        if not isinstance(header.get('__metadata__'),dict): raise RuntimeError('CLUE score header missing')
        count=0
        for i,line in enumerate(f):
            row=json.loads(line); exp=metadata[i]
            if (row.get('dataset')!=dataset or row.get('split')!='test'
                or base.problem_key(row.get('problem_id'))!=base.problem_key(exp.get('problem_id'))
                or int(row.get('candidate_index'))!=int(exp.get('candidate_index'))
                or row.get('method')!='clue' or row.get('seed') is not None):
                raise RuntimeError(f'CLUE test alignment drift {p}:{i+2}')
            vals[i]=float(row['score']); count+=1
    if count!=len(metadata) or not np.isfinite(vals).all():
        raise RuntimeError('CLUE test score validation failed')
    return vals,p


def eval_test(alpha_manifest,alpha_path):
    frozen=json.loads((V2_ROOT/'analysis'/'frozen_subsets.json').read_text())
    cl_alpha=json.loads((R1_ROOT/'manifests'/'CL_LDSV_P1'/'alpha_selection_frozen.json').read_text())
    summary=[]; comparisons=[]
    for scale in SCALES:
        for dataset in DATASETS:
            cache=common.HiddenCache(scale,dataset,'test')
            canonical=base.read_canonical(dataset,'test')
            a=alpha_for(alpha_manifest,scale,dataset)
            ca=p1test.alpha_for(cl_alpha,scale,dataset)
            clue_scores,sp=load_clue_test(scale,dataset,cache.metadata)
            raw,fused=p1test.eval_matrices(cache.metadata,canonical,clue_scores,
                                           frozen['datasets'][dataset],a)
            clue_vec=fused[:,2]
            cl_vec=[]
            for seed in (42,123,456):
                cp=R1_ROOT/'scores'/'cl_ldsv_p1'/scale/dataset/f'{dataset}_test__cl_ldsv__seed_{seed}.jsonl'
                cs=pst.load_custom_score(cp,cache.metadata,dataset,'cl_ldsv',seed)
                _cr,cf=p1test.eval_matrices(cache.metadata,canonical,cs,
                                             frozen['datasets'][dataset],ca)
                cl_vec.append(cf[:,2])
            clm=np.stack(cl_vec).mean(axis=0)
            b=pst.bootstrap_difference(clm,clue_vec)
            summary.append({'scale':scale,'dataset':dataset,'clue_alpha':a,
                            'clue_raw_best8':float(raw[:,2].mean()),
                            'clue_fused_best8':float(clue_vec.mean()),
                            'fusion_delta':float(clue_vec.mean()-raw[:,2].mean()),
                            'cl_fused_best8':float(clm.mean()),
                            'clue_test_score_path':str(sp),
                            'clue_test_score_sha256':base.sha256_file(sp)})
            comparisons.append({'scale':scale,'dataset':dataset,
                                'contrast':'CL-LDSV+SC - CLUE+SC',
                                'cl_alpha':ca,'clue_alpha':a,
                                'cl_fused_best8':float(clm.mean()),
                                'clue_fused_best8':float(clue_vec.mean()),**b})
            print(f'CLUE_SC_TEST {scale}/{dataset} alpha={a:.1f} clue={clue_vec.mean():.6f} cl={clm.mean():.6f}',flush=True)
    adjusted=pst.holm_adjust([float(x['p_two_sided']) for x in comparisons])
    for row,p in zip(comparisons,adjusted):
        row['p_holm_6']=p; row['holm_significant_0p05']=bool(p<0.05)
    out=R1_ROOT/'analysis'/'clue_sc_supplement'
    base.atomic_csv(out/'summary.csv',list(summary[0]),summary)
    base.atomic_csv(out/'cl_sc_vs_clue_sc_bootstrap.csv',list(comparisons[0]),comparisons)
    lines=['# CLUE + Self-Consistency post-hoc descriptive supplement','',
           '> Raw CLUE test scores were available before this fusion supplement was declared. '
           'Alpha selection is validation-only, but CLUE+SC test comparisons are post-hoc/descriptive.','',
           '## CLUE+SC results','',
           '| Scale | Dataset | alpha | CLUE raw | CLUE+SC | Delta | CL+SC |',
           '|---|---|---:|---:|---:|---:|---:|']
    for r in summary:
        lines.append(f"| {r['scale']} | {r['dataset']} | {r['clue_alpha']:.1f} | "
                     f"{r['clue_raw_best8']:.6f} | {r['clue_fused_best8']:.6f} | "
                     f"{r['fusion_delta']:+.6f} | {r['cl_fused_best8']:.6f} |")
    lines += ['','## Descriptive paired Best@8: CL+SC vs CLUE+SC','',
              '| Scale | Dataset | Delta | 95% CI | Holm p |',
              '|---|---|---:|---:|---:|']
    for r in comparisons:
        lines.append(f"| {r['scale']} | {r['dataset']} | {r['mean_delta']:+.6f} | "
                     f"[{r['ci95_low']:+.6f}, {r['ci95_high']:+.6f}] | {r['p_holm_6']:.6g} |")
    report=R1_ROOT/'reports'/'CLUE_SC_SUPPLEMENT.md'
    base.atomic_text(report,'\n'.join(lines)+'\n')
    manifest={'status':'PASS','schema_version':'CL_LDSV_CLUE_SC_TEST_V1',
              'stage':'CL-LDSV-EXT-3','completed_utc':base.utc_now(),
              'method':'CLUE+SC','posthoc_descriptive':True,'confirmatory':False,
              'test_previously_accessed_for_raw_clue':True,
              'alpha_selection_manifest':str(alpha_path),
              'alpha_selection_manifest_sha256':base.sha256_file(alpha_path),
              'bootstrap_replicates':pst.REPS,'bootstrap_seed':pst.BOOTSTRAP_SEED,
              'holm_family_size':6,'summary':summary,'comparisons':comparisons,
              'report':str(report),'report_sha256':base.sha256_file(report),
              'protocol_sha256':base.sha256_file(PROTOCOL)}
    mp=R1_ROOT/'manifests'/'CLUE_SC_SUPPLEMENT'/'test_manifest.json'
    base.atomic_json(mp,manifest)
    status(status='PASS',phase='COMPLETE',confirmatory=False,posthoc_descriptive=True,
           manifest=str(mp),report=str(report))
    print('CLUE_SC_SUPPLEMENT_PASS',flush=True)


def run():
    alpha,mp=extract_and_freeze_alpha()
    eval_test(alpha,mp)


if __name__=='__main__':
    run()
