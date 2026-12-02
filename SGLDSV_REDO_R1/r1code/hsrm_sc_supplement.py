from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

import numpy as np
import torch

from r1code import r4_llama as base
from r1code import common
from r1code import cl_ldsv_p1_val as p1a
from r1code import cl_ldsv_p1_test_eval as p1test
from r1code import hsrm_matched as hsrm
from r1code import cl_ldsv_posthoc_stats as pst

V2_ROOT=Path('/root/autodl-tmp/SGLDSV_REDO')
R1_ROOT=Path('/root/autodl-tmp/SGLDSV_REDO_R1')
PROTOCOL=R1_ROOT/'CL_LDSV_HSRM_SC_PROTOCOL.md'
SCALES=('1p5b','7b')
FAMILIES=('gsm8k','math')
DATASETS=('gsm8k','math','svamp')
SEEDS=(42,123,456)
ALPHAS=tuple(round(i/10,1) for i in range(11))


def status(**kw):
    base.atomic_json(R1_ROOT/'status'/'hsrm_sc_supplement.json',
                     {'stage':'CL-LDSV-EXT-2','method':'HSRM+SC',
                      'updated_utc':base.utc_now(),**kw})


def checkpoint(scale,dataset,seed):
    p=hsrm.run_paths(scale,dataset,seed)['best']
    r=hsrm.run_paths(scale,dataset,seed)['result']
    x=json.loads(r.read_text())
    if x.get('status')!='PASS':
        raise RuntimeError(f'HSRM run not PASS: {r}')
    if x.get('checkpoint_sha256')!=base.sha256_file(p):
        raise RuntimeError(f'checkpoint hash mismatch: {p}')
    return p,x
def select_alpha():
    subset_path=R1_ROOT/'manifests'/'r9_e8_validation_subsets_seed2024.json'
    subsets=json.loads(subset_path.read_text())
    if subsets.get('status')!='FROZEN' or subsets.get('seed')!=2024:
        raise RuntimeError('validation subset manifest invalid')
    grid=[]; selections=[]; sources=[]
    device=torch.device('cuda:0')
    status(status='RUNNING',phase='VALIDATION_ALPHA',test_previously_accessed=True,
           confirmatory=False,protocol_sha256=base.sha256_file(PROTOCOL))
    for scale in SCALES:
        for dataset in FAMILIES:
            cache=hsrm.train_cache(scale,dataset,'val')
            canonical=base.read_canonical(dataset,'val')
            base.validate_identity(cache,dataset,'val',canonical)
            bo,bi=hsrm.build_boundaries(scale,dataset,'val',cache)
            seed_scores={}
            for seed in SEEDS:
                cp,rec=checkpoint(scale,dataset,seed)
                payload=torch.load(cp,map_location='cpu',weights_only=False)
                head=hsrm.HSRM(cache.hidden_size)
                head.load_state_dict(payload['head_state_dict'],strict=True)
                head=head.to(device).eval()
                scores=hsrm.score_all(cache,bo,bi,head,device)
                seed_scores[seed]=scores
                sources.append({'scale':scale,'dataset':dataset,'seed':seed,
                                'checkpoint':str(cp),'checkpoint_sha256':base.sha256_file(cp)})
                del head; torch.cuda.empty_cache()
            means={}
            for alpha in ALPHAS:
                vals=[]
                for seed in SEEDS:
                    v=p1a.fused_best8(cache,canonical,seed_scores[seed],subsets,dataset,alpha)
                    vals.append(v)
                    grid.append({'scale':scale,'dataset':dataset,'seed':seed,
                                 'alpha':alpha,'val_fused_best_at_8':v})
                means[alpha]=statistics.mean(vals)
            best=max(means.values())
            chosen=min(a for a,v in means.items() if math.isclose(v,best,rel_tol=0,abs_tol=1e-15))
            selections.append({'scale':scale,'family':dataset,'alpha':chosen,
                               'val_fused_best_at_8_seed_mean':best,
                               'svamp_inherits':dataset=='gsm8k'})
            print(f'HSRM_SC_ALPHA {scale}/{dataset} alpha={chosen:.1f} val={best:.6f}',flush=True)
    out=R1_ROOT/'analysis'/'hsrm_sc_supplement'
    out.mkdir(parents=True,exist_ok=True)
    base.atomic_csv(out/'alpha_grid.csv',list(grid[0]),grid)
    manifest={'status':'FROZEN','schema_version':'CL_LDSV_HSRM_SC_ALPHA_V1',
              'stage':'CL-LDSV-EXT-2','created_utc':base.utc_now(),
              'method':'HSRM+SC','alpha_grid':list(ALPHAS),
              'definition':'alpha*minmax(HSRM)+(1-alpha)*minmax(answer vote share)',
              'selection_metric':'validation fused Best@8 mean over seeds 42/123/456 and frozen subsets',
              'tie_break':'smaller alpha','validation_subset_seed':2024,
              'svamp_rule':'inherits same-scale GSM8K alpha',
              'test_previously_accessed_for_raw_hsrm':True,
              'alpha_selection_uses_test':False,'confirmatory':False,
              'posthoc_descriptive':True,'selections':selections,
              'source_checkpoints':sources,'validation_subsets_path':str(subset_path),
              'validation_subsets_sha256':base.sha256_file(subset_path),
              'protocol_sha256':base.sha256_file(PROTOCOL)}
    mp=R1_ROOT/'manifests'/'HSRM_SC_SUPPLEMENT'/'alpha_selection_frozen.json'
    base.atomic_json(mp,manifest)
    return manifest,mp


def alpha_for(manifest,scale,dataset):
    fam='gsm8k' if dataset=='svamp' else dataset
    rows=[x for x in manifest['selections'] if x['scale']==scale and x['family']==fam]
    if len(rows)!=1: raise RuntimeError('alpha selection missing')
    return float(rows[0]['alpha'])


def eval_test(alpha_manifest,alpha_path):
    frozen=json.loads((V2_ROOT/'analysis'/'frozen_subsets.json').read_text())
    cl_alpha=json.loads((R1_ROOT/'manifests'/'CL_LDSV_P1'/'alpha_selection_frozen.json').read_text())
    per=[]; comparisons=[]
    for scale in SCALES:
        for dataset in DATASETS:
            cache=hsrm.test_cache(scale,dataset)
            canonical=base.read_canonical(dataset,'test')
            h_alpha=alpha_for(alpha_manifest,scale,dataset)
            c_alpha=p1test.alpha_for(cl_alpha,scale,dataset)
            h_fused=[]; c_fused=[]
            for seed in SEEDS:
                hp=hsrm.test_score_path(scale,dataset,seed)
                hs=pst.load_custom_score(hp,cache.metadata,dataset,'HSRM-matched',seed)
                hm,hf=p1test.eval_matrices(cache.metadata,canonical,hs,
                                           frozen['datasets'][dataset],h_alpha)
                cp=R1_ROOT/'scores'/'cl_ldsv_p1'/scale/dataset/f'{dataset}_test__cl_ldsv__seed_{seed}.jsonl'
                cs=pst.load_custom_score(cp,cache.metadata,dataset,'cl_ldsv',seed)
                cm,cf=p1test.eval_matrices(cache.metadata,canonical,cs,
                                           frozen['datasets'][dataset],c_alpha)
                h_fused.append(hf); c_fused.append(cf)
                per.append({'scale':scale,'dataset':dataset,'seed':seed,
                            'hsrm_alpha':h_alpha,'cl_alpha':c_alpha,
                            'hsrm_raw_best8':float(hm[:,2].mean()),
                            'hsrm_fused_best8':float(hf[:,2].mean()),
                            'cl_fused_best8':float(cf[:,2].mean())})
            h=np.stack(h_fused).mean(axis=0)[:,2]
            c=np.stack(c_fused).mean(axis=0)[:,2]
            b=pst.bootstrap_difference(c,h)
            comparisons.append({'scale':scale,'dataset':dataset,
                                'contrast':'CL-LDSV+SC - HSRM+SC',
                                'cl_alpha':c_alpha,'hsrm_alpha':h_alpha,
                                'cl_fused_best8':float(c.mean()),
                                'hsrm_fused_best8':float(h.mean()),**b})
            print(f'HSRM_SC_TEST {scale}/{dataset} alpha={h_alpha:.1f} '
                  f'hsrm={h.mean():.6f} cl={c.mean():.6f}',flush=True)
    adjusted=pst.holm_adjust([float(x['p_two_sided']) for x in comparisons])
    for row,p in zip(comparisons,adjusted):
        row['p_holm_6']=p
        row['holm_significant_0p05']=bool(p<0.05)
    out=R1_ROOT/'analysis'/'hsrm_sc_supplement'
    base.atomic_csv(out/'per_run_test.csv',list(per[0]),per)
    base.atomic_csv(out/'cl_sc_vs_hsrm_sc_bootstrap.csv',list(comparisons[0]),comparisons)
    summary=[]
    for scale in SCALES:
        for dataset in DATASETS:
            rows=[r for r in per if r['scale']==scale and r['dataset']==dataset]
            hv=[r['hsrm_fused_best8'] for r in rows]
            rv=[r['hsrm_raw_best8'] for r in rows]
            cv=[r['cl_fused_best8'] for r in rows]
            summary.append({'scale':scale,'dataset':dataset,
                            'hsrm_alpha':rows[0]['hsrm_alpha'],
                            'hsrm_raw_best8_mean':statistics.mean(rv),
                            'hsrm_fused_best8_mean':statistics.mean(hv),
                            'hsrm_fused_best8_sd':statistics.stdev(hv),
                            'fusion_delta':statistics.mean(hv)-statistics.mean(rv),
                            'cl_fused_best8_mean':statistics.mean(cv)})
    base.atomic_csv(out/'summary.csv',list(summary[0]),summary)

    lines=['# HSRM + Self-Consistency post-hoc descriptive supplement','',
           '> Raw HSRM test results were accessed before this fusion supplement was declared. '
           'Alpha selection is validation-only, but all HSRM+SC test comparisons are post-hoc/descriptive.','',
           '## HSRM+SC results','',
           '| Scale | Dataset | alpha | HSRM raw | HSRM+SC | Delta | CL+SC |',
           '|---|---|---:|---:|---:|---:|---:|']
    for r in summary:
        lines.append(f"| {r['scale']} | {r['dataset']} | {r['hsrm_alpha']:.1f} | "
                     f"{r['hsrm_raw_best8_mean']:.6f} | "
                     f"{r['hsrm_fused_best8_mean']:.6f} ± {r['hsrm_fused_best8_sd']:.6f} | "
                     f"{r['fusion_delta']:+.6f} | {r['cl_fused_best8_mean']:.6f} |")
    lines += ['','## Descriptive paired Best@8: CL+SC vs HSRM+SC','',
              '| Scale | Dataset | Delta | 95% CI | Holm p |',
              '|---|---|---:|---:|---:|']
    for r in comparisons:
        lines.append(f"| {r['scale']} | {r['dataset']} | {r['mean_delta']:+.6f} | "
                     f"[{r['ci95_low']:+.6f}, {r['ci95_high']:+.6f}] | {r['p_holm_6']:.6g} |")
    report=R1_ROOT/'reports'/'HSRM_SC_SUPPLEMENT.md'
    base.atomic_text(report,'\n'.join(lines)+'\n')

    manifest={'status':'PASS','schema_version':'CL_LDSV_HSRM_SC_TEST_V1',
              'stage':'CL-LDSV-EXT-2','completed_utc':base.utc_now(),
              'method':'HSRM+SC','posthoc_descriptive':True,'confirmatory':False,
              'test_previously_accessed_for_raw_hsrm':True,
              'alpha_selection_manifest':str(alpha_path),
              'alpha_selection_manifest_sha256':base.sha256_file(alpha_path),
              'bootstrap_replicates':pst.REPS,'bootstrap_seed':pst.BOOTSTRAP_SEED,
              'holm_family_size':6,'summary':summary,'comparisons':comparisons,
              'report':str(report),'report_sha256':base.sha256_file(report),
              'protocol_sha256':base.sha256_file(PROTOCOL)}
    mp=R1_ROOT/'manifests'/'HSRM_SC_SUPPLEMENT'/'test_manifest.json'
    base.atomic_json(mp,manifest)
    status(status='PASS',phase='COMPLETE',confirmatory=False,
           posthoc_descriptive=True,manifest=str(mp),report=str(report))
    print('HSRM_SC_SUPPLEMENT_PASS',flush=True)


def run():
    alpha,mp=select_alpha()
    eval_test(alpha,mp)


if __name__=='__main__':
    run()
