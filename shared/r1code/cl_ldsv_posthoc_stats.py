from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from r1code import r4_llama as base
from r1code import common
from r1code import cl_ldsv_p1_test_eval as p1test

V2_ROOT = Path('/root/autodl-tmp/SGLDSV_REDO')
R1_ROOT = Path('/root/autodl-tmp/SGLDSV_REDO_R1')
PROTOCOL = R1_ROOT/'CL_LDSV_POSTHOC_STATS_PROTOCOL.md'
SCALES = ('1p5b','7b')
DATASETS = ('gsm8k','math','svamp')
SEEDS = (42,123,456)
REPS = 10_000
BOOTSTRAP_SEED = 2025


def load_custom_score(path: Path, metadata: Sequence[dict[str,Any]], dataset: str,
                      method: str, seed: int) -> np.ndarray:
    values=np.empty(len(metadata),dtype=np.float64)
    with path.open('r',encoding='utf-8') as f:
        header=json.loads(f.readline())
        if not isinstance(header.get('__metadata__'),dict):
            raise RuntimeError(f'missing score header: {path}')
        count=0
        for i,line in enumerate(f):
            row=json.loads(line); exp=metadata[i]
            if (row.get('dataset')!=dataset or row.get('split')!='test'
                or base.problem_key(row.get('problem_id'))!=base.problem_key(exp.get('problem_id'))
                or int(row.get('candidate_index'))!=int(exp.get('candidate_index'))
                or row.get('method')!=method or int(row.get('seed'))!=seed):
                raise RuntimeError(f'score alignment drift {path}:{i+2}')
            values[i]=float(row['score']); count+=1
    if count!=len(metadata):
        raise RuntimeError(f'score count drift: {path}')
    if not np.isfinite(values).all():
        raise FloatingPointError(f'nonfinite score: {path}')
    return values


def bootstrap_difference(a: np.ndarray,b: np.ndarray) -> dict[str,float]:
    if a.shape!=b.shape or a.ndim!=1:
        raise RuntimeError('bootstrap vector mismatch')
    rng=np.random.default_rng(BOOTSTRAP_SEED); n=len(a)
    draws=np.empty(REPS,dtype=np.float64)
    for start in range(0,REPS,250):
        k=min(250,REPS-start)
        idx=rng.integers(0,n,size=(k,n),endpoint=False)
        draws[start:start+k]=(a[idx]-b[idx]).mean(axis=1)
    lo,hi=np.percentile(draws,[2.5,97.5])
    left=(np.count_nonzero(draws<=0)+1)/(len(draws)+1)
    right=(np.count_nonzero(draws>=0)+1)/(len(draws)+1)
    return {'mean_delta':float(np.mean(a-b)),
            'ci95_low':float(lo),'ci95_high':float(hi),
            'p_two_sided':float(min(1.0,2*min(left,right)))}


def holm_adjust(values: list[float]) -> list[float]:
    order=sorted(range(len(values)),key=lambda i:values[i])
    out=[0.0]*len(values); running=0.0; m=len(values)
    for rank,i in enumerate(order):
        running=max(running,min(1.0,(m-rank)*values[i]))
        out[i]=running
    return out


def cl_path(scale: str,dataset: str,seed: int) -> Path:
    return R1_ROOT/'scores'/'cl_ldsv_p1'/scale/dataset/f'{dataset}_test__cl_ldsv__seed_{seed}.jsonl'


def hsrm_path(scale: str,dataset: str,seed: int) -> Path:
    return R1_ROOT/'scores'/'hsrm_matched'/scale/dataset/f'{dataset}_test__hsrm_matched__seed_{seed}.jsonl'


def run() -> None:
    protocol_sha=base.sha256_file(PROTOCOL)
    common.atomic_json(R1_ROOT/'status'/'cl_ldsv_posthoc_stats.json',
                       {'stage':'CL-LDSV-POST-1','status':'RUNNING','phase':'LOAD',
                        'protocol_sha256':protocol_sha,'updated_utc':base.utc_now()})
    frozen=json.loads((V2_ROOT/'analysis'/'frozen_subsets.json').read_text())
    fam_a=[]; fam_b=[]; source_scores=[]
    for scale in SCALES:
        for dataset in DATASETS:
            cache=common.HiddenCache(scale,dataset,'test')
            metadata=cache.metadata
            canonical=base.read_canonical(dataset,'test')
            cl_vec=[]; hsrm_vec=[]; swift_vec=[]
            for seed in SEEDS:
                cp=cl_path(scale,dataset,seed)
                hp=hsrm_path(scale,dataset,seed)
                cl=load_custom_score(cp,metadata,dataset,'cl_ldsv',seed)
                hs=load_custom_score(hp,metadata,dataset,'HSRM-matched',seed)
                sw=common.load_score_vector(scale,dataset,'swift_l21',seed,metadata)
                cm,_=p1test.eval_matrices(metadata,canonical,cl,frozen['datasets'][dataset],None)
                hm,_=p1test.eval_matrices(metadata,canonical,hs,frozen['datasets'][dataset],None)
                sm,_=p1test.eval_matrices(metadata,canonical,sw,frozen['datasets'][dataset],None)
                cl_vec.append(cm[:,2]); hsrm_vec.append(hm[:,2]); swift_vec.append(sm[:,2])
                source_scores += [
                    {'method':'cl_ldsv','path':str(cp),'sha256':base.sha256_file(cp)},
                    {'method':'hsrm_matched','path':str(hp),'sha256':base.sha256_file(hp)},
                    {'method':'swift_l21','path':str(common.score_path(scale,dataset,'swift_l21',seed)),
                     'sha256':base.sha256_file(common.score_path(scale,dataset,'swift_l21',seed))}]
            clm=np.stack(cl_vec).mean(axis=0)
            hsm=np.stack(hsrm_vec).mean(axis=0)
            swm=np.stack(swift_vec).mean(axis=0)
            a={'family':'A_HSRM','scale':scale,'dataset':dataset,
               'contrast':'CL-LDSV raw - HSRM-matched',
               'cl_best8_mean':float(clm.mean()),'comparator_best8_mean':float(hsm.mean()),
               **bootstrap_difference(clm,hsm)}
            b={'family':'B_SWIFT','scale':scale,'dataset':dataset,
               'contrast':'CL-LDSV raw - SWIFT-L21',
               'cl_best8_mean':float(clm.mean()),'comparator_best8_mean':float(swm.mean()),
               **bootstrap_difference(clm,swm)}
            fam_a.append(a); fam_b.append(b)
            print(f"POST_STATS {scale}/{dataset} HSRM={a['mean_delta']:+.6f} SWIFT={b['mean_delta']:+.6f}",flush=True)

    if len(fam_a)!=6 or len(fam_b)!=6:
        raise RuntimeError('contrast family size mismatch')
    for rows in (fam_a,fam_b):
        adjusted=holm_adjust([float(x['p_two_sided']) for x in rows])
        for row,padj in zip(rows,adjusted):
            row['p_holm_6']=padj
            row['holm_significant_0p05']=bool(padj<0.05)

    outdir=R1_ROOT/'analysis'/'cl_ldsv_posthoc_stats'
    outdir.mkdir(parents=True,exist_ok=True)
    common.atomic_csv(outdir/'cl_vs_hsrm.csv',fam_a)
    common.atomic_csv(outdir/'cl_vs_swift.csv',fam_b)
    common.atomic_csv(outdir/'all_contrasts.csv',fam_a+fam_b)
    lines=['# CL-LDSV post-hoc paired Best@8 statistics','',
           f'Protocol SHA256: `{protocol_sha}`','',
           'Problem-cluster bootstrap: 10,000 replicates, seed 2025. '
           'Three seed-specific per-problem Best@8 vectors are averaged before resampling. '
           'Holm correction is applied separately within each predeclared six-contrast family.','',
           '## Raw CL-LDSV vs HSRM-matched','',
           '| Scale | Dataset | CL | HSRM | Delta | 95% CI | Holm p |','|---|---|---:|---:|---:|---:|---:|']
    for r in fam_a:
        lines.append(f"| {r['scale']} | {r['dataset']} | {r['cl_best8_mean']:.6f} | "
                     f"{r['comparator_best8_mean']:.6f} | {r['mean_delta']:+.6f} | "
                     f"[{r['ci95_low']:+.6f}, {r['ci95_high']:+.6f}] | {r['p_holm_6']:.6g} |")
    lines += ['','## Raw CL-LDSV vs SWIFT-L21','',
              '| Scale | Dataset | CL | SWIFT | Delta | 95% CI | Holm p |','|---|---|---:|---:|---:|---:|---:|']
    for r in fam_b:
        lines.append(f"| {r['scale']} | {r['dataset']} | {r['cl_best8_mean']:.6f} | "
                     f"{r['comparator_best8_mean']:.6f} | {r['mean_delta']:+.6f} | "
                     f"[{r['ci95_low']:+.6f}, {r['ci95_high']:+.6f}] | {r['p_holm_6']:.6g} |")
    report=R1_ROOT/'reports'/'CL_LDSV_POSTHOC_STATS.md'
    base.atomic_text(report,'\n'.join(lines)+'\n')

    manifest={'status':'PASS','schema_version':'CL_LDSV_POSTHOC_STATS_V1',
              'stage':'CL-LDSV-POST-1','completed_utc':base.utc_now(),
              'protocol_sha256':protocol_sha,'bootstrap_replicates':REPS,
              'bootstrap_seed':BOOTSTRAP_SEED,'holm_family_sizes':{'HSRM':6,'SWIFT':6},
              'source_score_files':source_scores,'family_hsrm':fam_a,'family_swift':fam_b,
              'report':str(report),'report_sha256':base.sha256_file(report)}
    mp=R1_ROOT/'manifests'/'CL_LDSV_POSTHOC_STATS'/'manifest.json'
    common.atomic_json(mp,manifest)
    common.atomic_json(R1_ROOT/'status'/'cl_ldsv_posthoc_stats.json',
                       {'stage':'CL-LDSV-POST-1','status':'PASS','phase':'COMPLETE',
                        'protocol_sha256':protocol_sha,'manifest':str(mp),
                        'report':str(report),'updated_utc':base.utc_now()})
    print('CL_LDSV_POSTHOC_STATS_PASS',flush=True)
    print(report,flush=True)


if __name__=='__main__':
    run()
