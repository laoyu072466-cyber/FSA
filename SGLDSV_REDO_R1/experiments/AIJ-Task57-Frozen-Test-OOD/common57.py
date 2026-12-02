"""Frozen source identities, pool definitions, and shared operations for Task57."""
from datetime import datetime, timezone
from pathlib import Path
import csv
import hashlib
import importlib.util
import json
import sys

import numpy as np


D = Path(__file__).resolve().parent
EX, ROOT = D.parent, D.parent.parent
OLD = ROOT.parent / 'SGLDSV_REDO'
CAN = OLD / 'data_canonical'
P2 = EX / 'AIJ-Task44P1P2-Budget-HH-SVAMP'
T45 = EX / 'AIJ-Task45-Equal-Budget-Views'
T46 = EX / 'AIJ-Task46-Phase25-Alignment'
T47 = EX / 'AIJ-Task47-Discriminative-Subspace'
T52 = EX / 'AIJ-Task52-Combined-Four-Baselines'
T53 = EX / 'AIJ-Task53-SVAMP-OOD'
T55 = EX / 'AIJ-Task55-Four-Backbone-Baselines'
T56 = EX / 'AIJ-Task56-Cross-Backbone-View-Alignment'
IN, OUT, LOG = D / 'inputs', D / 'results', D / 'logs'
LOCK = D / 'TASK57_PROTOCOL_LOCK.json'
MODELS = {'QB':'Qwen2.5-7B Base','QM':'Qwen2.5-Math-7B','LB':'Llama-3.2-3B Base','LM':'FineMath-Llama-3B'}
BRIDGES = ('QM','QB','LM')
NEW = ('QB','LB','LM')
TARGETS = ('test','svamp')
POOLS = {'dev':'GSM8K 历史开发','test':'GSM8K 固定历史测试','svamp':'SVAMP 历史 OOD'}
SIZES = {'dev':(189,2988),'test':(1142,17925),'svamp':(883,13941)}
CANONICAL = {'dev':'gsm8k_val','test':'gsm8k_test','svamp':'svamp_test'}
SEEDS = ('42','123','456')
METHODS = dict(zip(('E','F','L4','S4','CL','CA','SG28','SG21','HS'),
    ('Endpoint','Full-LME','Last25','Spread25','CLUE 末层','CLUE 全层','SG-LDSV 同末层','SG-LDSV 原生层','HSRM 步骤边界'), strict=True))
EXTERNAL = dict(zip(('QwenPRM','ReasonFlux-PRM-7B','Eurus-RM-7B','InternLM2-1.8B-Reward','ReasonFlux-PRM-1.5B'),
    ('Qwen2.5-Math-PRM-7B','ReasonFlux-PRM-7B','Eurus-RM-7B','InternLM2-1.8B-Reward','ReasonFlux-PRM-1.5B'), strict=True))
ALIAS52 = {
    ('Endpoint','historical'):'E', ('Full','historical'):'F', ('Last25','historical'):'L4', ('Spread25','historical'):'S4',
    ('CLUE','lastlayer_response_span'):'CL', ('CLUE','all_layers_response_span'):'CA',
    ('SG-LDSV','matched_layer_28'):'SG28', ('SG-LDSV','native_layer_21'):'SG21',
    ('HSRM','paper_reimplementation_reencoded_step_boundaries'):'HS', ('QwenPRM','OFFICIAL_PRODUCT'):'QwenPRM',
    ('Eurus-RM-7b','OFFICIAL_SCALAR'):'Eurus-RM-7B', ('internlm2-1_8b-reward','OFFICIAL_CHAT_SCALAR_BF16'):'InternLM2-1.8B-Reward',
    ('ReasonFlux-PRM-1.5B','OFFICIAL_SCALAR'):'ReasonFlux-PRM-1.5B', ('ReasonFlux-PRM-7B','ARCHIVED_STEP_MEAN'):'ReasonFlux-PRM-7B',
}
ALIAS53 = dict(zip(('Endpoint','Full','Last25','Spread25','CLUE-L28','CLUE-All','SG-LDSV-L28','SG-LDSV-L21','HSRM'),METHODS,strict=True))
VIEWS = {'F':'BinHead25','L':'BinTail25'}
OTHER = {'F':'L','L':'F'}
MAPS = {'Native':'原生','Cross':'直接交换','P32_ref':'P32','G8':'G8','P8':'PCA8'}
METRICS = ('Best@8','Pair-Macro','AUROC')
SPARSE_CONTRASTS = (('F','E'),('L4','E'),('S4','E'),('L4','F'),('S4','F'))
EXTERNAL_CONTRASTS = tuple((a,b) for a in ('F','L4','S4') for b in ('SG28','SG21','HS'))
BRIDGE_FAMILIES = ('native_full','loss','gain','half_recovery','residual','g8_pca','g8_p32','g8_retention','asymmetry')
DRAW_SEEDS = {'dev':2025,'test':102025,'svamp':202025}
DRAWS = 10000
UNIT = {'bootstrap_draws':DRAWS,'rng':'PCG64','seeds':DRAW_SEEDS,'unit':'original question, all groups and seeds carried together',
    'scores':'within-pool paired, across distinct pools independent draws',
    'best':'50 exact R9 eight-candidate groups, all original questions equal, highest-score ties fractional',
    'pair':'all within-question positive-negative pairs, strict >, equal mixed questions, no pair denominator for unmixed questions',
    'auc':'global candidate Mann–Whitney with half ties, bootstrap question multiplicities weight candidates',
    'composition':'M=0..8; two-pool symmetric Kitagawa using average composition and average within-M rate, common support reported',
    'adjustment':'95% per-family max absolute standardized centered bootstrap for Best@8; pair-macro, AUROC and all other intervals per-contrast percentile',
    'sparse_contrasts':SPARSE_CONTRASTS,'external_contrasts':EXTERNAL_CONTRASTS,'bridge_families':BRIDGE_FAMILIES,
    'gates':{'native_full_pp':5.0,'P32_fraction':0.50,'G8_fraction':0.75},
    'test_access':'GSM8K exact historical fixed test and Task53 historical SVAMP only, no other target pools or labels used for any fitted quantity'}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def utc():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.partial')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def byte_sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def ident(path, expected=None):
    p = Path(path)
    v = sha(p)
    require(expected is None or expected == v, f'asset hash mismatch {p}')
    stat = p.stat()
    return {'path':str(p),'sha256':v,'bytes':stat.st_size,'mtime_ns':stat.st_mtime_ns}


def pinned(record, digest=True):
    if isinstance(record, str):
        return Path(record)
    path = Path(record['path'])
    stat = path.stat()
    require(stat.st_size == record['bytes'], f'changed length {path}')
    if digest:
        require(sha(path) == record['sha256'], f'changed hash {path}')
    else:
        require(stat.st_mtime_ns == record['mtime_ns'], f'changed mtime {path}')
    return path


def sums(path):
    return {p.strip().lstrip('*'):h for line in path.read_text().splitlines() if line.strip()
            for h,p in [line.split(maxsplit=1)]}


def bundled(root, manifest, rel):
    return ident(root / rel, sums(root / manifest)[rel])


def arr(path):
    with np.load(path, allow_pickle=False) as z:
        return dict(z)


def save(path, **values):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.partial')
    with tmp.open('wb') as f:
        np.savez_compressed(f, **values)
    tmp.replace(path)
    return ident(path)


def rows(path):
    with Path(path).open() as f:
        return [json.loads(line) for line in f if line.strip()]


def csvrows(path):
    with Path(path).open(newline='') as f:
        return list(csv.DictReader(f))


def paths(*values):
    for p in reversed(values):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


def frozen(program=None):
    lock = read(LOCK)
    require(lock['status'] == 'TASK57_FROZEN_BEFORE_TARGET_SCORING', 'Task57 protocol absent')
    require((D/'TASK57_PROTOCOL_SHA256.txt').read_text().split()[0] == sha(LOCK), 'changed protocol digest')
    if program:
        for file in ('common57.py', program):
            pinned(lock['code'][file])
    return lock


def mask_indices(n, mode):
    require(n>0, 'empty response')
    if mode == 'E':
        return np.asarray([n-1])
    if mode in ('F','SG21','SG28'):
        return np.arange(n)
    k = (n+3)//4
    j = np.arange(k)
    lo,hi = j*n//k, (j+1)*n//k-1
    if mode=='L4':
        return n-k+j
    if mode=='S4':
        return (lo+hi)//2
    if mode=='BinHead25':
        return lo
    require(mode=='BinTail25', f'unknown positions {mode}')
    return hi


def case_dir(pool, model):
    return OUT / pool / model


def expected_streams(model, include_main=True):
    streams = {f'{k}_{s}' for k in METHODS for s in (('deterministic',) if k in ('CL','CA') else SEEDS)} if include_main else set()
    if model in BRIDGES:
        streams |= {f'B_{v}_{a}_{s}' for v in VIEWS for a in MAPS for s in SEEDS}
    return streams
