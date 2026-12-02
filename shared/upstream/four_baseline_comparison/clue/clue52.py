"""Task52 CLUE paper implementation. Reads only explicitly named train / val caches."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import resource
import time

import numpy as np

R1 = Path('/root/autodl-tmp/SGLDSV_REDO_R1')
CAN = Path('/root/autodl-tmp/SGLDSV_REDO/data_canonical')
RAW = R1 / 'experiments/AIJ-Task24-Independent-Pooling-Pilot/raw_cache'
OUT = Path(__file__).resolve().parent
WIDTH = 3584
HEADER = 'dataset split problem_id candidate_id model variant seed score label coverage_status'.split()


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def key(row):
    return str(row['problem_id']), int(row['candidate_index'])


def read_cache(dataset, split, delta_root=None):
    folder = RAW / f'{dataset}_{split}'
    meta_path = folder / 'candidate_meta.jsonl'
    meta = [json.loads(x) for x in meta_path.read_text().splitlines()]
    off = np.load(folder / 'offsets.npy', allow_pickle=False)
    assert len(meta) + 1 == len(off) and off[0] == 0
    lengths = np.diff(off)
    assert (lengths > 0).all() and np.array_equal(lengths, [r['response_tokens'] for r in meta])
    canon_path = CAN / f'{dataset}_{split}.jsonl'
    chars = {'samples': 0, 'empty_response_text': 0, 'explicit_think_pair': 0}
    ids = {}
    with canon_path.open() as f:
        for line in f:
            row = json.loads(line)
            ident = key(row)
            assert ident not in ids
            ids[ident] = int(row['label'])
            assert row['dataset'] == dataset and row['split'] == split
            sol = row['solution_text']
            assert isinstance(sol, str) and isinstance(row['problem'], str)
            chars['samples'] += 1
            chars['empty_response_text'] += int(not sol.strip())
            chars['explicit_think_pair'] += int('<think>' in sol and '</think>' in sol)
    assert len(ids) == len(meta) and len({key(r) for r in meta}) == len(meta)
    for i, r in enumerate(meta):
        assert r['dataset'] == dataset and r['split'] == split and r['row'] == i
        assert ids[key(r)] == r['label'] and r['label'] in (0, 1)
    if delta_root is None:
        hidden = np.memmap(folder / 'hidden.f16.mmap', dtype='<f2', mode='r', shape=(int(off[-1]), WIDTH))
        assert hidden.filename and os.path.getsize(hidden.filename) == int(off[-1]) * 2 * WIDTH

        def delta(ii):
            # Gold/prediction fields, prompts and labels are never passed to the scorer.
            return (hidden[off[ii + 1] - 1].astype(np.float64) -
                    hidden[off[ii]].astype(np.float64))[:, None, :]
        nlayer = 1
    else:
        p = delta_root / f'{dataset}_{split}'
        index_hash = (p / 'candidate_meta.sha256').read_text().split()[0]
        assert index_hash == digest(meta_path)
        values = np.load(p / 'deltas.npy', allow_pickle=False, mmap_mode='r')
        assert values.shape == (len(meta), 28, WIDTH)

        def delta(ii):
            return np.asarray(values[ii], dtype=np.float64)
        nlayer = 28
    audit = {'meta_sha256': digest(meta_path), 'canonical_sha256': digest(canon_path),
             'offsets_sha256': digest(folder / 'offsets.npy'), **chars,
             'problem_count': len({k[0] for k in ids})}
    return meta, lengths, delta, nlayer, audit


def frozen_indices(rows, ds, sp, n):
    return sorted(range(len(rows)), key=lambda i: hashlib.sha256(
        f'Task52-CLUE-S0|{ds}|{sp}|{key(rows[i])[0]}|{key(rows[i])[1]}'.encode()
    ).digest())[:n]


def fit(ds, rows, delta, nl, smoke):
    labels = np.array([r['label'] for r in rows])
    ii = np.arange(len(rows))
    if smoke:
        indices = frozen_indices(rows, ds, 'train', 96)
        ii = np.array([next(i for i in indices if labels[i] == k) for k in (0, 1)] + indices[:32])
        ii = np.unique(ii)
    totals = np.zeros((2, nl, WIDTH), np.float64)
    counts = np.bincount(labels[ii], minlength=2)
    assert (counts > 0).all()
    for j in range(0, len(ii), 32):
        block = ii[j:j+32]
        d = delta(block)
        assert np.isfinite(d).all()
        for cls in (0, 1):
            totals[cls] += d[labels[block] == cls].sum(axis=0)
    return totals / counts[:, None, None], counts.tolist()


def score(d, center):
    v = d - center[None, :, :]
    return -np.linalg.norm(v, axis=2).mean(axis=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('mode', choices=['smoke', 'full'])
    ap.add_argument('--delta-root', type=Path)
    ap.add_argument('--out', type=Path, default=OUT)
    args = ap.parse_args()
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    smoke = args.mode == 'smoke'
    if not smoke:
        assert (OUT.parent / 'TASK52_MANIFEST_LOCK.json').is_file() and (OUT.parent / 'RUN_PLAN.json').is_file()
    v = 'all_layers_response_span' if args.delta_root else 'lastlayer_response_span'
    audit = dict(variant=v, mode=args.mode, algorithm_sha256=digest(__file__), tasks={})
    target = out / f'{args.mode}_{v}.csv'
    with target.with_suffix('.tmp').open('w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(HEADER)
        for ds in ('gsm8k', 'math'):
            audit['tasks'][ds] = dslog = {}
            for sp in ('train', 'val'):
                meta, lengths, delta, nl, stat = read_cache(ds, sp, args.delta_root)
                if sp == 'train':
                    start = time.perf_counter()
                    centers, count = fit(ds, meta, delta, nl, smoke)
                    stat['centroid_wall_s'] = time.perf_counter() - start
                    stat['centroid_train_counts_neg_pos'] = count
                    if not smoke:
                        cp = out / f'{ds}_{v}_centroids.npy'
                        np.save(cp, centers, allow_pickle=False)
                        stat['checkpoint_sha256'] = digest(cp)
                ii = (np.array(frozen_indices(meta, ds, sp, 16)) if smoke else np.arange(len(meta)))
                if sp == 'train':
                    train_q = {key(r)[0] for r in meta}
                # Problem IDs can be split-relative. The unified lock checks normalized prompt disjointness.
                qs = np.quantile(lengths, [.25, .5, .75])
                bins = np.searchsorted(qs, lengths, side='left')
                timings = {}
                if not smoke:
                    for quart in range(4):
                        picks = np.flatnonzero(bins == quart)
                        if len(picks) < 8:
                            timings[str(quart+1)] = None
                            continue
                        panel = picks[np.linspace(0, len(picks)-1, num=8, dtype=int)]
                        score(delta(panel), centers[1])
                        ms = []
                        for rep in range(31):
                            t = time.perf_counter_ns()
                            score(delta(panel), centers[1])
                            ms.append((time.perf_counter_ns()-t)/1e6)
                        timings[str(quart+1)] = {'median_host_ms_batch8':float(np.median(ms)),
                                                 'gpu_peak_bytes':0, 'repeats':len(ms)}
                start = time.perf_counter()
                for j in range(0, len(ii), 32):
                    block = ii[j:j+32]
                    vals = score(delta(block), centers[1])
                    assert np.isfinite(vals).all()
                    for i, val in zip(block, vals):
                        r = meta[i]
                        writer.writerow([ds, 'dev' if sp == 'val' else 'train', *key(r),
                                         'CLUE', v, 'deterministic', format(val, '.17g'), r['label'], 'OK'])
                stat.update(scoring_wall_s_including_rows=time.perf_counter()-start,
                            warm_batch8_by_length_quartile=timings, quartile_token_breaks=qs.tolist(),
                            score_rows=len(ii), unique_read_positions=int(np.minimum(lengths[ii], 2).sum()),
                            response_tokens_available=int(lengths[ii].sum()),
                            state_vectors=int(nl*np.minimum(lengths[ii], 2).sum()),
                            read_layers=nl, score_parameters=nl*WIDTH, gradient_trained_parameters=0,
                            centroid_persisted_values=2*nl*WIDTH, new_gpu_seconds=0,
                            host_maxrss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
                dslog[sp]=stat
                print(ds, sp, args.mode, len(ii), flush=True)
    target.with_suffix('.tmp').replace(target)
    audit['score_sha256'] = digest(target)
    (out / f'{args.mode}_{v}.json').write_text(json.dumps(audit, indent=2) + '\n')


if __name__ == '__main__':
    main()
