"""Verify sources and freeze Task55 before any new development predictions."""
from collections import defaultdict
import argparse
from datetime import datetime, timezone
import gzip
import re
import shutil

from common55 import *


def source_indexes():
    sums = {}
    for n in (T44 / "SHA256SUMS.txt", T52 / "TASK52_RELEASE_SHA256.txt", T54 / "SHA256SUMS.txt"):
        sums[n.parent] = {r[1]: r[0] for line in n.read_text().splitlines() if (r := line.split(maxsplit=1))}
    return sums


def archived(directory, name, sums):
    return identity(directory / name, sums[directory][name])


def models(lu):
    q = read(T44 / "P2_MODELS.json")
    q42 = T42 / "models/Qwen2.5-7B"
    qs = read(q42 / "VERIFIED.json")
    requested = {
        "QB": (q42, qs["id"], qs["revision"], {k:v["sha256"] for k,v in qs["files"].items()}),
        "QM": (Path(q["Q4"]["local_record"]["root"]), q["Q4"]["source_record"]["repo"], q["Q4"]["source_record"]["revision"],
               {**{Path(v["path"]).name:v["sha256"] for v in q["Q4"]["source_record"]["weight_files"]},
                "config.json":q["Q4"]["source_record"]["config_sha256"],
                "tokenizer.json":q["Q4"]["source_record"]["tokenizer_sha256"],
                "tokenizer_config.json":q["Q4"]["source_record"]["tokenizer_config_sha256"]}),
        "LB": (STORAGE / "model/Llama-3.2-3B", lu["base"]["repo"], lu["base"]["revision"], lu["base"]["model_files"]),
        "LM": (STORAGE / "model/FineMath-Llama-3B", lu["finemath"]["repo"], lu["finemath"]["revision"],
               {v["name"]:v["sha256"] for v in lu["finemath"]["files"]}),
    }
    ret = {}
    for m in MODELS:
        folder, repo, rev, family = requested[m]
        index = read(folder / "model.safetensors.index.json")["weight_map"]
        files = {*index.values(), "tokenizer.json", "tokenizer_config.json", "config.json", "model.safetensors.index.json"}
        refs = {n:identity(folder / n, family.get(n)) for n in sorted(files)}
        cfg = read(folder / "config.json")
        require((cfg["num_hidden_layers"], cfg["hidden_size"]) == (28, WIDTH[m]), f"model dimensions {m}")
        ret[m] = {"path":str(folder), "repo":repo, "revision":rev, "files":refs, "width":WIDTH[m], "layers":28,
                  "batch":2 if m.startswith("Q") else 4, "native_layer":21, "config":cfg}
        print("TASK55_MODEL_PASS", m, repo, rev, flush=True)
    return ret


def raw(path, off, expected, width, lengths):
    r = identity(path, expected)
    osi = identity(off)
    offsets = np.load(off, allow_pickle=False)
    require(np.array_equal(np.diff(offsets), lengths) and offsets[0] == 0, f"response alignment {path}")
    shape = [int(offsets[-1]), width]
    require(r["bytes"] == 2 * shape[0] * shape[1], f"raw extent {path}")
    return {"value":r, "offsets":osi, "shape":shape}


def meta_pair(rows, b, sp):
    q, c, y = split_keys(b, sp)
    require(len(q) == len(rows), "candidate count")
    require(all((p, int(i), int(v)) == (str(r["problem_id"]), int(r["candidate_index"]), int(r["label"]))
                for p,i,v,r in zip(q,c,y,rows,strict=True)), "candidate order or labels")


def tokenize(tok, rows, expected):
    from r1code.extraction_cde import build_verifier_text
    cumulative, response_offsets, step_offsets = [0], [0], [0]
    ids, indices, states = [], [], []
    delimiter = re.compile(r'(?:\.\n\n|:\n\n|\n\n|\.\n|:\n|\n)')
    cross = max_full = 0
    for a in range(0, len(rows), 192):
        part = rows[a:a+192]
        items = [build_verifier_text(r["problem"], r["solution_text"]) for r in part]
        out = tok([i[0] for i in items], add_special_tokens=True, return_offsets_mapping=True, truncation=False)
        for j, (row, (_,start), token, offsets) in enumerate(zip(part,items,out["input_ids"],out["offset_mapping"],strict=True), a):
            response = [k for k,(lo,hi) in enumerate(offsets) if hi > lo >= start]
            cross += sum(lo < start < hi for lo,hi in offsets)
            require(len(response) == int(expected[j]) and 0 < len(response) and len(token) <= 4096, "native response identity or context")
            ends = np.array([offsets[k][1]-start for k in response])
            require(np.diff(ends).min(initial=0) >= 0, "response offset order")
            cut = {len(ends)-1}
            for match in delimiter.finditer(row["solution_text"]):
                idx = int(np.searchsorted(ends, match.start(), side="right"))-1
                if idx >= 0:
                    cut.add(idx)
            ids.extend(token)
            indices.extend(response)
            states.extend(sorted(cut))
            cumulative.append(len(ids))
            response_offsets.append(len(indices))
            step_offsets.append(len(states))
            max_full = max(max_full, len(token))
    return {"ids":np.array(ids,np.int32), "token_offsets":np.array(cumulative,np.int64),
            "response_indices":np.array(indices,np.int32), "response_offsets":np.array(response_offsets,np.int64),
            "step_indices":np.array(states,np.int64), "step_offsets":np.array(step_offsets,np.int64)}, cross, max_full


def verify_clue_sources():
    configure_paths(ROOT, OLD, SGROOT)
    sg = read(T52 / "sg/source_semantics.json")
    refs = {}
    for f, r in sg.items():
        require(r["semantic_identity"] and r["upstream_commit"] == "6a1f99c6bed68c0252d8303e48d81e304afbff17", "SG author audit")
        refs[f] = identity(SGROOT / f, r["local_sha256"])
        identity(T52 / "sg/upstream" / f, r["upstream_sha256"])
    refs["HSRM"] = identity(HSRC,"29e50a1e156ceefe23f5af816937ca22b8ecd36a50fcdde36443e4feb7b53069")
    refs["CLUE"] = identity(CLUE52)
    refs["extractor"] = identity(ROOT / "r1code/extraction_cde.py")
    refs["R4"] = identity(R4)
    return refs


def old_scores(ds, b, sums, laudit, lfit, qbase):
    sources = {}
    for m in ("QB", "LB", "LM"):
        scores = {}
        line = {}
        for arm in INTERNAL:
            line[arm] = {}
            for seed in SEEDS:
                k = f"{arm}/{seed}"
                if m == "QB":
                    h = qbase[ds]["runs"][str(seed)][{"L4":"L25","S4":"S25"}.get(arm,arm)]
                    sc = identity(T42/h["selected_scores"],h["selected_scores_sha256"])
                    cp = identity(T42/h["checkpoint"],h["checkpoint_sha256"])
                    v = arrays(sc["path"])["score"]
                    rec = {"epoch":h["selected_epoch"],"historical_s":h["actual_train_seconds"],"params":h["params"]}
                    require(abs(metric_points(v,b)[1] - h["trace"][rec["epoch"]]["pair_macro"]) < 1e-11, "Qwen Base selection parity")
                elif m == "LB":
                    h = laudit["history"][ds][k]
                    require(lfit["base_live_replay"][ds][arm][str(seed)]["status"] == "BITWISE_SCORE_MATCH", "Task54 Base replay")
                    sc = archived(T44,f"portable/math/llama3b/{ds}/ref_{seed}.npz",sums)
                    cp = identity(h["checkpoint"],h["sha256"])
                    v = arrays(sc["path"])[arm]
                    require(byte_sha(v) == h["score_bytes_sha256"], "Task54 Base score bytes")
                    rec = {"epoch":h["epoch"],"historical_s":h["fit_compute_s_recorded"],"params":403925}
                else:
                    h = lfit["head_manifest"][ds][k]
                    sc = identity(h["selected_score"],h["selected_score_sha256"])
                    cp = identity(h["selected_checkpoint"],h["selected_checkpoint_sha256"])
                    v = arrays(sc["path"])["score"]
                    rec = {"epoch":h["selected_epoch"],"historical_s":h["fit_wall_s"],"params":h["params"]}
                    require(abs(metric_points(v,b)[1] - h["trace"][rec["epoch"]]["pair_macro"]) < 1e-11, "FineMath selection parity")
                require(v.shape == b["labels"].shape and np.isfinite(v).all(), "internal score coverage")
                scores[f"{arm}_{seed}"] = v
                line[arm][str(seed)] = {**rec,"checkpoint":cp,"score_source":sc}
        target = save(INPUT/f"{m}_{ds}_old.npz",**scores)
        sources[m] = {"score":target,"runs":line}
    return sources


def qmath_scores(binds, sums, t44):
    folder = T52 / "stats/all_dev"
    source = identity(folder/"TASK52_ALL_CANDIDATE_SCORES.csv.gz")
    t52points = csv_rows(folder/"TASK52_SAME_POOL_METRICS.csv")
    scores = defaultdict(dict)
    indices = {ds:{(str(q),int(c)):i for i,(q,c) in enumerate(zip(b["problem_id"],b["candidate_index"],strict=True))}
               for ds,b in binds.items()}
    expected = {ds:b["labels"] for ds,b in binds.items()}
    with gzip.open(source["path"],"rt",newline="") as file:
        for row in csv.DictReader(file):
            require(row["split"] in ("train","dev"), "Task52 development-only archive")
            m = T52_METHOD.get((row["model"],row["variant"]))
            if m is None or row["split"] != "dev":
                continue
            ds = row["dataset"]
            i = indices[ds][(row["problem_id"],int(row["candidate_id"]))]
            require(int(row["label"]) == expected[ds][i], "Task52 label identity")
            s = row["seed"]
            cell = scores[ds].setdefault(f"{m}_{s}",np.full(len(expected[ds]),np.nan))
            v = float(row["score"])
            require(np.isnan(cell[i]) and np.isfinite(v), "Task52 duplicate/missing dev score")
            cell[i] = v
    ext = defaultdict(lambda: defaultdict(dict))
    for row in t52points:
        require(row["split"] in ("train","dev"), "only Task52 development metrics")
        m = T52_METHOD.get((row["model"],row["variant"]))
        if m and row["split"] == "dev" and row["metric"] in METRICS:
            ext[row["dataset"]][m][row["metric"]] = float(row["estimate_pct"])
    sg = read(archived(T52,"sg/FINAL_HEADS.json",sums)["path"])
    hs = read(archived(T52,"hsrm/identity.json",sums)["path"])
    out = {}
    for ds,b in binds.items():
        require(len(scores[ds]) == 23 and all(np.isfinite(v).all() for v in scores[ds].values()), "Task52 missing score streams")
        history = t44[f"7b/{ds}"]
        runs = defaultdict(dict)
        for seed in SEEDS:
            ref = arrays(archived(T44,f"portable/math/7b/{ds}/ref_{seed}.npz",sums)["path"])
            hsck = hs["heads"][f"{ds}_{seed}"]
            runs["HS"][str(seed)] = {"checkpoint":identity(hsck["checkpoint"],hsck["checkpoint_sha256"]),
                                      "historical_s":hsck["historical_wall_seconds_including_training_and_dev"],"params":hsck["params"]}
            for a in INTERNAL:
                require(np.array_equal(ref[a],scores[ds][f"{a}_{seed}"]), "Task52 internal archival score exactness")
                h = history["reference"][str(seed)][a]
                runs[a][str(seed)] = {"checkpoint":identity(h["checkpoint"],h["sha256"]),"params":469461,
                                     "historical_s":h.get("actual_train_seconds")}
            for a,layer in (("SG28",28),("SG21",21)):
                ref = next(r for r in sg["ckpts"] if (r["dataset"],r["layer"],r["seed"]) == (ds,layer,seed))
                runs[a][str(seed)] = {"checkpoint":identity(ref["path"],ref["sha256"]),"params":1404388,
                                      "historical_s":ref["frozen_train_seconds"],"epoch":ref["best_epoch"]}
        for a,tag in (("CL","lastlayer_response_span"),("CA","all_layers_response_span")):
            p = T52 / "clue" / f"{ds}_{tag}_centroids.npy"
            c = identity(p, sums[T52].get(str(p.relative_to(T52))))
            runs[a]["deterministic"] = {"center":c,"params":0}
        for a in METHODS:
            sds = ["deterministic"] if a in ("CL","CA") else SEEDS
            p = np.mean([metric_points(scores[ds][f"{a}_{s}"],b) for s in sds],axis=0)*100
            require(a in ext[ds] and np.max(np.abs(p-[ext[ds][a][k] for k in METRICS]))<1e-7,"Task52 historical point replay")
        out[ds] = {"score":save(INPUT/f"QM_{ds}_old.npz",**scores[ds]), "runs":dict(runs),"source":source}
    return out


def r4_native_gsm():
    from sg_ldsv.model import SGLDSVHead
    from vfrm.heads import create_head
    import torch
    selection = ROOT / "manifests/R4/val_selection_frozen.json"
    sel = read(selection)
    frozen = read(ROOT / "manifests/R4/stage_manifest.json")
    identity(selection, frozen["selection_manifest_sha256"])
    locked = {r["checkpoint_sha256"] for r in sel["records"]}
    family = {}
    for seed in SEEDS:
        p = ROOT/f"checkpoints/r4_llama/llama32_3b/gsm8k/sg_ldsv/seed_{seed}/run_result.json"
        r = read(p)
        require(r["best_checkpoint_sha256"] in locked and not r["test_accessed_during_training"] and r["status"] == "PASS", "R4 native freeze")
        require(r["validation_pairs"]["final_pair_count"] == N["gsm8k"][5] and r["train_pairs"]["final_pair_count"] == N["gsm8k"][4], "R4 native train pairs")
        cp = identity(r["best_checkpoint"],r["best_checkpoint_sha256"])
        chk = torch.load(cp["path"], map_location="cpu", weights_only=True)
        v, u = create_head("sg_ldsv",d=3072).eval(), SGLDSVHead(3072).eval()
        for module in (v,u):
            module.load_state_dict(chk["head_state_dict"],strict=True)
        with torch.inference_mode():
            fixture = torch.from_numpy(np.random.default_rng(25021).normal(size=(3,11,3072)).astype("float32"))
            mask = torch.arange(11)[None,:] < torch.tensor([4,11,7])[:,None]
            require(torch.equal(v(fixture,mask)["score"],u(fixture,mask)["score"]), "R4/current SG architecture exactness")
        family[str(seed)] = {"checkpoint":cp,"source":identity(p),"epoch":r["best_epoch"],"historical_s":r["wall_seconds"],
                             "expected_pair_macro":r["best_val_pair_macro"],"params":r["trainable_parameters"]}
    return family


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seal", action="store_true")
    args = ap.parse_args()
    require(not LOCK.exists(), "Task55 is already sealed")
    audited = INPUT/"DATA_AUDIT.json"
    if args.seal:
        tag = read(audited)
        require(tag["status"] == "TASK55_INPUTS_VERIFIED", "incomplete data audit")
        tag.update(status="TASK55_FROZEN_BEFORE_NEW_DEVELOPMENT_SCORING",time_utc=datetime.now(timezone.utc).isoformat(),
                   audit=identity(audited), software={n:identity(D/n) for n in ("common55.py","preflight55.py","engine55.py","stats55.py","run55.sh")})
        write(LOCK,tag)
        print("TASK55_FREEZE_PASS",sha(LOCK),tag["disk"],flush=True)
        return
    configure_paths(ROOT, OLD, SGROOT)
    from r1code.extraction_cde import load_tokenizer
    sums = source_indexes()
    llock = read(archived(T54,"TASK54_LOCK.json",sums)["path"])
    laudit = read(identity(T54/"inputs/BASE_AUDIT.json",llock["base_audit_sha256"])["path"])
    lfit = read(archived(T54,"results/FIT_RECEIPT.json",sums)["path"])
    lf = read(archived(T54,"results/FINEMATH_CACHE_RECEIPT.json",sums)["path"])
    require(lfit["slots"] == 24 and lf["status"] == "FULL_COVERAGE", "Task54 completion")
    sources = verify_clue_sources()
    mod = models(llock)
    tokens = {m:load_tokenizer(Path(mod[m]["path"])) for m in MODELS}
    qb = read(T42/"BASE_CACHE_7b.json")
    qhead = read(T42/"BASE_HEADS_7b.json")
    t44 = read(T44/"P1_SOURCE_MANIFEST.json")
    qmath_raw = EX/"AIJ-Task24-Independent-Pooling-Pilot/raw_cache"
    qmath_sources = read(qmath_raw/"manifest.json")["groups"]
    binds, bound, rawdata, steps, coverage, reused = {}, {}, {}, {}, {}, {}
    for ds in DATA:
        b = binds[ds] = arrays(T42/f"bindings/7b/{ds}.npz")
        compare = (arrays(archived(T44,f"portable/math/7b/{ds}/binding.npz",sums)["path"]),
                   arrays(checked({**llock["pair_and_group_bindings"][ds],"bytes":Path(llock["pair_and_group_bindings"][ds]["path"]).stat().st_size})))
        for x in compare:
            for k in ("questions","plan","problem_id","candidate_index","labels","val_pairs"):
                require(np.array_equal(b[k],x[k]), f"matched four-model dev binding {ds}/{k}")
        require(b["plan"].shape == (N[ds][3],50,8) and b["val_pairs"].shape == (N[ds][5],3), "official development size")
        bound[ds] = identity(T42/f"bindings/7b/{ds}.npz")
        rawdata[ds],steps[ds],coverage[ds] = {},{},{}
        reused[ds] = old_scores(ds,b,sums,laudit,lfit,qhead)
        for sp in SPLITS:
            g = f"{ds}_{sp}"
            can = identity(CAN/f"{g}.jsonl",llock["data_sources"][ds][sp]["canonical_sha256"])
            rows = records(can["path"])
            meta_pair(rows,b,sp)
            require(all(r["split"] == sp and r["dataset"] == ds for r in rows), "train/val routing")
            require(len(rows) == N[ds][0 if sp == "train" else 1], "same pool size")
            require(not any("<think>" in r["solution_text"] and "</think>" in r["solution_text"] for r in rows), "CLUE response span scope")
            rawdata[ds][sp],steps[ds][sp],coverage[ds][sp] = {},{},{}
            plans = {}
            for m in MODELS:
                if m == "QB":
                    s = qb[g]
                    h,o,digest = T42/s["file"],T42/s["offsets"],s["sha256"]
                    identity(o,s["offsets_sha256"])
                    require(s["weights_revision"] == mod[m]["revision"],"Q Base cache backbone hash")
                elif m in ("LB","LM"):
                    s = (laudit["cache_sources"] if m == "LB" else lf["cache"])[ds][sp]
                    h,o,digest = Path(s["path"]),Path(s["offsets"]),s["sha256"]
                else:
                    s = qmath_sources[g]
                    h,o,digest = qmath_raw/g/"hidden.f16.mmap",qmath_raw/g/"offsets.npy",s["sha256"]
                    meta_pair(records(identity(qmath_raw/g/"candidate_meta.jsonl",s["candidate_meta_sha256"])["path"]),b,sp)
                    identity(o,s["offsets_sha256"])
                lengths = np.diff(np.load(o,allow_pickle=False))
                rawdata[ds][sp][m] = {"28":raw(h,o,digest,WIDTH[m],lengths)}
                plan,cross,max_input = tokenize(tokens[m],rows,lengths)
                if m == "LM":
                    old = arrays(llock["data_sources"][ds][sp]["file"])
                    require(all(np.array_equal(plan[a],old[z]) for a,z in (("ids","ids"),("token_offsets","offsets"),
                          ("response_indices","response_idx"),("response_offsets","response_offsets"))), "FineMath exact Task54 token plan")
                if m == "QM":
                    hs = arrays(ROOT/f"analysis/hsrm_matched/boundaries/7b/{g}.npz")
                    require(np.array_equal(hs["indices"], plan["step_indices"]) and np.array_equal(hs["offsets"],plan["step_offsets"]), "Task52 HSRM boundary replay")
                plans[m] = plan
                counts = np.diff(plan["step_offsets"])
                coverage[ds][sp][m] = {"candidates":len(rows),"response_states":int(plan["response_offsets"][-1]),
                   "input_tokens":int(plan["token_offsets"][-1]),"max_input_tokens":max_input,"omitted_boundary_crossers":cross,
                   "boundary_states":int(counts.sum()),"single_boundary_candidates":int((counts==1).sum()),
                   "two_positions":int(np.minimum(lengths,2).sum()),"quarter_states":int(((lengths+3)//4).sum()),
                   "max_response_tokens":int(lengths.max()),"canonical":can,"pad_id":int(tokens[m].pad_token_id)}
                if m == "LB" and ds == "gsm8k":
                    folder = ROOT/f"caches/geo_s2_001/llama32_3b/block_21/{g}"
                    mr = read(folder/"cache_manifest.json")
                    require(mr["status"] == "PASS" and mr["canonical_sha256"] == can["sha256"] and mr["readout_block_one_based"] == 21, "geo native Llama 21")
                    mf = mr["model"]["phaseb_manifest_model_record"]["weight_files"]
                    require(all(w["sha256"] == mod[m]["files"][Path(w["path"]).name]["sha256"] for w in mf), "geo native Llama weights")
                    meta = identity(folder/"candidate_meta.jsonl",mr["files"]["candidate_meta.jsonl"]["sha256"])
                    meta_pair(records(meta["path"]),b,sp)
                    rawdata[ds][sp][m]["21"] = raw(folder/"hidden.f16.mmap", folder/"offsets.npy",
                                                     mr["files"]["hidden.f16.mmap"]["sha256"], WIDTH[m], lengths)
                steps[ds][sp][m] = save(INPUT/f"{m}_{g}_tokens.npz",**plan)
                print("TASK55_INPUT_PASS",m,g,len(rows),int(lengths.sum()),flush=True)
            require(all(np.array_equal(plans["LB"][k],plans["LM"][k]) for k in plans["LB"]), "paired Llama tokenizer/masks")
            coverage[ds][sp]["QB"]["identical_token_plan_to_QM"] = all(np.array_equal(plans["QB"][k],plans["QM"][k]) for k in plans["QB"])
    q = qmath_scores(binds,sums,t44)
    for ds in DATA:
        reused[ds]["QM"] = q[ds]
    # R4 heads are candidate reuse, contingent on live Layer-21 score and selection replay.
    native = r4_native_gsm()
    max_stage = max(sum(rawdata[d][s][m]["28"]["value"]["bytes"] for s in SPLITS) for d in DATA for m in NEW)
    dev_delta = sum(N[d][1] * 28 * WIDTH[m] * 4 for d in DATA for m in NEW)
    available = shutil.disk_usage(D).free
    require(available > max_stage+dev_delta+3*2**30, "insufficient disk for single-dataset layer and analysis archive")
    tag = {"status":"TASK55_INPUTS_VERIFIED","time_utc":datetime.now(timezone.utc).isoformat(),
           "scope":"historical train/val GSM8K and MATH only","models":mod,"raw":rawdata,"tokens":steps,"coverage":coverage,
           "bindings":bound,"historical":reused,"llama_native_gsm_replay":native,"sources":sources,
           "disk":{"available":available,"peak_one_native_layer":max_stage,"new_dev_deltas":dev_delta},
           "statistics":{"draws":10000,"seed":2025,"unit":"original question","same_R9":True,
                        "metrics":METRICS,"contrast_directions":"method minus E/F/L4, Math minus Base, family rank and interaction",
                        "uncorrected":"exploratory"},
           "protocol":{"CLUE":"Task52 raw deltas, candidate-class means, negative mean positive-centre distance",
                 "SG":"Task52 author model and pair order, 5 epoch max, earliest best strict validation Pair-Macro, patience 2",
                 "HSRM":"Task52 historical adaptation, fixed step 1000, 8 problems per step, zero dev checkpoint selection",
                 "extraction":"frozen adjacent original batches, Qwen 2 Llama 4, BF16 -> FP16, block 21/28 pre-final norm",
                 "pilot":"training-only fixed subset, measured GPU costs and historical Task52 budget gate",
                 "seeds":SEEDS}}
    write(audited,tag)
    print("TASK55_DATA_AUDIT_PASS",sha(audited),tag["disk"],flush=True)


if __name__ == "__main__":
    main()
