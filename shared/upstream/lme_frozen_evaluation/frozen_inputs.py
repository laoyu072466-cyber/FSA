"""Bind the Pilot heads and Task57 target artifacts before the first new score."""
from __future__ import annotations
import ast
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
EX = ROOT.parent
PILOT = EX / "VC-LME-PILOT-01"
TASK57 = EX / "AIJ-Task57-Frozen-Test-OOD"
P2 = EX / "AIJ-Task44P1P2-Budget-HH-SVAMP"
sys.path.insert(0, str(PILOT))
from vc_inputs import (Evidence, MODEL, REVISION, SEEDS, VIEWS, WIDTH, arrays, array_sha, check,
                       manifest, now, read_json, save_arrays, sha, task57_mask_function, write_json)

POOLS = {"test": ("GSM8K 固定历史测试", "gsm8k", 1142, 17925),
         "svamp": ("SVAMP 历史 OOD", "svamp", 883, 13941)}
ARMS = ("C0", "C1", "C2", "C3")
DIAGNOSTICS = ("swap", "off")
INPUTS = ROOT / "inputs"
LOCK = ROOT / "VC_LME_FROZEN_EVAL_01_LOCK.json"
SOURCE_COMMIT = "23b437e24fda3d680006cd90d021894db3e91520"
SOURCE_LOCK = "95e83f633e92fc76a3c3ae9f4b12aec3c593d146bc34252eed838915b5c690e8"
T57_LOCK = "09521cfedd4e490d4baf5212bf85de440cc0a8983879b9c8540a233bfc51c452"
BOOT_SEEDS = {"test": 102025, "svamp": 202025}
DRAWS = 10000
WARN_SECONDS = 14400.
MAX_SECONDS = 21600.
REPLAY_SHA = "9ecfcfc2c5fe9385620d29a19821a832627dc331c114a84a2224b5891b7f971b"
PILOT_REPORT_SHA = "07d3b1f50cbca9342d00664af7de1c79357122d5301cf5a73a1b0cc70959895b"


def subkeys(path, names):
    with np.load(path, allow_pickle=False) as bundle:
        return {key: bundle[key] for key in names}


def atom_json(path, obj):
    with tempfile.TemporaryDirectory(prefix=".seal-", dir=path.parent) as scratch:
        staged = Path(scratch) / path.name
        write_json(staged, obj)
        os.link(staged, path)


def check_stat(record):
    p = Path(record["path"])
    st = p.stat()
    check((st.st_size, st.st_mtime_ns) == (record["bytes"], record["mtime_ns"]), f"File metadata changed: {p}")
    return p


def pure_definitions(path, names, scope):
    tree = ast.parse(path.read_bytes())
    selected = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    check(len(selected) == len(names), f"Expected pure definitions: {path}")
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), "exec"), scope)
    return {name: scope[name] for name in names}


def read_jsonl(path):
    import json
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def pilot_assets(e):
    from vc_train import JointLME, count_tensors, load_checkpoint, tensor_hashes
    import torch

    log = e.pin(ROOT / "logs" / "pilot_cpu_source_verify.log")
    check(f"CPU_REPLAY_MATCHED PILOT_PASSED_EXPLORATORY {REPLAY_SHA} {PILOT_REPORT_SHA}" in log.read_text(),
          "Pilot scores-only verify receipt")
    policy = read_json(e.pin(PILOT / "PROTOCOL_LOCK.json", SOURCE_LOCK))
    check(subprocess.check_output(["git", "show", f"{SOURCE_COMMIT}:PROTOCOL_LOCK.json"], cwd=PILOT) ==
          (PILOT / "PROTOCOL_LOCK.json").read_bytes(), "Pilot Git identity")
    for name, digest in policy["code_sha256"].items():
        e.pin(PILOT / name, digest)
    preflight = read_json(e.pin(PILOT / "GPU_PREFLIGHT.json"))
    finish = read_json(e.pin(PILOT / "GPU_COMPLETE.json"))
    scores = read_json(e.pin(PILOT / "SCORES_REPLAY.json", REPLAY_SHA))
    e.pin(PILOT / "VC_LME_PILOT_01_REPORT.md", PILOT_REPORT_SHA)
    e.pin(PILOT / "HANDOFF_INTERNAL.md")
    check(finish["status"] == "12_CELLS_SEALED" and finish["cells"] == [f"{a}/{s}" for a in ARMS for s in SEEDS] and
          scores["status"] == "PILOT_PASSED_EXPLORATORY" and all(scores["gate"]["passes"]) and
          finish["commit"] == preflight["commit"] == scores["train_commit"] == SOURCE_COMMIT and
          finish["protocol_sha256"] == preflight["protocol_sha256"] == scores["protocol_sha256"] == SOURCE_LOCK,
          "Pilot completion identity")
    e.pin(PILOT / "vc_report.py", scores["score_analysis_code_sha256"])
    inputs = read_json(e.pin(PILOT / "inputs" / "receipt.json", policy["inputs_sha256"]))
    check(inputs["status"] == "INPUTS_VERIFIED" and inputs["model"]["revision"] == REVISION, "Pilot data provenance")
    for name, digest in inputs["local_files"].items():
        e.pin(PILOT / "inputs" / name, digest)
    b = arrays(PILOT / "inputs" / "binding.npz")
    check((len(b["train_label"]), len(b["labels"]), b["plan"].shape) == (26967, 2988, (189, 50, 8)),
          "Pilot training/development population shape")
    check([array_sha(b[f"order_{i}"]) for i in range(1, 6)] == inputs["pair_order_sha256"], "Pilot five pair orders")
    for split in ("train", "val"):
        item = inputs["splits"][split]
        for k in ("offsets", "metadata", "canonical"):
            e.pin(item["mmap"][k], item["mmap"][k + "_sha256"])
        check_stat(item["mmap"])
        mask = arrays(PILOT / "inputs" / f"positions_{split}.npz")
        check(all(array_sha(mask[v]) == item["positions_sha256"][v] for v in VIEWS) and
              int(mask["offsets"][-1]) == item["states_per_view"], f"Pilot view index and access: {split}")
    refs = {}
    for seed in SEEDS:
        seed = str(seed)
        expected = inputs["native"][seed]
        init_path = e.pin(expected["initial"], expected["initial_sha256"])
        init = load_checkpoint(init_path, expected["initial_sha256"])["head"]
        check(tensor_hashes(init) == expected["initial_tensors"], f"Pilot shared initial tensors {seed}")
        for a in ARMS:
            row = scores["points"][a][seed]
            run = row["run"]; trace = row["trace"]
            path = PILOT / "runs" / a / f"seed_{seed}"
            check(read_json(e.pin(path / "sealed_run.json")) == run, f"Sealed Pilot cell: {a}/{seed}")
            ident = run["identity"]
            e0, ep = trace[0], run["selected_epoch"]
            best = max(trace[1:], key=lambda v: v["selection"])["epoch"]
            check(ident["arm"] == a and ident["seed"] == int(seed) and ident["protocol_sha256"] == SOURCE_LOCK and
                  ident["initial_tensors"] == expected["initial_tensors"] and ep == best and
                  run["params"] == policy["arms"][a]["params"], f"Pilot frozen selection: {a}/{seed}")
            if a == "C3":
                check(ep == {"42":3, "123":1, "456":1}[seed], f"C3 original epoch {seed}")
            model = JointLME(init, policy["arms"][a]["rank"], int(seed))
            init_file = e.pin(path / "epoch_00" / "checkpoint.pt", e0["files"]["checkpoint.pt"])
            origin = torch.load(init_file, weights_only=True, map_location="cpu")
            check(origin["identity"] == ident and origin["epoch"] == 0 and
                  tensor_hashes(model.state_dict()) == tensor_hashes(origin["head"]), f"Pilot init replay: {a}/{seed}")
            rec = trace[ep]
            prefix = path / f"epoch_{ep:02d}"
            e.pin(prefix / "record.json", run["epoch_record_sha256"][ep])
            weight = e.pin(prefix / "checkpoint.pt", rec["files"]["checkpoint.pt"])
            dev = e.pin(prefix / "dev_scores.npz", rec["files"]["dev_scores.npz"])
            saved = torch.load(weight, weights_only=True, map_location="cpu")
            check(saved["identity"] == ident and saved["epoch"] == ep, f"Pilot weight contents: {a}/{seed}")
            model.load_state_dict(saved["head"], strict=True)
            counts = count_tensors(model)
            check(sum(counts.values()) == run["params"] and counts == preflight["seeds"][seed]["arms"][a]["tensors"] and
                  all(p.dtype == torch.float32 and torch.isfinite(p).all() for p in model.parameters()),
                  f"Pilot weights or parameters: {a}/{seed}")
            refs[f"{a}/{seed}"] = {
                "path": str(weight), "sha256": sha(weight), "epoch": ep, "arm": a, "seed": int(seed),
                "rank": policy["arms"][a]["rank"], "lambda": policy["arms"][a]["lambda"], "params": run["params"],
                "epoch_zero_sha256": sha(init_file), "dev_scores": str(dev), "dev_scores_sha256": sha(dev),
                "identity": ident,
            }
    print("PILOT_12_WEIGHTS_AND_EPOCHS_VERIFIED", flush=True)
    return refs, inputs, policy, preflight


def reconstruct_masks(lengths, mask, folder, pool):
    k = (lengths + 3) // 4
    offsets = np.r_[0, np.cumsum(k, dtype=np.int64)]
    payload = {name: np.empty(int(offsets[-1]), dtype=np.int32) for name in VIEWS}
    rules = {}
    for length in np.unique(lengths):
        t = int(length)
        n = (t + 3) // 4
        edge = np.arange(n + 1) * t // n
        indices = (edge[:-1], edge[1:] - 1)
        for view, value in zip(VIEWS, indices, strict=True):
            check(np.array_equal(mask(t, view), value) and len(value) == n and value[0] >= 0 and value[-1] < t,
                  f"Task57 {pool}/{view} index at length {t}")
        rules[t] = (*indices, len(np.intersect1d(*indices, assume_unique=True)))
    common = 0; any_overlap = 0
    for i, t in enumerate(lengths):
        h, v, overlap = rules[int(t)]
        sl = slice(offsets[i], offsets[i + 1])
        payload[VIEWS[0]][sl] = h
        payload[VIEWS[1]][sl] = v
        common += overlap; any_overlap += bool(overlap)
    save_arrays(folder / f"{pool}_positions.npz", offsets=offsets, **payload)
    return {"states": int(offsets[-1]), "full": int(lengths.sum()), "overlap": common,
            "overlap_candidates": any_overlap, "min_T": int(lengths.min()), "max_T": int(lengths.max()),
            "positions_sha256": {view: array_sha(p) for view, p in payload.items()}}


def bind_pool(e, t57, archive, index, pool, folder, mask, tokenizer, tokenize):
    _, dataset, nq, nc = POOLS[pool]
    pop = t57["populations"][pool]
    cached = t57["qm_cache"][pool]
    tok = t57["tokens"]["QM"][pool]
    p = e.pin_record(pop["replay"])
    old_p = e.pin_record(pop["binding"])
    old_id = "candidate_index" if pool == "svamp" else "candidate_id"
    cols = ("questions", "problem_id", "plan")
    binding = subkeys(p, (*cols, "candidate_id", "owner"))
    old = subkeys(old_p, (*cols, old_id))
    q, by, ci, plan, owner = (binding[k] for k in ("questions", "problem_id", "candidate_id", "plan", "owner"))
    check((len(q),len(by),len(ci),plan.shape) == (nq,nc,nc,(nq,50,8)) and
          len(set(zip(by.tolist(),ci.tolist()))) == nc and np.array_equal(by, q[owner]) and
          all(np.array_equal(old[k], binding[k]) for k in cols) and np.array_equal(old[old_id].astype(str), ci) and
          np.array_equal(by[plan], np.broadcast_to(q[:,None,None], plan.shape)) and
          np.all(np.diff(np.sort(plan, axis=-1),axis=-1)>0) and array_sha(plan) == pop["group_hash"],
          f"Canonical R9 membership and candidate order: {pool}")
    data = read_json(e.pin_record(pop["r9"]))["datasets"][dataset]["problems"]
    by_question = [{} for _ in range(nq)]
    for i,(j,v) in enumerate(zip(owner,ci,strict=True)):
        by_question[j][int(v)] = i
    for i, group in enumerate(data):
        lookup = by_question[i]
        ids = sorted(lookup) if pool=="test" else group["candidate_indices"]
        mapped = np.asarray([lookup[v] for v in ids])[np.asarray(group["subsets"]["8"])]
        check(str(group["problem_id"])==q[i] and np.array_equal(mapped,plan[i]), f"R9 frozen indices: {pool}/{i}")
    check(len(data)==nq, f"R9 original question set: {pool}")
    official = read_jsonl(e.pin_record(pop["canonical"]))
    text_rows = read_jsonl(e.pin_record(pop["unlabeled"]))
    keys = ("problem_id", "candidate_index", "problem", "solution_text")
    check(len(official)==len(text_rows)==nc and all(
        str(row["problem_id"])==i and str(row["candidate_index"])==j and
        all(row[k]==unlabeled[k] for k in keys)
        for row,unlabeled,i,j in zip(official,text_rows,by,ci,strict=True)), f"Canonical text and answer identity: {pool}")
    del official

    state = e.pin_record(cached["value"])
    if pool == "test":
        offsets = np.load(e.pin_record(cached["offsets"]),allow_pickle=False)
        orig = read_json(e.pin_record(cached["original_receipt"]))
        new = read_json(e.pin_record(cached["storage_receipt"]))
        check(orig["dtype"]=="float16" and orig["readout_block_one_based"]==28 and orig["hook_module_index_zero_based"]==27 and
              orig["canonical_sha256"]==new["canonical_sha256"]==pop["canonical"]["sha256"] and
              new["final28"] and orig["files"]["hidden.f16.mmap"]==new["files"]["hidden.f16.mmap"] and
              cached["original_hidden_bytes_equal"] and np.array_equal(np.diff(offsets),subkeys(old_p,("length",))["length"]),
              "GSM8K raw archive identity")
        meta = read_jsonl(e.pin(state.parent / "candidate_meta.jsonl", new["metadata_sha256"]))
        check(len(meta)==nc and all(str(r["problem_id"])==i and str(r["candidate_index"])==j
              for r,i,j in zip(meta,by,ci,strict=True)), "GSM8K cache row order")
        provenance = {"source": "Task52 shared mmap, original GSM8K byte identity", "details": cached["original_receipt"]}
    else:
        p2_index = manifest(e.pin(P2/"SHA256SUMS.txt"))
        p2_path = e.from_manifest(P2,"p2_sources/svamp_Q4.json",p2_index)
        p2 = read_json(p2_path)["cache"]; raw = p2["splits"]["ood"]
        check((p2["revision"],p2["pre_final_norm"],p2["block"],p2["width"])==(REVISION,True,28,WIDTH) and
              raw["file"]==str(state) and raw["sha256"]==cached["value"]["sha256"] and
              raw["plan_sha256"]==cached["plan"]["sha256"] and raw["shape"]==cached["shape"], "SVAMP Q4 cache identity")
        original_plan = arrays(e.pin_record(cached["plan"]))
        offsets = original_plan["roff"]
        provenance = {"source": "Task44 P2/Q4 OOD mmap retained by Task57", "details": e.files[str(p2_path)]}
    lens = np.diff(offsets)
    check(offsets[0]==0 and len(lens)==nc and np.all(lens>0) and cached["shape"]==[int(offsets[-1]),WIDTH] and
          state.stat().st_size==int(offsets[-1])*WIDTH*2, f"FP16 extent: {pool}")
    plan_record = e.pin_record(tok["plan"])
    old_tok = arrays(plan_record)
    check(tokenizer.pad_token_id==tok["pad_id"], "Task57 tokenizer pad ID")
    retokenized,cross,max_tokens = tokenize(tokenizer,text_rows,lens)
    check(set(old_tok)==set(retokenized) and all(np.array_equal(old_tok[k],v) for k,v in retokenized.items()) and
          np.array_equal(old_tok["response_offsets"],offsets) and cross==tok["boundary_crossers_omitted"] and
          max_tokens==tok["max_input"], f"All token IDs and effective responses reproduce: {pool}")
    if pool=="svamp":
        for a,b in (("ids","ids"),("token_offsets","off"),("response_indices","idx"),("response_offsets","roff")):
            check(np.array_equal(old_tok[a], original_plan[b]), f"SVAMP source-token plan {a}")
    mask_record = reconstruct_masks(lens,mask,folder,pool)
    check(mask_record["states"]==tok["access"]["L4"] and mask_record["full"]==tok["access"]["F"] and
          mask_record["overlap"]==tok["phase_intersection_states"] and
          mask_record["overlap_candidates"]==tok["phase_intersection_candidates"], f"Task57 read budget: {pool}")

    native = archive["data"][f"{pool}/QM"]["scores"]
    e.pin_record(native)
    historical = read_json(e.from_manifest(TASK57,f"results/{pool}/QM/GPU_RECEIPT.json",index))
    check(historical["lock_sha256"]==T57_LOCK and historical["status"]=="PASS" and
          historical["candidates"]==nc and historical["transformer_rows"]==0, f"Task57 GPU receipt: {pool}")
    e.pin_record(historical["scores"])
    print("TARGET_INPUT_VERIFIED",pool,nq,nc,mask_record["states"],flush=True)
    return {"binding": pop["replay"], "canonical":pop["canonical"],"unlabeled":pop["unlabeled"],
            "qid_sha256":array_sha(q),"candidate_sha256":array_sha(np.stack((by,ci),axis=1)),
            "r9":pop["r9"],"group_sha256":pop["group_hash"],"labels_sha256":pop["labels_sha256"],
            "questions":nq,"candidates":nc,"groups":pop["groups"],"pairs":pop["pairs"],"mixed":pop["mixed"],
            "token_plan":tok["plan"],"cache":cached,"masks":mask_record,"cache_provenance":provenance,
            "native_archive":native,"native_gpu_archive":historical["scores"]}


def audit():
    import torch
    check(not INPUTS.exists(), "An input seal already exists")
    torch.set_num_threads(1)
    e = Evidence()
    refs, inputs, policy, preflight = pilot_assets(e)
    idx57 = manifest(e.pin(TASK57/"SHA256SUMS.txt"))
    f57 = read_json(e.pin(TASK57/"TASK57_PROTOCOL_LOCK.json",T57_LOCK))
    check(idx57["TASK57_PROTOCOL_LOCK.json"]==T57_LOCK and f57["status"]=="TASK57_FROZEN_BEFORE_TARGET_SCORING" and
          f57["protocol"]["bootstrap_draws"]==DRAWS and f57["protocol"]["rng"]=="PCG64" and
          all(f57["protocol"]["seeds"][p]==i for p,i in BOOT_SEEDS.items()) and
          not any(f57["normalized_cross_pool_overlap"].values()), "Task57 scope and resampling")
    src = read_json(e.from_manifest(TASK57,"results/SCORE_ARCHIVE.json",idx57))
    check(src["lock_sha256"]==T57_LOCK and not src["coverage_problems"], "Task57 native archives")
    e.from_manifest(TASK57,"auc57.cpp",idx57)
    mask = task57_mask_function(e.pin_record(f57["code"]["common57.py"]))
    record = f57["models"]["QM"]["backbone"]
    model = inputs["model"]
    check((record["repo"],record["revision"],record["width"],record["layers"])==
          (model["repo"],REVISION,WIDTH,28) and Path(record["path"]).resolve()==MODEL.resolve() and
          (model["block"],model["hook_index"],model["forward_dtype"],model["cache_dtype"])==(28,27,"bfloat16","float16"),
          "Shared Qwen model and hooked block")
    for name,ident in record["files"].items():
        e.pin_record(ident)
        if name in model["weights_sha256"]:
            check(ident["sha256"]==model["weights_sha256"][name], "Pilot and Task57 backbone weight identity")
    native = {}
    for seed in SEEDS:
        for view,tag in zip(VIEWS,("F","L"),strict=True):
            old = f57["bridges"]["QM"]["heads"][f"{tag}/{seed}"]
            pilot = inputs["native"][str(seed)]["views"][view]
            check(old["sha256"]==pilot["checkpoint_sha256"] and old["path"]==pilot["checkpoint"],"Native checkpoint identity")
            e.pin_record(old)
            native[f"{view}/{seed}"] = {**old,"epoch":pilot["epoch"]}
    e.pin_record(f57["source"]["test_id"])
    pth = e.pin_record(f57["source"]["extractor"])
    helpers = pure_definitions(pth, ("build_verifier_text","load_tokenizer"), {"Path":Path,"Any":object})
    parse = e.pin_record(f57["source"]["preflight55.py"])
    # Reuse the sealed routine with the sealed text formatter, without importing the extractor or any model.
    text = parse.read_text()
    tree = ast.parse(text)
    f = next(v for v in tree.body if isinstance(v,ast.FunctionDef) and v.name=="tokenize")
    first = f.body.pop(0)
    check(isinstance(first,ast.ImportFrom) and first.module=="r1code.extraction_cde" and
          [a.name for a in first.names]==["build_verifier_text"],"Unexpected historical tokenizer dependency")
    scope = {"np":np,"re":re,"require":check,**helpers}
    exec(compile(ast.Module(body=[f],type_ignores=[]),str(parse),"exec"),scope)
    tokenizer = helpers["load_tokenizer"](MODEL)
    with tempfile.TemporaryDirectory(prefix=".inputs-",dir=ROOT) as work:
        temp = Path(work)
        per_pool = {pool:bind_pool(e,f57,src,idx57,pool,temp,mask,tokenizer,scope["tokenize"]) for pool in POOLS}
        result = {"status":"ALL_INPUTS_VERIFIED", "verified_taipei":now(),
                  "checkpoints":refs,"native_heads":native,"pools":per_pool,"model":model,"pilot_arms":policy["arms"],
                  "pilot_near_zero":policy["evaluation"]["near_zero_margin"],"pilot_gpu":preflight["gpu"],
                  "pilot_training_seconds":sum(node["run"]["total_training_wall_s"]
                      for group in read_json(PILOT/"SCORES_REPLAY.json")["points"].values()
                      for node in group.values() if "run" in node),
                  "pilot_inputs_sha256":policy["inputs_sha256"],"task57_owners":{"test":"Task52","svamp":"Task44 P2/Q4"},
                  "frozen_files":e.files,"local_files":{path.name:sha(path) for path in temp.iterdir()}}
        write_json(temp/"receipt.json",result)
        os.rename(temp,INPUTS)
    print("INPUTS_SEALED",sha(INPUTS/"receipt.json"),flush=True)


def freeze():
    r=read_json(INPUTS/"receipt.json")
    sources=("frozen_inputs.py","frozen_gpu.py","frozen_stats.py","run.sh","TASK.md")
    check(r["status"]=="ALL_INPUTS_VERIFIED" and len(r["checkpoints"])==12,"Input audit")
    lock={"id":"VC-LME-FROZEN-EVAL-01","frozen_taipei":now(),
          "source_task57_lock_sha256":T57_LOCK,"source_pilot_commit":SOURCE_COMMIT,"source_pilot_lock_sha256":SOURCE_LOCK,
          "inputs_sha256":sha(INPUTS/"receipt.json"),"code_sha256":{f:sha(ROOT/f) for f in sources},
          "checkpoints":r["checkpoints"],"pools":r["pools"],"model":r["model"],"arms":r["pilot_arms"],
          "seeds":list(SEEDS),"views":list(VIEWS),"gpu_precondition":"All 24 selected Pilot dev score streams exact GPU replay before the first target score",
          "scores":{"primary_streams":48,"diagnostic_streams":24,"order":["test","svamp"],"batch_candidates":48,
                    "dtype":"FP16 effective-response cache, FP32 scorer, FP32 outputs",
                    "diagnostics":list(DIAGNOSTICS),"labels":"Only loaded in CPU stats; R9 membership was audited without labels"},
          "stats":{"draws":DRAWS,"seed_by_pool":BOOT_SEEDS,"rng":"PCG64","unit":"Task57 original-question paired bootstrap, both views and all seeds and groups move together",
                   "aggregation":"Equal seed means in every contrast; two views equal in each primary contrast",
                   "interval":"Percentile Bonferroni, two-sided quantiles alpha/(2m) and 1-alpha/(2m)",
                   "primary":[{"pool":p,"contrast":"C3-C1: equal-view Pair-Macro difference"} for p in POOLS],
                   "secondary":[*[{"pool":p,"view":v,"metric":m,"contrast":"C3-C1"}
                                    for p in POOLS for v in VIEWS for m in ("pair_macro","best8")],
                                *[{"pool":p,"metric":"disagreement","contrast":"C1-C3"} for p in POOLS]],
                   "major_regression_screen":"Conservative: any of the eight simultaneous secondary per-view performance upper endpoints < 0 blocks the Strong conclusion; no added magnitude margin",
                   "limited":"Exactly one primary lower endpoint > 0; other interval includes 0 and lower endpoint > -1 pp",
                   "descriptive":["absolute","AUROC C3-C1","C3-C0","C2-C0","C3-C2","C3-native","C3 swap and off minus matched"],
                   "descriptive_ci":"unadjusted pointwise percentile 95%",
                   "gaps":{"rule":"sgn of matched positive-minus-negative by view; single-zero mismatch and double-zero agreements",
                           "weighting":"pooled within-question pairs before seed mean; reweight whole questions",
                           "near_zero":r["pilot_near_zero"]}},
          "cost":{"arm":["C1","C3"],"seeds":list(SEEDS),"batches":[1,8],"cases_per_panel":24,
                  "planning_seed":57301,"warmups":2,"repeats":3,
                  "cache":"separate timings per original mmap, hot OS cache, gather+H2D+FP32+head+D2H; pure head CUDA Event",
                  "timing_note":"Latency repeats discard values and cannot contribute scored metric streams."},
          "resources":{"max_gpu_seconds":MAX_SECONDS,"warn_gpu_seconds":WARN_SECONDS,"no_backbone_forward":True,
                       "no_new_candidates":True,"no_large_cache_copy":True}}
    atom_json(LOCK,lock)
    print("FROZEN_EVAL_LOCK",sha(LOCK),flush=True)


def opened():
    policy=read_json(LOCK)
    check(policy["id"]=="VC-LME-FROZEN-EVAL-01" and sha(INPUTS/"receipt.json")==policy["inputs_sha256"],"Frozen lock identity")
    for name,digest in policy["code_sha256"].items():
        check(sha(ROOT/name)==digest,f"Frozen code changed: {name}")
    rec=read_json(INPUTS/"receipt.json")
    for name,digest in rec["local_files"].items():
        check(sha(INPUTS/name)==digest,f"Frozen input bundle changed: {name}")
    return policy,rec


if __name__=="__main__":
    if sys.argv[1:]==["audit"]:
        audit()
    elif sys.argv[1:]==["freeze"]:
        freeze()
    else:
        raise SystemExit("Usage: frozen_inputs.py audit | freeze")
