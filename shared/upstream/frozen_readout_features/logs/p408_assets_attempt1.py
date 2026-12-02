"""Qualify the exact Task25 MS checkpoints and original seven-split bindings."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from p408_io import (ROOT, EX, P02, P07, T18, T22, T24, T25, CFG, DOMAINS, SEEDS, STATES, SPLITS,
                     POOLS, PROTOCOL, FRONT, RHO, check, sha, ah, reference, pin, manifest, load,
                     save, save_arrays, table, load_binding, verify_bindings)


MS_SHAPES = ((128,3584),(128,),(128,),(32,128),(32,),(96,64),(96,),(1,96),(1,))
RHO_SHAPES = ((186,32),(186,),(1,186),(1,))
RAW_ALIAS = {"GSM8K_FIXED":"gsm8k_test","SVAMP_OOD":"svamp","MATH_FIXED":"math_test"}


def record(path, expected):
    r = reference(path)
    check(r["sha256"]==expected, f"historical SHA {path}")
    return r


def tensor_hash(x):
    return ah(x.detach().numpy())


def state_hash(state, prefix=""):
    data = {k.removeprefix(prefix):tensor_hash(v) for k,v in state.items() if k.startswith(prefix)}
    return hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode()).hexdigest()


def weights(r, shapes):
    z = torch.load(pin(r), weights_only=True, map_location="cpu")
    values = z["head"]
    check(set(shapes)==set(values), "exact checkpoint keys")
    for k, v in values.items():
        check(tuple(v.shape)==shapes[k] and v.dtype==torch.float32 and torch.isfinite(v).all(),
              f"exact FP32 checkpoint geometry {k}")
    return z


def qualify_heads(t25, t25_result, t24_result, b0, b1):
    rows, head_refs, initial = [], {}, {}
    for d in DOMAINS:
        for s in SEEDS:
            key = f"{d}/{s}"
            init_record = t25["initializations"][str(s)]
            prior = t25_result["runs"][d][str(s)]["MS"]
            check(prior["params"]==469473 and prior["initial_head_sha256"]==init_record["heads"]["MS"],
                  f"Task25 initializer identity {key}")
            selected = prior["selected_epoch"]
            check(selected==max(prior["trace"][1:], key=lambda q:q["pair_macro"])["epoch"], "historic DEV selection")
            best = Path(prior["checkpoint"])
            cfgsha = CFG["pins"][f"{T25.name}/frozen_configuration.json"]
            if s == 42:
                r42 = t24_result["records"][d]["MS"]
                check((T24/r42["checkpoint"]).resolve()==best.resolve() and
                      r42["checkpoint_sha256"]==prior["checkpoint_sha256"] and r42["trace"]==prior["trace"],
                      "Task25 reuse of Task24 seed 42")
                cfgsha = t24_result["configuration_sha256"]
            check(best.name==f"epoch_{selected:02d}.pt", "historic selected filename and epoch")
            ident = dict(dataset=d,arm="MS",seed=s,configuration_sha256=cfgsha,
                         initial_head_sha256=prior["initial_head_sha256"])
            head_refs[key] = {}
            for state, ep in (("INIT",0),("LEARNED",selected)):
                tr = prior["trace"][ep]
                cp = record(best.with_name(f"epoch_{ep:02d}.pt"),tr["checkpoint_sha256"])
                dp = record(best.with_name(f"epoch_{ep:02d}_scores.npz"),tr["scores_sha256"])
                z = weights(cp, dict(zip((*FRONT,*RHO),MS_SHAPES,strict=True)))
                check(z["identity"]==ident and z["epoch"]==ep, "Task25 checkpoint lineage")
                w = z["head"]
                if ep==0:
                    check(state_hash(w)==init_record["heads"]["MS"], "actual Task25 epoch0 tensor hash")
                    check(all(state_hash(w,k)==init_record["front"][v] for v,k in
                              (("projection","proj."),("layer_norm","proj_ln."),("phi","phi."))),
                          "MS epoch0 components")
                    init_values = w
                for component, prefix in (("W","proj."),("LN","proj_ln."),("phi","phi.")):
                    keys = [k for k in FRONT if k.startswith(prefix)]
                    l2 = sum(float((w[k].double() - init_values[k].double()).square().sum()) for k in keys)**0.5
                    if state=="LEARNED":
                        check(l2>0, f"historic training changed {component}")
                    rows.append(dict(domain=d,seed=s,state=state,epoch=ep,component=component,l2_change=l2,
                                     current_l2=sum(float(w[k].double().square().sum()) for k in keys)**0.5,
                                     tensors="|".join(keys)))
                cached = save_arrays(f"FROZEN/{key}/{state}.npz", {k:v.numpy() for k,v in w.items()})
                head_refs[key][state] = dict(checkpoint=cp,dev_scores=dp,epoch=ep,original_dev_pair=tr["pair_macro"],
                                             frozen=reference(cached),tensor_sha256={k:tensor_hash(v) for k,v in w.items()})
            base = b0["heads"][d]["Mean"][str(s)]
            b1run = b1["runs"][f"{key}/MM"]
            p = pin(base["original_init"])
            z = torch.load(p, weights_only=True, map_location="cpu")
            check(z["epoch"]==0 and z["identity"]["dataset"]==d and z["identity"]["seed"]==s,
                  f"archived P02 untrained rho {key}")
            rho = {k:z["head"][k] for k in RHO}
            check(all(tuple(v.shape)==sz and v.dtype==torch.float32 and torch.isfinite(v).all()
                      for v,sz in zip(rho.values(),RHO_SHAPES,strict=True)), "P02 rho dimensions")
            hashes = {k:tensor_hash(rho[k]) for k in RHO}
            check(hashes=={k:base["initial_tensor_hashes"][k] for k in RHO}==b1run["init_hashes"],
                  f"P02 B1 MM exact initial hashes {key}")
            output = save_arrays(f"FROZEN/{key}/TAIL_EPOCH0.npz", {k:v.numpy() for k,v in rho.items()})
            initial[key] = dict(original=base["original_init"],frozen=reference(output),tensor_sha256=hashes)
    table("FRONT_PARAMETER_CHANGES.csv", rows)
    return head_refs, initial


def bind_split(split, b0, p07, qlock, train_refs):
    domain = SPLITS[split]
    meta = b0["raw"][RAW_ALIAS.get(split,split)]
    prior = p07[split]
    old = load_binding(pin(prior["summary"]), split)
    raw = pin(meta["raw"], full=False)
    offsets_path = pin(meta["offsets"])
    if meta["metadata"]:
        off = np.load(offsets_path, allow_pickle=False)
    else:
        check(split=="SVAMP_OOD", "known plan-only split")
        with np.load(offsets_path,allow_pickle=False) as f:
            off = f["roff"]
            check(len(f["idx"])==int(off[-1]), "SVAMP effective position plan")
    check(meta["dtype"]=="<f2" and meta["shape"]==[int(off[-1]),3584] and
          raw.stat().st_size==int(off[-1])*3584*2 and np.array_equal(off,old["offsets"]) and
          off[0]==0 and (np.diff(off)>0).all() and len(off)==len(old["labels"])+1 and
          prior["raw_sha256"]==meta["raw"]["sha256"], f"block28 original bytes and offsets {split}")
    with pin(meta["canonical"]).open(encoding="utf-8") as f:
        for row, q, ci, y in zip(f, old["problem_id"], old["candidate_index"], old["labels"], strict=True):
            x = json.loads(row)
            check((str(x["problem_id"]),int(x["candidate_index"]),int(x["label"]))==(str(q),int(ci),int(y)),
                  f"canonical candidate identity {split}/{q}/{ci}")
    if meta["metadata"]:
        with pin(meta["metadata"]).open(encoding="utf-8") as f:
            for i,(row,q,ci,y,n) in enumerate(zip(f,old["problem_id"],old["candidate_index"],
                                                  old["labels"],np.diff(off),strict=True)):
                x = json.loads(row)
                check((int(x["row"]),str(x["problem_id"]),int(x["candidate_index"]),int(x["label"]),
                       int(x["response_tokens"]))==(i,str(q),int(ci),int(y),int(n)), f"raw candidate rows {split}/{i}")
    if split in POOLS:
        target = load_binding(pin(qlock["pools"][split]["pack"]), split)
        verify_bindings(old,target,f"historical P01/P07 target binding {split}")
    else:
        subset = split.rsplit("_",1)[1]
        with np.load(train_refs[domain]["path"],allow_pickle=False) as f:
            for k,j in (("problem_id","problem_id"),("candidate_index","candidate_index"),("labels","label")):
                check(np.array_equal(old[k],f[f"{subset}_{j}"]), f"archive train/dev {split}/{k}")
            check(np.array_equal(np.diff(off),f[f"{subset}_lengths_math"]), "archive response lengths")
            if subset=="val":
                for k,j in (("plan","plan"),("questions","questions"),("pairs","val_pairs")):
                    check(np.array_equal(old[k],f[j]), f"archive DEV binding {k}")
    if not split.endswith("_train"):
        y,owner,plan = old["labels"].astype(bool),old["owner"],old["plan"]
        pos,neg,q = old["pairs"].T
        check(np.array_equal(old["questions"][owner],old["problem_id"]) and
              (y[pos] & ~y[neg] & (owner[pos]==q) & (owner[neg]==q)).all(), "question and strict pair identity")
        valid = plan>=0
        sizes = valid.sum(axis=2)
        check((sizes>=4).all() and (sizes<=8).all() and sizes.shape[1]==50 and
              np.array_equal(owner[plan[valid]],np.broadcast_to(np.arange(len(sizes))[:,None,None],plan.shape)[valid]),
              f"fixed R9 original questions and extent {split}")
    sample = np.memmap(raw, dtype="<f2",mode="r",shape=tuple(meta["shape"]))
    for v in meta["sampled_rows"]:
        i = v["row"]
        check(ah(sample[off[i]:off[i+1]])==v["state_bytes_sha256"], f"frozen raw sample SHA {split}/{i}")
    frozen = reference(save_arrays(f"BINDINGS/{split}.npz",old))
    return dict(split=split,domain=domain,raw=meta["raw"],dtype=meta["dtype"],shape=meta["shape"],
                offsets=meta["offsets"],canonical=meta["canonical"],metadata=meta["metadata"],
                historical_binding=prior["summary"],frozen_binding=frozen,sampled_rows=meta["sampled_rows"],
                candidates=len(old["labels"]),response_positions=int(off[-1]),singletons=int((np.diff(off)==1).sum()),
                questions=len(np.unique(old["problem_id"])),r9_groups=int(np.prod(old["plan"].shape[:2])) if "plan" in old else 0)


def audit_assets():
    check(sha(ROOT/"TASK_SPEC.md")==CFG["taskbook_sha256"], "exact attached taskbook")
    refs = {p:record(EX/p,h) for p,h in CFG["pins"].items()}
    t25, t25r = [load(T25/f) for f in ("frozen_configuration.json","result_manifest.json")]
    t24, t24r = [load(T24/f) for f in ("training_configuration.json","result_manifest.json")]
    b0, b1 = [load(P02/f) for f in ("B0_ASSET_RECEIPT.json","B1_FIT_RECEIPT.json")]
    check(t25r["status"]=="PASS" and t24r["status"]=="PASS" and
          not t25r["test_accessed"] and not t24r["test_accessed"] and t25r["backbone_forwards"]==0, "archival scope")
    for d,cfg,r,scripts in ((T25,t25,t25r,"scripts"),(T24,t24,t24r,"script_hashes")):
        fname = "frozen_configuration.json" if d==T25 else "training_configuration.json"
        check(sha(d/fname)==r["configuration_sha256"], "historical checkpoint root")
        refs.update({f"{d.name}/{p}":record(d/p,h) for p,h in cfg[scripts].items()})
    t22 = load(T22/"frozen_configuration.json")
    for d,p,h in ((T22,"pooling.py",t22["scripts"]["pooling.py"]),
                  (T22,"token_cache.py",t22["scripts"]["token_cache.py"]),
                  (T18,"common.py",load(T18/"frozen_configuration.json")["scripts"]["common.py"])):
        refs[f"{d.name}/{p}"] = record(d/p,h)
    check(t24["sources"]["Task22_original_pooling_sha256"]==t25["resources"]["Task22_original_pooling_sha256"]==
          t22["scripts"]["pooling.py"], "historical MS pool path")
    check(t25["assets"]==t24["assets"] if "assets" in t25 and "assets" in t24 else
          t25["resources"]==t24["sources"], "same two-domain sources")
    for p,k in (("raw_cache/frozen_configuration.json","raw_config_sha256"),("raw_cache/manifest.json","raw_manifest_sha256")):
        refs[f"{T24.name}/{p}"] = record(T24/p,t24["sources"][k])
    raw_cfg, raw_manifest = [load(T24/"raw_cache"/name) for name in ("frozen_configuration.json","manifest.json")]
    check(raw_manifest["status"]=="PASS" and raw_manifest["configuration_sha256"]==sha(T24/"raw_cache/frozen_configuration.json")
          and raw_cfg["block"]==28 and raw_cfg["hook_index"]==27 and raw_cfg["output_dtype"]=="float16"
          and b0["lineage"]["backbone"]==CFG["backbone"], "frozen raw extraction lineage")
    oldp = manifest(P02/"SHA256SUMS.txt")
    refs["P4-MECH-02/PROTOCOL_B0.json"] = record(P02/"PROTOCOL_B0.json",oldp["PROTOCOL_B0.json"])
    lim = load(P02/"PROTOCOL_B0.json")
    check((lim["native_anchor_atol"],lim["native_anchor_rtol"])==
          (CFG["historical_native"]["logit_atol"],CFG["historical_native"]["logit_rtol"]), "predeclared replay tolerance")
    train_refs = {}
    for d in DOMAINS:
        arch = b0["train"][d]
        p = pin(arch["binding"])
        train_refs[d] = {**arch["binding"],"counts":arch["counts"]}
        copied = t25["resources"]["groups"][d]
        check(arch["counts"]["orders_sha256"]==copied["pair_order_sha256"], "Task25 pair sequence lineage")
        with np.load(p,allow_pickle=False) as f:
            for epoch,h in enumerate(copied["pair_order_sha256"],1):
                order = f[f"order_{epoch}"]
                check(ah(order)==h and len(order)==arch["counts"]["pairs"], "archived pairs and every epoch order")
                pos,neg = order.T
                y,q = f["train_label"],f["train_problem_id"]
                check(((y[pos]==1)&(y[neg]==0)&(q[pos]==q[neg])).all(),"paired examples same original question")
    old = load(P07/"J0_SCAN_SEAL.json")
    check(old["status"]=="VERIFIED", "P07 seven-split seal")
    p07 = {r["split"]:r for r in old["receipts"]}
    qlock = load(EX/"P4-MECH-01/SOURCE_LOCK.json")
    bindings = {s:bind_split(s,b0,p07,qlock,train_refs) for s in SPLITS}
    for d in DOMAINS:
        for subset in ("train","val"):
            s = f"{d}_{subset}"
            card=raw_manifest["groups"][s]
            b=bindings[s]
            check(card["sha256"]==b["raw"]["sha256"] and card["shape"]==b["shape"] and
                  card["offsets_sha256"]==b["offsets"]["sha256"] and
                  card["candidate_meta_sha256"]==b["metadata"]["sha256"], "Task24 original train/dev exact cache")
    heads,initial = qualify_heads(t25,t25r,t24r,b0,b1)
    lock = dict(status="VERIFIED",protocol=reference(PROTOCOL),source_files=refs,fronts=heads,initial_rho=initial,
                splits=bindings,pair_archives=train_refs,
                historical_score_scope="Task25 MS epoch0/selected DEV only",
                summary_reuse="P07 exact bindings. P07 Mean and historic partial MS features lack full same-front INIT/LEARNED p and conditional moments.")
    save("ASSET_LOCK.json",lock)
    rows = []
    for s,r in bindings.items():
        rows.append(dict(kind="block28 states",split=s,domain=r["domain"],path=r["raw"]["path"],sha256=r["raw"]["sha256"],
                         bytes=r["raw"]["bytes"],dtype=r["dtype"],shape=str(r["shape"]),candidates=r["candidates"],
                         questions=r["questions"],r9_groups=r["r9_groups"],binding_sha=r["frozen_binding"]["sha256"]))
    for d in DOMAINS:
        for seed in SEEDS:
            key = f"{d}/{seed}"
            for st,r in heads[key].items():
                for prop in ("checkpoint","dev_scores","frozen"):
                    f = r[prop]
                    rows.append(dict(kind=f"Full MS {st} {prop}",domain=d,seed=seed,epoch=r["epoch"],path=f["path"],
                                     sha256=f["sha256"],bytes=f["bytes"]))
            f=initial[key]["original"]
            rows.append(dict(kind="P02 archived untrained 32D rho",domain=d,seed=seed,epoch=0,path=f["path"],
                             sha256=f["sha256"],bytes=f["bytes"]))
    table("ASSET_MANIFEST.csv",rows)
    return lock
