"""Frozen Task52 algorithms on Task55's identity-bound historical populations."""
import argparse
import ast
import gc
import os
import random
import shutil
import tempfile
import time
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from common55 import *

configure_paths(ROOT, OLD, SGROOT)
from r1code.extraction_cde import load_model
from sg_ldsv.model import SGLDSVHead
from sg_ldsv.pairs import build_problem_pairs
from sg_ldsv.train import seed_everything


def old_hsrm_class():
    nodes = ast.parse(HSRC.read_text())
    constants = {"D_MODEL", "NHEAD", "N_LAYERS", "FFN", "DROPOUT"}
    selected = [n for n in nodes.body if (isinstance(n, ast.ClassDef) and n.name == "HSRM") or
                (isinstance(n, ast.Assign) and len(n.targets)==1 and isinstance(n.targets[0], ast.Name)
                 and n.targets[0].id in constants)]
    space = {"torch":torch,"nn":nn}
    exec(compile(ast.Module(body=selected,type_ignores=[]),str(HSRC),"exec"),space)
    return space["HSRM"]


def meta(b, split):
    q, c, y = split_keys(b, split)
    return [{"problem_id":str(k),"candidate_index":int(i),"label":int(v),"row":r}
            for r,(k,i,v) in enumerate(zip(q,c,y,strict=True))]


def sg_pairs(b, dataset, seed):
    train, ts = build_problem_pairs(meta(b,"train"),seed=seed)
    val, vs = build_problem_pairs(meta(b,"val"),seed=seed)
    rows = np.asarray([[p.positive_row,p.negative_row] for p in train],dtype=np.int64)
    require(len(rows)==N[dataset][4] and len(val)==N[dataset][5], "Task52 SG full train pair counts")
    qmap={str(q):i for i,q in enumerate(b["questions"])}
    archived = {tuple(x) for x in b["val_pairs"].tolist()}
    rebuilt = {(int(p.positive_row),int(p.negative_row),qmap[str(b["problem_id"][p.positive_row])]) for p in val}
    require(archived == rebuilt, "SG validation pair population")
    return rows


def pair_eval(score, b):
    left,right,q = b["val_pairs"].T
    wins = score[left] > score[right]
    return float((np.bincount(q,weights=wins)/np.bincount(q)).mean()), float(wins.mean())


def problem_groups(b):
    groups = {}
    for i,(q,_,y) in enumerate(zip(*split_keys(b,"train"),strict=True)):
        # JSON order in the original HSRM implementation for the canonical numeric question IDs.
        key = json.dumps(int(q)) if q.isdecimal() else json.dumps(q,ensure_ascii=False,sort_keys=True,separators=(",",":"))
        groups.setdefault(key, ([], []))[0 if y else 1].append(i)
    return [groups[q] for q in sorted(groups) if all(groups[q])]


class Packed:
    def __init__(self, raw, offsets, resident=False):
        self.raw, self.off = raw, offsets
        self.lengths = np.diff(offsets)
        self.n = len(offsets)-1
        self.gpu = None
        if not resident:
            return
        free, _ = torch.cuda.mem_get_info()
        require(free > raw.nbytes + 2*2**30, "GPU memory for historical FP16 resident training")
        self.gpu = torch.empty(raw.shape,dtype=torch.float16,device="cuda")
        for a in range(0,len(raw),8192):
            z=min(a+8192,len(raw))
            self.gpu[a:z].copy_(torch.from_numpy(np.array(raw[a:z],copy=True)))
        self.offset_cuda = torch.as_tensor(offsets.copy(),device="cuda")
        self.length_cuda = torch.as_tensor(self.lengths.copy(),device="cuda")
        self.position = torch.arange(int(self.lengths.max()),device="cuda")
        torch.cuda.synchronize()

    def host(self, rows):
        length = self.lengths[rows]
        col = np.arange(int(length.max()))
        mask = col[None,:] < length[:,None]
        indices = np.where(mask, self.off[rows,None]+col, 0)
        raw = self.raw[indices]
        raw[~mask] = 0
        return raw,mask

    @staticmethod
    def transfer(host):
        x, mask = host
        return torch.from_numpy(x).to("cuda",dtype=torch.float32),torch.from_numpy(mask).to("cuda")

    def batch(self, r):
        rows = np.asarray(r,dtype=np.int64)
        if self.gpu is None:
            return self.transfer(self.host(rows))
        width = int(self.lengths[rows].max())
        ids = torch.as_tensor(rows,device="cuda")
        pos = self.position[:width][None,:]
        mask = pos < self.length_cuda[ids,None]
        loc = torch.where(mask,self.offset_cuda[ids,None]+pos,0)
        return self.gpu[loc].float().masked_fill_(~mask[:,:,None],0),mask


class Capture:
    def __init__(self, model, width):
        self.model, self.width = model, width
        self.hs = [layer.register_forward_hook(self.hook(j)) for j,layer in enumerate(model.model.layers)]

    def hook(self, j):
        def f(_m, _a, out):
            state = out[0] if isinstance(out,tuple) else out
            require(state.dtype == torch.bfloat16,"frozen BF16 hidden output")
            lo = state[self.ix,self.first].half().float()
            hi = state[self.ix,self.last].half().float()
            self.delta[:,j,:] = hi-lo
            if (j==20 and self.native) or (j==27 and self.anchor):
                capture = self.mid if j==20 else self.final
                capture.append(state[self.keep].half().cpu().numpy())
        return f

    @torch.inference_mode()
    def block(self, plan, pad, a, z, native, anchor):
        ids, offsets = plan["ids"],plan["token_offsets"]
        response, rs = plan["response_indices"],plan["response_offsets"]
        lens = np.diff(offsets[a:z+1])
        x = np.full((z-a,int(lens.max())),pad,dtype=np.int64)
        att = np.arange(x.shape[1])[None,:] < lens[:,None]
        keep = np.zeros_like(att)
        for j,i in enumerate(range(a,z)):
            x[j,:lens[j]] = ids[offsets[i]:offsets[i+1]]
            keep[j,response[rs[i]:rs[i+1]]] = True
        self.keep = torch.from_numpy(keep).cuda()
        self.ix = torch.arange(z-a,device="cuda")
        self.first = self.keep.int().argmax(1)
        self.last = keep.shape[1]-1-self.keep.flip([1]).int().argmax(1)
        self.delta = torch.empty((z-a,28,self.width),dtype=torch.float32,device="cuda")
        self.mid, self.final, self.native, self.anchor = [], [], native, anchor
        self.model.model(input_ids=torch.from_numpy(x).cuda(),attention_mask=torch.from_numpy(att).cuda(),
                         use_cache=False,output_hidden_states=False,return_dict=True)
        result = self.delta.cpu().numpy()
        require(np.isfinite(result).all(), "all-layer nonfinite delta")
        mid = self.mid[0] if native else None
        last = self.final[0] if anchor else None
        if mid is not None:
            require(mid.shape==(rs[z]-rs[a],self.width) and np.isfinite(mid).all(), "native hidden shape or nonfinite")
        return result,mid,last

    def close(self):
        for hook in self.hs:
            hook.remove()
        self.model = None


def release():
    gc.collect()
    torch.cuda.empty_cache()


def capture_model(lock, m):
    r = lock["models"][m]
    for item in r["files"].values():
        checked(item,full=False)
    net = load_model(Path(r["path"]),SimpleNamespace(label=MODELNAMES[m],num_blocks=28))
    require(net.config._attn_implementation == "sdpa", "historical SDPA")
    return Capture(net,WIDTH[m])


def train_plan(lock,m,ds,sp):
    return arrays(checked(lock["tokens"][ds][sp][m]))


def state_delta(raw, off, ii):
    return (raw[off[ii+1]-1].astype(np.float64)-raw[off[ii]].astype(np.float64))[:,None,:]


def collect(lock, model, ds, cap, work, b):
    dest = stage_path(model,ds)
    width = WIDTH[model]
    batch = lock["models"][model]["batch"]
    centers = {"CA":np.zeros((2,28,width),np.float64),"CL":np.zeros((2,1,width),np.float64)}
    runs, native, checks, maps = {}, {}, {}, {}
    for sp in SPLITS:
        start = time.monotonic()
        raw, off = open_raw(lock["raw"][ds][sp][model]["28"])
        plan = train_plan(lock,model,ds,sp)
        require(np.array_equal(plan["response_offsets"],off), "frozen response offset ledger")
        new_native = "21" not in lock["raw"][ds][sp][model]
        native_path = work / f"{sp}_block21.f16.mmap"
        if new_native:
            need = int(off[-1]) * 2 * width
            require(shutil.disk_usage(work).free > need+2**30, "native layer disk gate")
            with native_path.open("xb") as f:
                os.posix_fallocate(f.fileno(),0,need)
            mid = np.memmap(native_path,mode="r+",shape=raw.shape,dtype="<f2")
            native[sp] = (mid,off)
        else:
            mid = None
            native[sp] = open_raw(lock["raw"][ds][sp][model]["21"])
        maps[sp] = plan
        n = len(off)-1
        coverage = lock["coverage"][ds][sp][model]
        dev_path = dest / "clue_dev_deltas.npy"
        delta_dev = np.lib.format.open_memmap(dev_path,mode="w+",dtype=np.float32,shape=(n,28,width)) if sp=="val" else None
        cls = b["train_label"] if sp=="train" else None
        counts = np.bincount(cls,minlength=2) if cls is not None else None
        torch.cuda.reset_peak_memory_stats()
        native_hash = hashlib.sha256()
        delta_hash = hashlib.sha256()
        anchor_count = 0
        batch_s = 0.
        for left in range(0,n,32):
            right = min(n,left+32)
            d = np.empty((right-left,28,width),dtype=np.float32)
            for a in range(left,right,batch):
                z = min(a+batch,right)
                anchor = a % 256 == 0
                t0 = time.monotonic()
                values, hidden, anchor_values = cap.block(plan,coverage["pad_id"],a,z,new_native,anchor)
                batch_s += time.monotonic()-t0
                if anchor:
                    require(np.array_equal(anchor_values,raw[off[a]:off[z]]),f"block 28 archive anchor {model}/{ds}/{sp}/{a}")
                    anchor_count += z-a
                d[a-left:z-left] = values
                if new_native:
                    mid[off[a]:off[z]] = hidden
                    native_hash.update(hidden.tobytes())
            delta_hash.update(d.tobytes())
            if delta_dev is not None:
                delta_dev[left:right] = d
            if cls is not None:
                edge = state_delta(raw,off,np.arange(left,right))
                for tag,x in (("CA",d.astype(np.float64)),("CL",edge)):
                    for y in (0,1):
                        centers[tag][y] += x[cls[left:right]==y].sum(axis=0)
            if left%2048==0 or right==n:
                print("TASK55_EXTRACT",model,ds,sp,right,n,round(time.monotonic()-start,1),flush=True)
        if mid is not None:
            mid.flush()
        if delta_dev is not None:
            delta_dev.flush()
        if counts is not None:
            require(np.all(counts>0), "CLUE train classes")
            for tag in centers:
                centers[tag] /= counts[:,None,None]
        runs[sp] = {"wall_s":time.monotonic()-start,"forward_plus_transfer_s":batch_s,"peak_cuda_bytes":torch.cuda.max_memory_allocated(),
                    "candidates":n,"input_tokens":coverage["input_tokens"],"anchor_rows_bitwise":anchor_count,
                    "native_value_sha256":native_hash.hexdigest() if new_native else lock["raw"][ds][sp][model]["21"]["value"]["sha256"],
                    "native_source":"single-dataset scratch capture" if new_native else "historical Llama block21",
                    "native_bytes":int(native[sp][0].nbytes),"delta_sha256":delta_hash.hexdigest(),
                    "persisted_delta":identity(dev_path) if sp=="val" else None}
    write(dest/"extract.json",runs)
    return native, maps, centers


def hs_pack(raw, off, plan):
    ks, ko = plan["step_indices"],plan["step_offsets"]
    il = np.repeat(off[:-1],np.diff(ko)) + ks
    return Packed(raw[il],ko)


def run_score(head, pack, method, batch):
    head.eval()
    r = []
    with torch.inference_mode():
        for a in range(0,pack.n,batch):
            x,mask = pack.batch(np.arange(a,min(a+batch,pack.n)))
            v = head(x,mask)
            r.append((v if method=="HS" else v["score"]).detach().cpu().numpy())
    res = np.concatenate(r)
    require(np.isfinite(res).all(), "nonfinite development score")
    return res


def bench_gpu(head, data, method, ids):
    head.eval()
    with torch.inference_mode():
        points = []
        for group in ids:
            for turn in range(25):
                t0 = time.perf_counter_ns()
                x,mask = data.batch(group)
                v = head(x,mask)
                (v if method=="HS" else v["score"]).cpu()
                if turn>=5:
                    points.append((time.perf_counter_ns()-t0)/1e6)
    return {"device":"CUDA","batch8_ms_p50":float(np.median(points)),"batch8_ms_p90":float(np.quantile(points,.9)),"n":len(points)}


def training_step(head, opt, cache, method, rows, spans=None):
    x,m = cache.batch(rows)
    opt.zero_grad(set_to_none=True)
    scores = head(x,m)
    if method == "HS":
        loss = torch.stack([F.softplus(-(scores[a:j,None]-scores[None,j:z])).mean() for a,j,z in spans]).mean()
    else:
        logits = scores["score"]
        n = len(logits)//2
        loss = F.softplus(-(logits[:n]-logits[n:])).mean()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(head.parameters(),1.0,error_if_nonfinite=True)
    opt.step()
    return float(loss.detach().cpu())


def hs_batches(groups, seed):
    order=list(range(len(groups)))
    rng=random.Random(seed)
    rng.shuffle(order)
    cursor=0
    while True:
        if cursor+8>len(order):
            rng.shuffle(order)
            cursor=0
        rows, spans = [], []
        for i in order[cursor:cursor+8]:
            p,n = groups[i]
            a = len(rows)
            rows.extend(p)
            j = len(rows)
            rows.extend(n)
            spans.append((a,j,len(rows)))
        cursor+=8
        yield rows,spans


def torch_save(p, obj):
    f = p.with_suffix(".partial")
    torch.save(obj,f)
    f.replace(p)
    return identity(p)


def fit(lock, m, ds, method, seed, train, val, b):
    tag = stage_path(m,ds)/method/f"seed_{seed}"
    tag.mkdir(parents=True,exist_ok=True)
    done=tag/"COMPLETE.json"
    tag_sha = sha(LOCK)
    if done.exists():
        r=read(done)
        require(r["lock_sha256"]==tag_sha,"resume lock")
        checked(r["checkpoint"])
        checked(r["score"])
        return r
    seed_everything(seed)
    head = (old_hsrm_class() if method=="HS" else SGLDSVHead)(WIDTH[m]).cuda()
    opt = torch.optim.AdamW(head.parameters(),lr=1e-4 if method=="HS" else 1e-3,weight_decay=1e-4)
    initial = {k:byte_sha(v.detach().cpu().numpy()) for k,v in head.state_dict().items()}
    ck = None
    trace, best, selected = [], -float("inf"), 0
    best_pred, best_cp = None, None
    torch.cuda.reset_peak_memory_stats()
    start=time.monotonic()
    print("TASK55_FIT_START",m,ds,method,seed,flush=True)
    if method == "HS":
        groups = problem_groups(b)
        require(len(groups)==N[ds][2], "HSRM mixed training questions")
        steps=hs_batches(groups,seed)
        costs=[]
        for t in range(1,1001):
            loss=training_step(head,opt,train,method,*next(steps))
            costs.append(loss)
            if t%100==0:
                # Task52's archived train_one leaves the module in eval mode after its first dev diagnostic.
                best_pred=run_score(head,val,method,96)
                pm,micro=pair_eval(best_pred,b)
                trace.append({"step":t,"strict_pair_macro":pm,"pair_micro":micro,"recent_loss":float(np.mean(costs[-100:])),
                              "wall_s":time.monotonic()-start})
                print("TASK55_FIT_STEP",m,ds,method,seed,t,flush=True)
        selected=1000
    else:
        ps=sg_pairs(b,ds,seed)
        for t in range(1,6):
            tick=time.monotonic()
            order=list(range(len(ps)))
            random.Random(seed+t*1_000_003).shuffle(order)
            ordered=ps[order]
            head.train()
            total=0.
            for a in range(0,len(ordered),32):
                block=ordered[a:a+32]
                total+=len(block)*training_step(head,opt,train,method,np.r_[block[:,0],block[:,1]])
            cur=run_score(head,val,method,64)
            opt_s=time.monotonic()-tick
            pm,micro=pair_eval(cur,b)
            trace.append({"epoch":t,"strict_pair_macro":pm,"pair_micro":micro,"mean_loss":total/len(ps),"wall_s":opt_s})
            print("TASK55_FIT_EPOCH",m,ds,method,seed,t,round(opt_s,2),flush=True)
            if pm>best:
                best, selected, best_pred = pm,t,cur
                best_cp = {k:v.detach().cpu().clone() for k,v in head.state_dict().items()}
            if t-selected>=2:
                break
    if method=="HS":
        best_cp={k:v.detach().cpu().clone() for k,v in head.state_dict().items()}
    selected_pm = pair_eval(best_pred,b)[0]
    out_cp=torch_save(tag/"selected.pt",{"state":best_cp,"seed":seed,"dataset":ds,"model":m,"method":method,
                                           "selected":selected,"lock_sha256":tag_sha,"trace":trace})
    out_sc=save(tag/"scores.npz",score=best_pred)
    result={"status":"FITTED","model":m,"dataset":ds,"method":method,"seed":seed,"selected":selected,
            "params":sum(x.numel() for x in head.parameters()),"lock_sha256":tag_sha,"checkpoint":out_cp,"score":out_sc,
            "selected_pair_macro":selected_pm,"trace":trace,"initial_tensor_sha256":initial,
            "wall_s":time.monotonic()-start,"peak_cuda_bytes":torch.cuda.max_memory_allocated()}
    write(done,result)
    print("TASK55_FIT_DONE",m,ds,method,seed,selected,round(result["wall_s"],2),flush=True)
    return result


def replay_native(lock, b, cache, seed):
    r=lock["llama_native_gsm_replay"][str(seed)]
    cp=torch.load(checked(r["checkpoint"]),map_location="cpu",weights_only=True)
    model=SGLDSVHead(3072).cuda()
    model.load_state_dict(cp["head_state_dict"],strict=True)
    t0=time.monotonic()
    value=run_score(model,cache,"SG21",64)
    pm=pair_eval(value,b)[0]
    err=abs(pm-r["expected_pair_macro"])
    if err>1e-8:
        return None,err
    path=stage_path("LB","gsm8k")/"SG21"/f"seed_{seed}"/"scores.npz"
    s=save(path,score=value)
    return {**r,"status":"R4_REPLAY","method":"SG21","seed":seed,"selected":r["epoch"],"score":s,
             "selected_pair_macro":pm,"replay_max_pair_macro_diff":err,"new_replay_s":time.monotonic()-t0,
             "lock_sha256":sha(LOCK)},err


def benchmark_saved(receipt, model, method, val, ids):
    if receipt["status"]=="R4_REPLAY":
        w=torch.load(checked(receipt["checkpoint"]),map_location="cpu",weights_only=True)["head_state_dict"]
    else:
        w=torch.load(checked(receipt["checkpoint"]),map_location="cpu",weights_only=True)["state"]
    head=(old_hsrm_class() if method=="HS" else SGLDSVHead)(WIDTH[model]).cuda()
    head.load_state_dict(w,strict=True)
    return bench_gpu(head,val,method,ids)


def clue_score(center, getter, n, ids):
    legacy=load_module("task52_clue",CLUE52)
    t0=time.monotonic()
    out=np.concatenate([legacy.score(getter(np.arange(i,min(i+32,n))),center[1]) for i in range(0,n,32)])
    elapsed=time.monotonic()-t0
    require(np.isfinite(out).all(),"CLUE finite outputs")
    samples=[]
    for group in ids:
        for k in range(25):
            t=time.perf_counter_ns()
            legacy.score(getter(group),center[1])
            if k>=5:
                samples.append((time.perf_counter_ns()-t)/1e6)
    return out,{"device":"CPU","dev_score_s":elapsed,"batch8_ms_p50":float(np.median(samples)),
                "batch8_ms_p90":float(np.percentile(samples,90)),"n":len(samples)}


def execute(lock,m,ds):
    dest=stage_path(m,ds)
    dest.mkdir(parents=True,exist_ok=True)
    complete=dest/"COMPLETE.json"
    if complete.exists():
        receipt=read(complete)
        require(receipt["lock_sha256"]==sha(LOCK),"case resume identity")
        print("TASK55_REUSE_COMPLETE",m,ds,flush=True)
        return receipt
    tick=time.monotonic()
    b=binding(lock,ds)
    with tempfile.TemporaryDirectory(prefix=f"{m}-{ds}-",dir=D/"cache") as name:
        t=time.monotonic()
        cap=capture_model(lock,m)
        model_load=time.monotonic()-t
        try:
            native, plans, centers = collect(lock,m,ds,cap,Path(name),b)
        finally:
            cap.close()
            del cap
            release()
        cached={sp:open_raw(lock["raw"][ds][sp][m]["28"]) for sp in SPLITS}
        check={a:{} for a in ("CL","CA",*NEURAL)}
        timings={}
        new_names=[]
        ids=np.random.Generator(np.random.PCG64(2025)).permutation(N[ds][1])[:128].reshape(16,8)
        packed=np.load(dest/"clue_dev_deltas.npy",mmap_mode="r",allow_pickle=False)
        clraw, cloff=cached["val"]
        for method,get in (("CL",lambda z:state_delta(clraw,cloff,z)),("CA",lambda z:packed[z].astype(np.float64))):
            pred,timings[method]=clue_score(centers[method],get,N[ds][1],ids)
            rec=save(dest/f"{method}_score.npz",score=pred)
            cen=save(dest/f"{method}_centers.npz",center=centers[method],counts=np.bincount(b["train_label"],minlength=2))
            check[method]["deterministic"]={"score":rec,"center":cen,"params":0,"status":"TRAIN_CENTERS_ONLY"}
        for method in NEURAL:
            src=cached if method!="SG21" else native
            prep=time.monotonic()
            val=hs_pack(*src["val"],plans["val"]) if method=="HS" else Packed(*src["val"])
            if method=="SG21" and (m,ds)==("LB","gsm8k"):
                for seed in SEEDS:
                    item,error=replay_native(lock,b,val,seed)
                    if item is not None:
                        check[method][str(seed)]=item
                        print("TASK55_R4_REPLAY",ds,seed,error,flush=True)
                    else:
                        print("TASK55_R4_MISMATCH",ds,seed,error,"fit same frozen author protocol",flush=True)
            if len(check[method])<3:
                train=hs_pack(*src["train"],plans["train"]) if method=="HS" else Packed(*src["train"],resident=True)
                pack_s=time.monotonic()-prep
                for seed in SEEDS:
                    if str(seed) not in check[method]:
                        check[method][str(seed)]=fit(lock,m,ds,method,seed,train,val,b)
                        new_names.append(f"{method}/{seed}")
                del train
                release()
            else:
                pack_s=time.monotonic()-prep
            timings[method]=benchmark_saved(check[method]["42"],m,method,val,ids)
            timings[method]["train_pack_s"]=pack_s
            del val
            release()
        del native
    runs={"lock_sha256":sha(LOCK),"model":m,"dataset":ds,"runs":check,"cost":timings,
          "extract":identity(dest/"extract.json"),"model_load_s":model_load,"wall_s":time.monotonic()-tick,"new_fits":new_names}
    write(complete,runs)
    print("TASK55_CASE_DONE",m,ds,len(new_names),round(runs["wall_s"],1),flush=True)
    return runs


def pilot(lock):
    began=time.monotonic()
    results={}
    for m in NEW:
        load_time=time.monotonic()
        cap=capture_model(lock,m)
        load_time=time.monotonic()-load_time
        results[m]={"model_load_s":load_time,"cases":{}}
        batch=lock["models"][m]["batch"]
        for ds in DATA:
            b=binding(lock,ds)
            z=train_plan(lock,m,ds,"train")
            raw,off=open_raw(lock["raw"][ds]["train"][m]["28"])
            par=lock["coverage"][ds]["train"][m]
            starts=list(range(0,N[ds][0],batch))
            rng=np.random.Generator(np.random.PCG64(55021))
            chosen=rng.choice(starts,size=40,replace=False)
            cap.block(z,par["pad_id"],0,batch,True,True)
            torch.cuda.reset_peak_memory_stats()
            total=0.
            for a in sorted(chosen):
                t=time.monotonic()
                end=min(a+batch,N[ds][0])
                _d,_mid,anchor=cap.block(z,par["pad_id"],a,end,True,True)
                total+=time.monotonic()-t
                require(np.array_equal(anchor,raw[off[a]:off[end]]),f"pilot archive anchor {m}/{ds}/{a}")
            results[m]["cases"][ds]={"batches":len(chosen),"frozen_train_batch_ids":[int(x) for x in chosen],
                  "gpu_peak_bytes":torch.cuda.max_memory_allocated(),"warm_forward_s":total,
                  "estimate_extract_s":total/len(chosen)*sum((N[ds][i]+batch-1)//batch for i in (0,1))}
        cap.close()
        del cap
        release()
        for ds in DATA:
            b=binding(lock,ds)
            z=train_plan(lock,m,ds,"train")
            raw,off=open_raw(lock["raw"][ds]["train"][m]["28"])
            rec=results[m]["cases"][ds]
            for method in ("SG28","HS"):
                seed_everything(42)
                head=(old_hsrm_class() if method=="HS" else SGLDSVHead)(WIDTH[m]).cuda()
                opt=torch.optim.AdamW(head.parameters(),lr=0,weight_decay=1e-4)
                vals=[]
                if method=="HS":
                    train=hs_pack(raw,off,z)
                    g=hs_batches(problem_groups(b),42)
                else:
                    train=Packed(raw,off,resident=True)
                    rows=sg_pairs(b,ds,42)
                    choose=rng.choice(len(rows),size=(16,32),replace=False)
                    g=((np.r_[rows[ix,0],rows[ix,1]],None) for ix in choose)
                torch.cuda.reset_peak_memory_stats()
                for i in range(16):
                    t=time.monotonic()
                    training_step(head,opt,train,method,*next(g))
                    if i>=4:
                        vals.append(time.monotonic()-t)
                rec[method]={"warm_step_s":float(np.mean(vals)),"allocated_bytes":torch.cuda.max_memory_allocated()}
                del train,head,opt
                release()
            rec["estimate_fit_s"]=rec["SG28"]["warm_step_s"]*((N[ds][4]+31)//32)*5*6+rec["HS"]["warm_step_s"]*1000*3
            print("TASK55_PILOT",m,ds,rec["estimate_extract_s"],rec["estimate_fit_s"],flush=True)
    forward=sum(x["estimate_extract_s"] for m in results.values() for x in m["cases"].values())
    fit=sum(x["estimate_fit_s"] for m in results.values() for x in m["cases"].values())
    predicted=(forward+fit)*1.4+sum(x["model_load_s"] for x in results.values())*2
    budget=read(T52/"RUN_PLAN.json")["cost"]
    ok=predicted<=3600*budget["warning_gpu_hours"]
    data={"status":"PILOT_AND_RESOURCE_PASS" if ok else "RESOURCE_WARNING_STOP","lock_sha256":sha(LOCK),"details":results,
          "wall_s":time.monotonic()-began,
          "forecast_extract_s":forward,"forecast_fit_s":fit,"forecast_total_s":predicted,"safety_factor":1.4,
          "reference_warning_gpu_hours":budget["warning_gpu_hours"],"reference_hard_gpu_hours":budget["hard_gpu_hours"],
          "device":torch.cuda.get_device_name(),"torch":torch.__version__}
    write(RESULT/"RESOURCE_PILOT.json",data)
    print("TASK55_RESOURCE",data["status"],"forecast GPU hours",round(predicted/3600,3),flush=True)
    require(ok,"measured forecast above historical Task52 resource warning")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("pilot","execute"))
    args=p.parse_args()
    lock=read_lock("engine55.py")
    for r in lock["sources"].values():
        checked(r)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    require(torch.cuda.is_available(), "Task55 authorized CUDA stage")
    if args.stage=="pilot":
        pilot(lock)
        return
    plan=read(RESULT/"RESOURCE_PILOT.json")
    require(plan["status"]=="PILOT_AND_RESOURCE_PASS" and plan["lock_sha256"]==sha(LOCK),"Task55 pilot gate")
    started=time.monotonic()
    cells={}
    for model in NEW:
        for ds in DATA:
            require(time.monotonic()-started < 3600*plan["reference_warning_gpu_hours"],"historical GPU time gate")
            cells[f"{model}/{ds}"]=execute(lock,model,ds)
    write(RESULT/"FIT_COMPLETE.json",{"status":"ALL_TASK55_CASES_COMPLETE","wall_s":time.monotonic()-started,
          "lock_sha256":sha(LOCK),"cases":cells,"gpu":torch.cuda.get_device_name(),"torch":torch.__version__})
    print("TASK55_EXECUTION_COMPLETE",len(cells),sum(len(x["new_fits"]) for x in cells.values()),round(time.monotonic()-started,1),flush=True)


if __name__=="__main__":
    main()
