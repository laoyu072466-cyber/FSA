"""Measure the registered pure-readout, warm mmap and re-encoding paths on dev rows."""
from __future__ import annotations

import time

import numpy as np
import torch

from small33 import *
from gpu33 import ready_gpu, cuda_lme, CACHES, SCORE_RECEIPT
from score33 import hsrm_heads
from archives33 import ARCHIVE, SG_CODE
from engine55 import SGLDSVHead
from r1code.extraction_cde import load_model, load_tokenizer, tokenize_batch
from types import SimpleNamespace
import clue52

BENCH=ROOT/"EFFICIENCY_BENCHMARK.json"


def local_positions(mode,lengths,plan,rows):
    if mode=="E":
        return [np.array([int(n)-1]) for n in lengths]
    if mode=="CL":
        return [np.array([0,int(n)-1]) for n in lengths]
    if mode=="HS":
        o=plan["step_offsets"];z=plan["step_indices"]
        return [z[o[i]:o[i+1]] for i in rows]
    if mode in VIEWS:
        m=offsets_masks(lengths)
        o=m["offsets"]
        return [m[mode][a:b] for a,b in zip(o[:-1],o[1:],strict=True)]
    return [np.arange(n,dtype=np.int64) for n in lengths]


def padded(seq,mask_required=True):
    counts=[len(x) for x in seq]
    if not mask_required:
        return torch.cat(seq),torch.arange(max(counts),device="cuda")[None,:]<torch.as_tensor(counts,device="cuda")[:,None]
    raw=torch.nn.utils.rnn.pad_sequence(seq,batch_first=True)
    valid=torch.arange(raw.shape[1],device="cuda")[None,:]<torch.as_tensor(counts,device="cuda")[:,None]
    return raw,valid


class DeviceEncoder:
    def __init__(self,source):
        self.net=load_model(MODEL,SimpleNamespace(label=REPO,num_blocks=28))
        self.tokens=load_tokenizer(MODEL)
        self.source=source
        self.layer=28
        self.capture=None
        self.listeners=[self.net.model.layers[k-1].register_forward_hook(self._hook(k)) for k in (21,28)]

    def _hook(self,k):
        def fn(m,i,o):
            if k==self.layer:
                self.capture=o[0] if isinstance(o,tuple) else o
        return fn

    def encode(self,rows,layer,positions):
        data=[self.source[i] for i in rows]
        self.layer=layer;self.capture=None
        batch=tokenize_batch(self.tokens,[x["problem"] for x in data],[x["solution_text"] for x in data],4096).to("cuda")
        self.net.model(input_ids=batch.input_ids,attention_mask=batch.attention_mask,use_cache=False,
                       output_hidden_states=False,return_dict=True)
        check(self.capture is not None,"Expected encoder hook")
        h=self.capture
        self.capture=None
        base=torch.split(torch.nonzero(batch.response_mask,as_tuple=False)[:,1],batch.response_lengths)
        return [h[i,base[i][torch.as_tensor(positions[i],dtype=torch.long,device="cuda")]].half() for i in range(len(rows))]

    def close(self):
        for h in self.listeners:
            h.remove()
        self.net=None


def scorer_inputs(method,arr):
    if method=="CL":
        x=np.asarray(arr,dtype=np.float64)
        return ((x[:,1]-x[:,0])[:,None,:],)
    return padded([a.cuda().float() for a in arr],method in ("SG","HS"))


def cpu_values(raw,off,rows,positions):
    return [np.array(raw[off[i]+x],copy=True) for i,x in zip(rows,positions,strict=True)]


def run_timing(spec,candidate_batches,batch,mode,prepare,eager,reencode):
    all_values={k:[] for k in ("pure_head","hot_mmap_to_score","reencode_text_to_score")}
    peaks={k:[] for k in all_values}
    incremental={k:[] for k in all_values}
    for j in range(spec["warmup"]+spec["samples"]):
        rows=candidate_batches[j%len(candidate_batches)]
        branch=[("pure_head",eager(prepare(rows))),("hot_mmap_to_score",lambda: eager(prepare(rows))()),
                ("reencode_text_to_score",lambda:reencode(rows))]
        for k,case in branch:
            torch.cuda.synchronize()
            base=torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            t=time.perf_counter_ns()
            case()
            torch.cuda.synchronize()
            delta=(time.perf_counter_ns()-t)/1e6
            if j>=spec["warmup"]:
                all_values[k].append(delta)
                peak=torch.cuda.max_memory_allocated()
                peaks[k].append(peak)
                incremental[k].append(max(0,peak-base))
    return {k:{"p50_ms":float(np.quantile(v,.5)),"p95_ms":float(np.quantile(v,.95)),
               "vram_peak_bytes":max(peaks[k]),"vram_increase_bytes":max(incremental[k]),"raw_ms":v}
            for k,v in all_values.items()}


@torch.inference_mode()
def run():
    if BENCH.exists():
        print("V33_BENCH_ALREADY_SEALED",sha(BENCH),flush=True)
        return
    inp=load_lock("inputs")
    registered=load_lock("eval")["bench"]
    arc=read_json(ARCHIVE)
    sel=load_lock("select")["cells"]
    sc=read_json(SCORE_RECEIPT)
    ready_gpu()
    d=inp["training"]["gsm8k"]["train_dev"]["val"]
    raw28,off=memmap(d)
    root=R1/"caches/geo_s2_001/qwen25math_1p5b/block_21/gsm8k_val"
    h=read_json(root/"cache_manifest.json")
    check(h["canonical_sha256"]==d["canonical"]["sha256"] and h["readout_block_one_based"]==21,"Bench older layer 21")
    st=source(root/"hidden.f16.mmap",h["files"]["hidden.f16.mmap"]["sha256"])
    ids=source(root/"offsets.npy",h["files"]["offsets.npy"]["sha256"])
    raw21,o21=memmap({"values":st,"offsets":ids,"shape":h["shape"]})
    check(np.array_equal(off,o21),"Same frozen dev response offsets")
    b=arrays(pin(d["tokens"])); lens=np.diff(off)
    src=read_jsonl(pin(d["canonical"]))
    ind=registered["candidate_ids"]
    heads={}
    for a in ARMS:
        rec=sel[f"gsm8k/{a}/42"]
        if rec["status"]=="COMPLETE":
            for v in VIEWS:
                heads[f"{a}/{v}"]=(v,cuda_lme(rec["checkpoint"]),28,"cuda")
    for method in ("E","F"):
        heads[method]=(method,cuda_lme(inp["training"]["gsm8k"]["heads"][method+"_42"]),28,"cuda")
    if arc["pools"]["test"]["native"]["SG"]["status"]=="VERIFIED_HISTORICAL":
        x=next(r for r in arc["pools"]["test"]["native"]["SG"]["heads"] if r["seed"]==42)
        m=SGLDSVHead(WIDTH)
        m.load_state_dict(torch.load(pin(x["checkpoint"]),weights_only=True,map_location="cpu")["head_state_dict"])
        heads["SG"]=("SG",m.cuda().requires_grad_(False).eval(),21,"cuda")
    if arc["pools"]["test"]["native"]["HS"]["status"]=="VERIFIED_HISTORICAL":
        heads["HS"]=("HS",hsrm_heads(arc["pools"]["test"]["native"]["HS"])["HS_42"],28,"cuda")
    if "gsm8k" in sc["class_centers"]:
        c=arrays(pin(sc["class_centers"]["gsm8k"]["center"]))["centers"][1]
        heads["CL"]=("CL",lambda x:clue52.score(x,c),28,"cpu")
    dev={}
    with gpu_session("benchmark","gsm8k_val") as session:
        model=DeviceEncoder(src)
        try:
            for key,(mode,head,layer,device) in heads.items():
                raw=raw21 if layer==21 else raw28
                def eager(args):
                    def action():
                        v=head(*args)
                        return v["score"] if mode=="SG" else v
                    return action
                def prep(rows):
                    p=local_positions(mode,lens[rows],b,rows)
                    seq=cpu_values(raw,off,rows,p)
                    if mode=="CL":
                        return scorer_inputs(mode,seq)
                    return scorer_inputs(mode,[torch.from_numpy(v) for v in seq])
                def end_to_end(rows):
                    p=local_positions(mode,lens[rows],b,rows)
                    z=model.encode(rows,layer,p)
                    if mode=="CL":
                        arg=scorer_inputs(mode,[x.cpu().numpy() for x in z])
                    else:
                        arg=scorer_inputs(mode,z)
                    return eager(arg)()
                for size in registered["batch_sizes"]:
                    batches=[np.asarray(ind[i:i+size],dtype=np.int64) for i in range(0,len(ind),size)]
                    rec=run_timing(registered,batches,size,mode,prep,eager,end_to_end)
                    rec.update({"device":device,"layer":layer,"state_vectors_for_32":sum(len(z) for x in batches for z in local_positions(mode,lens[x],b,x)),
                                "frozen_dev_samples":ind,"gpu":torch.cuda.get_device_name()})
                    dev[f"{key}/batch{size}"]=rec
                print("V33_COST_BENCH",key,flush=True)
        finally:
            model.close()
    seal(BENCH,{"status":"COMPLETE","definition":"Frozen dev batches; synchronized wall clock. Pure readout starts with resident inputs. Reencode starts with original text and selects native states on device.",
                "gpu":torch.cuda.get_device_name(),"profile":dev,"dev_layer21":st,"eval_sha256":sha(LOCKS["eval"]),"code":source(__file__)})
    print("V33_BENCH_DONE",sha(BENCH),flush=True)


if __name__=="__main__":
    run()
