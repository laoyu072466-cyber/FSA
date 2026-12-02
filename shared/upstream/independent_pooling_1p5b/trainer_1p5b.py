import argparse
import hashlib
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import pooling
import raw_cache as raw
from preflight import task20
from raw_cache import CACHE, DEVICE, HERE, SOURCE, atomic, check, read, sha
from vfrm.wo07_io import auroc

ARMS = {"MS": (64,96), "Std-only": (32,186), "LME": (32,186), "Segment": (192,33)}
SEED = 42
METRICS = ("pair_macro", "best8", "auroc")
original = pooling.original
prior = SOURCE.prior
T22 = HERE.parent / "AIJ-Task22-Pooling-Benchmark"


def state_hash(module):
    return SOURCE.assets.canonical_hash({name: hashlib.sha256(v.detach().cpu().numpy().tobytes()).hexdigest()
                                          for name,v in module.state_dict().items()})


class Head(nn.Module):
    def __init__(self,arm):
        super().__init__()
        self.arm=arm
        original.base.seed_everything(SEED)
        self.proj=nn.Linear(1536,128,bias=False)
        self.proj_ln=nn.LayerNorm(128)
        self.phi=nn.Sequential(nn.Linear(128,32),nn.ReLU())
        self.rho=nn.Sequential(nn.Linear(*ARMS[arm]),nn.ReLU(),nn.Linear(ARMS[arm][1],1))

    def front(self):
        return {"projection":self.proj,"layer_norm":self.proj_ln,"phi":self.phi}

    def encode(self,h,valid):
        u=self.phi(self.proj_ln(self.proj(h)))
        padded=u.new_zeros((*valid.shape,32))
        padded[valid]=u
        return padded

    def pool(self,u,valid):
        if self.arm=="Std-only":
            return pooling.deterministic("MS",u,valid)[:,32:]
        return pooling.deterministic(self.arm,u,valid)

    def forward(self,h,valid):
        return self.rho(self.pool(self.encode(h,valid),valid)).squeeze(-1)


class CacheData:
    def __init__(self,group,path,record):
        check(path.stat().st_size==record["bytes"] and sha(path)==record["sha256"], f"raw cache {path.parent.name} hash differs")
        off=group["offsets"]
        check(record["shape"]==[int(off[-1]),1536] and group["proof"]["offsets_sha256"]==record["offsets_sha256"]
              and group["proof"]["candidate_meta_sha256"]==record["candidate_meta_sha256"], "cache metadata differs")
        self.values=np.memmap(path,dtype="<f2",mode="r",shape=tuple(record["shape"]))
        self.offset=off
        self.lengths=np.diff(off)
        self.n=len(self.lengths)

    def batch(self,rows):
        lengths=self.lengths[list(rows)]
        limit=int(lengths.max())
        parts=[self.values[self.offset[i]:self.offset[i+1]] for i in rows]
        # Transfer only real tokens; FP16 values are promoted without rounding before the trainable projection.
        h=torch.from_numpy(np.concatenate(parts)).to(DEVICE).float()
        n=torch.as_tensor(lengths,device=DEVICE)
        valid=torch.arange(limit,device=DEVICE)[None,:] < n[:,None]
        return h,valid


def prepare_data():
    manifest_path=CACHE/"manifest.json"
    config_path=CACHE/"frozen_configuration.json"
    manifest=read(manifest_path)
    config=read(config_path)
    check((manifest["status"],manifest["bytes"],manifest["rows"],manifest["test_accessed"]) ==
          ("PASS",50313030656,50134,False) and sha(config_path)==manifest["configuration_sha256"]
          and config["raw_code_sha256"]==sha(raw.__file__), "full verified raw manifest missing")
    data,preflight=raw.load_groups()
    check(config["preflight_sha256"]==preflight and set(manifest["groups"])==
          {f"{d}_{s}" for d, obj in data.items() for s in obj["groups"]}, "raw cache sources differ")
    archived=read(T22/"frozen_configuration.json")
    check(sha(T22/"pooling.py")==archived["scripts"]["pooling.py"]==sha(pooling.__file__)
          and sha(original.__file__)==archived["upstream_sha256"]["original_single_code"]
          and sha(original.base.__file__)==archived["upstream_sha256"]["original_pair_code"],
          "historical pooling or pair recipe changed")
    check((original.LR,original.WD,original.PAIR_BATCH,original.MAX_EPOCHS,original.PATIENCE,original.GRAD_CLIP)==
          (1e-3,1e-4,32,5,2,1.),"original training recipe changed")
    plan_path=raw.ROOT/"manifests/r9_e8_validation_subsets_seed2024.json"
    check(sha(plan_path)==config_r9()["r9_sha256"],"historical R9 differs")
    r9=read(plan_path)["datasets"]
    build=task20()
    contexts, evidence={},{}
    for dataset,obj in data.items():
        groups=obj["groups"]
        cache={}
        for split,group in groups.items():
            name=f"{dataset}_{split}"
            path=CACHE/name
            record=manifest["groups"][name]
            check(sha(path/"offsets.npy")==record["offsets_sha256"] and
                  sha(path/"candidate_meta.jsonl")==record["candidate_meta_sha256"],"new raw sidecars differ")
            cache[split]=CacheData(group,path/"hidden.f16.mmap",record)
            print("TASK24_TRAIN_CACHE_PASS",name,cache[split].n,flush=True)
        orders,stats=prior.original_pair_order(groups["train"]["rows"])
        pairs,val_stats=original.base.build_pairs(groups["val"]["rows"],SEED)
        pair_path=SOURCE.T09/f"{dataset}_seed42_pairs.json"
        checked=read(pair_path)
        order_sha=[hashlib.sha256(o.numpy().tobytes()).hexdigest() for o in orders]
        check(checked["epoch_order_sha256"]==order_sha and checked["train"]==stats and
              checked["validation"]==val_stats and checked["validation_identities"]==[list(x) for x in pairs],
              "pair stream differs from historical Single")
        nquestions=189 if dataset=="gsm8k" else 158
        questions,plan=build.r9_plan(groups["val"]["keys"],r9[dataset],nquestions)
        plan=np.stack(plan)
        check(plan.shape==(nquestions,50,8),"historical subset plan differs")
        labels=np.asarray([k[4] for k in groups["val"]["keys"]],dtype=np.int8)
        contexts[dataset]={"groups":groups,"cache":cache,"orders":[o.numpy() for o in orders],
                           "pairs":pairs,"questions":questions,"plan":plan,"labels":labels}
        evidence[dataset]={"pair_archive_sha256":sha(pair_path),"pair_order_sha256":order_sha,
                           "r9_sha256":sha(plan_path),"counts":{s:c.n for s,c in cache.items()}}
    return contexts,{"raw_manifest_sha256":sha(manifest_path),"raw_config_sha256":sha(config_path),
                     "Task22_original_pooling_sha256":sha(pooling.__file__),"groups":evidence}


def config_r9():
    return read(T22/"frozen_configuration.json")["provenance"]["sources"]


def evaluate(scores,context):
    v=scores[context["plan"]]
    tied=v==v.max(axis=2,keepdims=True)
    good=(context["labels"][context["plan"]]*tied).sum(axis=2)
    exact=(good*(840//tied.sum(axis=2))).sum(axis=1)
    macro,micro=original.base.pair_metrics_selection(scores,context["pairs"])
    metrics={"pair_macro":macro,"pair_micro":micro,"best8":float((exact/42000).mean()),
             "auroc":auroc(context["labels"],scores)}
    check(np.isfinite(list(metrics.values())).all(),"nonfinite validation metrics")
    return metrics,exact


@torch.inference_mode()
def predict(head,data):
    order=range(data.n)
    out=torch.cat([head(*data.batch(order[a:a+48])) for a in range(0,data.n,48)]).cpu().numpy()
    check(out.shape==(data.n,) and np.isfinite(out).all(),"invalid validation predictions")
    return out


@torch.inference_mode()
def benchmark(head,data):
    rng=np.random.default_rng(42)
    rows=rng.choice(data.n,256,replace=False).reshape(8,32)
    out=[]
    for batch in rows:
        h,valid=data.batch(batch)
        u=head.encode(h,valid)
        for _ in range(5):
            head.rho(head.pool(u,valid))
        intervals=[(torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)) for _ in range(40)]
        for a,b in intervals:
            a.record()
            head.rho(head.pool(u,valid))
            b.record()
        torch.cuda.synchronize()
        out.extend(a.elapsed_time(b) for a,b in intervals)
    return {"head_median_ms":float(np.median(out)),"head_p90_ms":float(np.percentile(out,90))}


def train_arm(dataset,arm,context,configuration_sha,digests,replay):
    loc=HERE/"training"/dataset/arm
    trace_file=loc/"trace.json"
    costs_file=loc/"costs.json"
    torch.cuda.reset_peak_memory_stats()
    head=Head(arm).to(DEVICE)
    components={k:sum(p.numel() for p in m.parameters()) for k,m in {**head.front(),"rho":head.rho}.items()}
    check(all(state_hash(m)==digests[k] for k,m in head.front().items()),"shared front initialization differs")
    initial={name:p.detach().clone() for name,p in head.named_parameters()}
    ident={"dataset":dataset,"arm":arm,"seed":SEED,"configuration_sha256":configuration_sha,
           "initial_head_sha256":state_hash(head)}
    opt=torch.optim.AdamW(head.parameters(),lr=original.LR,weight_decay=original.WD)
    trace=read(trace_file) if trace_file.exists() else []
    if not replay:
        loc.mkdir(parents=True,exist_ok=True)
    cache=context["cache"]

    def restore(epoch):
        f=loc/f"epoch_{epoch:02d}.pt"
        z=loc/f"epoch_{epoch:02d}_scores.npz"
        line=trace[epoch]
        check(line["epoch"]==epoch and sha(f)==line["checkpoint_sha256"] and sha(z)==line["scores_sha256"],
              "epoch archive differs")
        state=torch.load(f,map_location="cpu",weights_only=True)
        check((state["identity"],state["epoch"])==(ident,epoch),"checkpoint provenance differs")
        head.load_state_dict(state["head"],strict=True)
        opt.load_state_dict(state["optimizer"])
        with np.load(z,allow_pickle=False) as archive:
            saved=archive["score"]
        pred=predict(head.eval(),cache["val"])
        metrics,_=evaluate(pred,context)
        check(np.array_equal(saved,pred) and all(line[k]==v for k,v in metrics.items()),"archived evaluation differs")
        return pred

    def save(epoch,loss,seconds,updates):
        f=loc/f"epoch_{epoch:02d}.pt"
        z=loc/f"epoch_{epoch:02d}_scores.npz"
        pred=predict(head.eval(),cache["val"])
        metrics,_=evaluate(pred,context)
        prior.save_checkpoint(f,{"identity":ident,"epoch":epoch,"head":head.state_dict(),"optimizer":opt.state_dict()})
        SOURCE.atomic_npz(z,{"score":pred})
        trace.append({"epoch":epoch,**metrics,"train_loss":loss,"train_seconds":seconds,"updates":updates,
                      "checkpoint_sha256":sha(f),"scores_sha256":sha(z),
                      "peak_gpu_bytes":torch.cuda.max_memory_allocated()})
        atomic(trace_file,trace)
        print("TASK27_HEAD_EPOCH",dataset,arm,epoch,metrics,"updates",updates,flush=True)

    if trace:
        for ep in range(len(trace)) if replay else (len(trace)-1,):
            restore(ep)
    else:
        check(not replay,"missing scores-only checkpoint")
        save(0,None,0.,0)

    def selected():
        return max(trace[1:],key=lambda e:e["pair_macro"])["epoch"] if len(trace)>1 else 0

    def finished():
        epoch=trace[-1]["epoch"]
        best=selected()
        return epoch==original.MAX_EPOCHS or (best>0 and epoch-best>=original.PATIENCE)

    if replay:
        check(finished(),"completed head artifacts missing")
    steps=trace[-1]["updates"]
    while not finished():
        epoch=trace[-1]["epoch"]+1
        order=context["orders"][epoch-1]
        started=time.perf_counter()
        total=torch.zeros((),device=DEVICE)
        head.train()
        for a in range(0,len(order),original.PAIR_BATCH):
            block=order[a:a+original.PAIR_BATCH]
            p,n=block.T
            h,valid=cache["train"].batch(np.concatenate((p,n)))
            opt.zero_grad(set_to_none=True)
            pred=head(h,valid)
            loss=F.softplus(-(pred[:len(p)]-pred[len(p):])).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(),original.GRAD_CLIP,error_if_nonfinite=True)
            opt.step()
            steps+=1
            if steps==1:
                grad=float(head.proj.weight.grad.norm())
                check(math.isfinite(grad) and grad>0,"first projection gradient is zero or nonfinite")
                print("TASK27_HEAD_FIRST_STEP",dataset,arm,"loss",float(loss.detach()),"projection_grad",grad,flush=True)
            total+=loss.detach()*len(block)
        avg=float(total)/len(order)
        check(math.isfinite(avg),"nonfinite training loss")
        save(epoch,avg,time.perf_counter()-started,steps)
    ep=selected()
    pred=restore(ep)
    delta={k:sum(float((p.detach()-initial[k+"."+n]).square().sum()) for n,p in m.named_parameters())**.5
           for k,m in (("proj",head.proj),("proj_ln",head.proj_ln),("phi",head.phi),("rho",head.rho))}
    check(all(v>0 for v in delta.values()),"selected full-head component did not update")
    if replay or costs_file.exists():
        latency=read(costs_file)
        check(latency["checkpoint_sha256"]==trace[ep]["checkpoint_sha256"],"head cost evidence differs")
    else:
        latency={"checkpoint_sha256":trace[ep]["checkpoint_sha256"],**benchmark(head,cache["val"])}
        atomic(costs_file,latency)
    run={"params":sum(components.values()),"components":components,"component_change_l2":delta,
         "selected_epoch":ep,"train_seconds":sum(row["train_seconds"] for row in trace),
         "updates":steps,"initial_head_sha256":ident["initial_head_sha256"],
         "checkpoint":str((loc/f"epoch_{ep:02d}.pt").relative_to(HERE)),
         **latency,"trace":trace}
    check(steps==(len(trace)-1)*math.ceil(len(context["orders"][0])/original.PAIR_BATCH),"update count differs")
    print("TASK27_HEAD_PASS",dataset,arm,"epoch",ep,flush=True)
    return pred,run


def smoke():
    valid=torch.arange(8)[None,:]<torch.tensor([8,2,1])[:,None]
    h=torch.arange(11*1536,dtype=torch.float32).reshape(-1,1536).sin()
    ref=Head("MS")
    front={k:state_hash(m) for k,m in ref.front().items()}
    original.base.seed_everything(SEED)
    match=original.StateSetHead(1536)
    check(state_hash(ref)==state_hash(match),"original MS seed42 initialization differs")
    params={"MS":469473,"Std-only":469461,"LME":469461,"Segment":469539}
    for arm,(d,w) in ARMS.items():
        m=Head(arm)
        check(sum(p.numel() for p in m.parameters())==params[arm]
              and all(state_hash(v)==front[k] for k,v in m.front().items()),"parameter/initialization smoke failed")
        pooled=m.pool(m.encode(h,valid),valid)
        check(pooled.shape==(3,d) and torch.isfinite(pooled).all(),"pool smoke failed")
        m(h,valid).square().mean().backward()
        check(all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()),"full gradient smoke failed")
    return front


def differences(metrics,credits):
    n=len(credits["MS"])
    draws=np.random.default_rng(2025).integers(0,n,size=(10000,n))
    result={}
    for arm in ARMS:
        q=credits[arm]-credits["MS"]
        lo,hi=np.percentile(q[draws].sum(axis=1),[2.5,97.5])*100/(n*42000)
        result[arm]={**{k+"_delta_pp":100*(metrics[arm][k]-metrics["MS"][k]) for k in METRICS},
                     "best8_ci95_pp":[float(lo),float(hi)]}
        check(abs(float(100*q.mean()/42000)-result[arm]["best8_delta_pp"])<1e-12,"exact Best@8 delta differs")
    return result


def report(rows,diffs):
    g,m=(diffs[d] for d in ("gsm8k","math"))
    lines=[
        "# Task24｜独立前端训练的池化对照","",
        "Qwen2.5-Math-7B 冻结。两个数据集各训练四个 seed 42 完整验证头，投影、LayerNorm、φ 与 ρ 均从新初始化开始。",
        "", "| 数据集 | 读出 | 验证 Pair-Macro | 验证 Best@8 | 验证 AUROC | 所选 epoch | 完整参数 | 训练秒 | 池化＋评分 ms |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        lines.append(f"| {r['dataset'].upper()} | {r['arm']} | {r['pair_macro']:.3%} | {r['best8']:.3%} | "
                     f"{r['auroc']:.3%} | {r['selected_epoch']} | {r['params']:,} | {r['train_seconds']:.1f} | "
                     f"{r['head_median_ms']:.3f} |")
    lines+=["","| 数据集 | 对比 | Δ Best@8（百分点） | 探索性 95% CI | Δ Pair-Macro | Δ AUROC |",
            "| --- | --- | ---: | --- | ---: | ---: |"]
    for d,contrasts in diffs.items():
        for arm in ("Std-only","LME","Segment"):
            c=contrasts[arm]
            lo,hi=c["best8_ci95_pp"]
            lines.append(f"| {d.upper()} | {arm}−MS | {c['best8_delta_pp']:+.3f} | [{lo:+.3f}, {hi:+.3f}] | "
                         f"{c['pair_macro_delta_pp']:+.3f} | {c['auroc_delta_pp']:+.3f} |")
    lines+=["",f"独立训练后，Segment 相对 MS 的 Best@8 差为 GSM8K {g['Segment']['best8_delta_pp']:+.3f}、"
            f"MATH {m['Segment']['best8_delta_pp']:+.3f} 个百分点。LME 对应差为 "
            f"{g['LME']['best8_delta_pp']:+.3f}、{m['LME']['best8_delta_pp']:+.3f}。"
            "Task23 描述了两种读出在 GSM8K 正、MATH 负的冻结前端结果。",
            f"MATH 的 Std-only 相对独立 MS 的 Best@8 差为 {m['Std-only']['best8_delta_pp']:+.3f} 个百分点。",
            "","原始缓存为 block28 的 FP16 有效响应数据。训练按原候选与 pair 顺序，从实际 token 的 FP32 投影开始。"
            "逐 token 特征计算后再按原 mask 补齐，四臂共用同一内存布局。"
            "四臂的投影、LayerNorm、φ 初始化逐张量一致，Std-only 和 LME 评分尾部也使用相同初值。"
            "有效输入维数为 64、32、32、192，rho 隐层宽度为 96、186、186、33。",
            "","按验证 Pair-Macro 严格提高选模，并列取最早，最多五轮、早停耐心二。"
            "Best@8 使用原 R9 固定子集，最高分并列取期望正确率，按题等权。"
            "区间为按题配对重采样 10,000 次。延迟从已生成的 token 特征开始，计入池化和 rho。"
            "验证集曾反复用于探索，本轮为单 seed，测试访问为零。",
            "",f"分项参数、逐轮与逐题结果、检查点和来源哈希在实验目录。复算使用 `bash {HERE}/run.sh --scores-only`。",""]
    f=HERE/"REPORT.md"
    temp=f.with_suffix(".md.pending")
    temp.write_text("\n".join(lines),encoding="utf-8")
    temp.replace(f)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--scores-only",action="store_true")
    parser.add_argument("--smoke",action="store_true")
    args=parser.parse_args()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    fronts=smoke()
    print("TASK24_HEAD_SMOKE_PASS",len(ARMS),flush=True)
    if args.smoke:
        return
    contexts,proof=prepare_data()
    cfg={
        "seed":SEED,"backbone":"Qwen2.5-Math-7B","block":28,"head_training":"independent_full_W_LayerNorm_phi_rho",
        "arms":{a:{"input":d,"width":w} for a,(d,w) in ARMS.items()},"common_front_initial_sha256":fronts,
        "head_initial_sha256":{a:state_hash(Head(a)) for a in ARMS},"sources":proof,
        "recipe":{"lr":original.LR,"weight_decay":original.WD,"batch_pairs":original.PAIR_BATCH,
                  "epoch_max":original.MAX_EPOCHS,"patience":original.PATIENCE,"grad_clip":original.GRAD_CLIP,
                  "selection":"strict_pair_macro_earliest_training_epoch","optimizer":"AdamW","loss":"pair_softplus"},
        "readout":"pack_effective_FP16_to_FP32_project_then_mask_pad","timing":"fixed8x32_40repeats_pool_plus_rho",
        "bootstrap":{"unit":"question","draws":10000,"seed":2025},"test_accessed":False,
        "gpu":torch.cuda.get_device_name(DEVICE),"torch":str(torch.__version__),
        "script_hashes":{n:sha(HERE/n) for n in ("train.py","raw_cache.py","run.sh")},
    }
    cfg_path=HERE/"training_configuration.json"
    res_path=HERE/"result_manifest.json"
    replay=args.scores_only or res_path.exists()
    if replay or cfg_path.exists():
        check(read(cfg_path)==cfg,"frozen eight-head configuration differs")
    else:
        atomic(cfg_path,cfg)
    digest=sha(cfg_path)
    print("TASK24_TRAIN_PROTOCOL_PASS",digest,flush=True)
    rows,epochs,qrows,paths=[],[],[],[]
    records,contrasts={},{}
    for dataset,ct in contexts.items():
        metrics,preds,credits,records[dataset]={},{},{},{}
        keys=ct["groups"]["val"]["keys"]
        for arm in ARMS:
            print("TASK24_HEAD_START",dataset,arm,flush=True)
            pred,run=train_arm(dataset,arm,ct,digest,fronts,replay)
            metrics[arm],credits[arm]=evaluate(pred,ct)
            preds[arm],records[dataset][arm]=pred,run
            parts={f"params_{k}":v for k,v in run["components"].items()}
            rows.append({"dataset":dataset,"arm":arm,**metrics[arm],**parts,**{k:run[k] for k in
                         ("params","selected_epoch","train_seconds","head_median_ms","head_p90_ms","updates")}})
            epochs.extend({"dataset":dataset,"arm":arm,**r} for r in run["trace"])
        contrasts[dataset]=differences(metrics,credits)
        qrows.extend({"dataset":dataset,"problem_id":q,**{arm:float(v[i]/42000) for arm,v in credits.items()}}
                     for i,q in enumerate(ct["questions"]))
        name=f"{dataset}_val_scores.npz"
        payload={"dataset":np.asarray(dataset),"split":np.asarray("val"),"seed":np.asarray(SEED),
                 "problem_id":np.asarray([k[2] for k in keys]),"candidate_index":np.asarray([k[3] for k in keys]),
                 "label":ct["labels"],**preds}
        if replay:
            with np.load(HERE/name,allow_pickle=False) as z:
                check(set(payload)==set(z.files) and all(np.array_equal(z[k],v) for k,v in payload.items()),
                      "final score archive differs")
        else:
            SOURCE.atomic_npz(HERE/name,payload)
        paths.append(name)

    result={"status":"PASS","training_runs":sum(map(len,records.values())),"test_accessed":False,
            "configuration_sha256":digest,"records":records,"rows":rows,"contrasts":contrasts}
    check(result["training_runs"]==8 and len(qrows)==347,"eight-head result scope differs")
    if replay:
        old=read(res_path)
        check(all(old[k]==v for k,v in result.items()) and all(sha(HERE/p)==v for p,v in old["outputs"].items()),
              "Task24 result replay differs")
        print("TASK24_OFFLINE_RECALC_PASS",8,flush=True)
        return
    rowsfile=[{**row,**contrasts[row["dataset"]][row["arm"]]} for row in rows]
    for name,table in (("per_run.csv",rowsfile),("per_epoch.csv",epochs),("per_problem.csv",qrows)):
        prior.write_csv(HERE/name,table)
        paths.append(name)
    report(rows,contrasts)
    paths.append("REPORT.md")
    result["outputs"]={p:sha(HERE/p) for p in paths}
    atomic(res_path,result)
    print("AIJ_TASK24_COMPLETE",8,flush=True)


if __name__=="__main__":
    main()
