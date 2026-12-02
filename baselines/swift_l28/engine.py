"""Run the archived SWIFT routines on the accepted block-28 inputs."""
import argparse
import gc
import hashlib
import os
import sys
from pathlib import Path
import numpy as np
import torch
from preflight import ROOT,LEGACY,MODELS,SEEDS,read,save,sha,check,offset,sized

METHOD="swift_l28"
NAMES={"QM7":"Qwen2.5-Math-7B","LM3":"FineMath-Llama-3B","QM1.5":"Qwen2.5-Math-1.5B"}
from vfrm import heads
from vfrm import train,train_7b,pair_dataset,pair_dataset_7b,score,score_7b


class Cache:
    """Expose the same sequences and zero-padded FP32 batches as the archive."""
    def __init__(self,path,spec):
        self.group_dir=Path(path);self.group_dir.mkdir(parents=True,exist_ok=True)
        self.rawpath=Path(spec["raw"]["path"])
        check(sized(self.rawpath)==spec["stat"],"cache changed after SHA gate")
        self.hidden=np.memmap(self.rawpath,mode="r",dtype="<f2",shape=tuple(spec["shape"]))
        self.offsets=offset(spec["offsets"]["path"]);self.lengths=np.diff(self.offsets)
        self.metadata=[__import__("json").loads(line) for line in Path(spec["legacy_meta"]).open() if line.strip()]
        for r,n in zip(self.metadata,self.lengths,strict=True):r["response_tokens"]=int(n)
        meta=self.group_dir/"candidate_meta.jsonl"
        if not meta.exists():
            import json
            t=meta.with_suffix(".tmp");t.write_text("".join(json.dumps(a,ensure_ascii=False,separators=(",",":"))+"\n" for a in self.metadata));os.replace(t,meta)
        link=self.group_dir/"hidden.f16.mmap"
        if not link.exists():link.symlink_to(self.rawpath)
        check(link.resolve()==self.rawpath.resolve(),"published input link")
        self.manifest={"kind":"block28_pre_final_norm","dtype":"float16","files":{"hidden.f16.mmap":spec["raw"]},"status":"PASS"}
        save(self.group_dir/"cache_manifest.json",dict(self.manifest,rawpath=str(self.rawpath),offsets=spec["offsets"],shape=spec["shape"],meta_sha=sha(meta)))
        self.device_data=None
        free,_=torch.cuda.mem_get_info()
        if free>self.hidden.nbytes+2_800_000_000:
            shape=(self.hidden.shape[0]+1,self.hidden.shape[1])
            self.device_data=torch.empty(shape,device="cuda",dtype=torch.float16)
            for i in range(0,len(self.hidden),4096):
                e=min(i+4096,len(self.hidden))
                self.device_data[i:e].copy_(torch.from_numpy(np.array(self.hidden[i:e],copy=True)))
            self.device_data[-1].zero_()
        print("INPUT_READY",self.group_dir,tuple(self.hidden.shape),"GPU_CACHE" if self.device_data is not None else "CPU_CACHE",flush=True)
    def __len__(self):return len(self.lengths)
    def sequence(self,row):return np.asarray(self.hidden[self.offsets[row]:self.offsets[row+1]])


def adapter(model,gate):
    small=model=="QM1.5";d=MODELS[model]
    engine=train if small else train_7b
    data=pair_dataset if small else pair_dataset_7b
    scorer=score if small else score_7b
    native_collate=data.collate_candidates
    # The legacy 7B runner is dimension-generic with one declared width.
    data.HIDDEN_SIZE=d
    if not small:engine.HIDDEN_SIZE_7B=d
    engine.BACKBONE_NAME=NAMES[model]
    scorer.BACKBONE=NAMES[model]
    def factory(method,**kwargs):
        check(method==METHOD,"only the registered SWIFT arm")
        return heads.create_head("swift_l21",d=d)
    engine.create_head=scorer.create_head=factory
    opened={}
    def open_cache(path):
        path=Path(path);tag=model+"/"+path.name
        if tag not in opened:opened[tag]=Cache(path,gate["specs"][tag])
        return opened[tag]
    def pack(cache,rows,support=None):
        if cache.device_data is None:return native_collate(cache,rows,support)
        check(support is None,"SWIFT has no transition-support mask")
        idx=np.asarray(rows,dtype=np.int64);length=cache.lengths[idx]
        col=np.arange(int(length.max()))[None,:]
        mask=col<length[:,None]
        source=np.where(mask,cache.offsets[idx,None]+col,len(cache.hidden))
        h=cache.device_data.index_select(0,torch.from_numpy(source.ravel()).cuda()).view(len(idx),col.size,d).float()
        return h,torch.from_numpy(mask).cuda(),None
    def compare(cache,name):
        panels=[[int(np.argmin(cache.lengths)),0,int(np.argmax(cache.lengths)),0],
                np.random.default_rng(81733).choice(len(cache),64,replace=False).tolist()]
        for p in panels:
            old,m1,s1=native_collate(cache,p,None);new,m2,s2=pack(cache,p,None)
            check(torch.equal(old.view(torch.int32),new.cpu().view(torch.int32)) and torch.equal(m1,m2.cpu()) and s1 is s2 is None,"padding bytes disagree "+name)
        save(ROOT/"packing"/model/(name+".json"),{"status":"BITWISE_PASS","source":"native collate_candidates FP32+bool",
             "panels":panels,"width":d,"device":str(torch.cuda.get_device_name()),"response_rows":len(cache.hidden)})
    def release():
        opened.clear();gc.collect();torch.cuda.empty_cache()
    engine.HiddenCacheDataset=scorer.HiddenCacheDataset=open_cache
    engine.collate_candidates=scorer.collate_candidates=pack
    return engine,scorer,open_cache,compare,release


def groupdir(m,ds,split):return ROOT/"inputs"/m/(ds+"_"+split)
def sandbox(m):return ROOT/"native_runs"/m
def native_path(m,ds,seed):
    legacy_ns="qwen25math_1p5b" if m=="QM1.5" else "qwen25math_7b"
    return sandbox(m)/"checkpoints"/legacy_ns/ds/METHOD/("seed_"+str(seed))
def public_ck(m,ds,seed):return ROOT/"checkpoints"/m/ds/("seed_"+str(seed)+".pt")
def outscore(m,ds,seed):return ROOT/"scores"/m/ds/("seed_"+str(seed)+".jsonl")
def selected(m,ds,seed):
    p=native_path(m,ds,seed);r=read(p/"run_result.json")
    check(r["status"]=="PASS" and r["trainable_parameters"]==2*MODELS[m]+2 and
          r["best_checkpoint_sha256"]==sha(p/"best.pt") and r["protocol_sha256"]==sha(ROOT/"PROTOCOL.json"),"selected checkpoint identity")
    ck=torch.load(p/"best.pt",map_location="cpu",weights_only=False)
    check((ck["backbone"],ck["family"],ck["seed"],ck["method"],ck["hidden_size"])==(NAMES[m],ds,seed,METHOD,MODELS[m]),"recorded head identity")
    history=read_history(Path(r["log_path"]))
    check(max(history,key=lambda e:e["val_pair_macro"])["epoch"]==r["best_epoch"]==ck["epoch"],"earliest DEV optimum")
    dest=public_ck(m,ds,seed);dest.parent.mkdir(parents=True,exist_ok=True)
    if not dest.exists():os.link(p/"best.pt",dest)
    check(sha(dest)==r["best_checkpoint_sha256"],"published head digest")
    return {"model":m,"domain":ds,"seed":seed,"epoch":r["best_epoch"],"dev_pair":r["best_val_pair_macro"],
            "epochs_trained":len(history),"parameters":r["trainable_parameters"],"wall_seconds":r["wall_seconds"],
            "file":str(dest.relative_to(ROOT)),"sha256":r["best_checkpoint_sha256"],"native":str((p/"best.pt").resolve()),
            "history":r["log_path"],"native_result":str(p/"run_result.json")}
def read_history(path):
    import json
    return [json.loads(s) for s in path.read_text().splitlines() if s.strip()]
def fit(m,gate):
    engine,_,open_cache,compare,release=adapter(m,gate)
    for ds in ("gsm8k","math"):
        fm=engine.TrainingFamily(ds,groupdir(m,ds,"train"),groupdir(m,ds,"val"))
        if not all((native_path(m,ds,s)/"run_result.json").exists() for s in SEEDS):
            for split,path in (("train",fm.train_cache),("val",fm.val_cache)):
                compare(open_cache(path),ds+"_"+split)
        for seed in SEEDS:
            print("FIT_CELL",m,ds,seed,flush=True)
            engine.run_controlled_training(project_root=sandbox(m),family=fm,method=METHOD,seed=seed,protocol_path=ROOT/"PROTOCOL.json")
            row=selected(m,ds,seed)
            save(ROOT/"selected"/m/ds/(str(seed)+".json"),row)
            print("SELECTED",m,ds,seed,row["epoch"],row["wall_seconds"],flush=True)
        release()


def lock_training(gate):
    cells=[selected(m,d,s) for m in MODELS for d in ("gsm8k","math") for s in SEEDS]
    check(len(cells)==18 and len({r["file"] for r in cells})==18,"exact selected head count")
    save(ROOT/"TRAINING_LOCK.json",{"status":"PASS","cells":cells,"protocol_sha":gate["protocol_sha"]})
def predict(m,gate):
    lock=read(ROOT/"TRAINING_LOCK.json");check(len(lock["cells"])==18,"all DEV selections locked before scoring")
    _,scorer,open_cache,compare,release=adapter(m,gate)
    scorer.PROJECT_ROOT=sandbox(m);scorer.METHODS=(METHOD,);scorer.SEEDS=SEEDS
    scorer.layer_cache=lambda dataset:groupdir(m,dataset,"test")
    scorer.score_path=lambda dataset,method,seed:outscore(m,dataset,seed)
    frozen={"artifact_hashes":{v["native"]:v["sha256"] for v in lock["cells"] if v["model"]==m},
            "code_commit":"archived-source-sha256","code_release":"TAI-SWIFT-L28-FULL-01","code_bundle_sha256":sha(ROOT/"RUNTIME_LOCK.json"),
            "protocol_sha256":gate["protocol_sha"],"training_manifest_sha256":sha(ROOT/"TRAINING_LOCK.json")}
    batch=read(ROOT/"SCORE_BATCH_LOCK.json")["batches"][m]
    for ds in ("gsm8k","svamp","math"):
        p=groupdir(m,ds,"test");compare(open_cache(p),ds+"_test")
        route=scorer.score_trainable_route(dataset=ds,family="math" if ds=="math" else "gsm8k",zero_shot=ds=="svamp",frozen=frozen,batch_size=batch)
        check(len(route)==3 and all(r["status"]=="PASS" for r in route),"three score streams")
        release();print("TARGET_SEALED",m,ds,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("action",choices=("fit","lock","score"));parser.add_argument("model",choices=MODELS,nargs="?")
    args=parser.parse_args()
    gate=read(ROOT/"PREFLIGHT.json");check(gate["status"]=="PASS" and gate["protocol_sha"]==sha(ROOT/"PROTOCOL.json"),"input gate")
    for p,h in gate["source_hashes"].items():check(sha(p)==h,"legacy source changed: "+p)
    runtime_file=ROOT/"RUNTIME_LOCK.json"
    if runtime_file.exists():check(read(runtime_file)["trainer_sha"]==sha(__file__),"run source identity")
    else:raise RuntimeError("runtime lock missing")
    if args.action=="fit":fit(args.model,gate)
    elif args.action=="score":predict(args.model,gate)
    else:lock_training(gate)
