"""Bind 21 pre-norm response caches to the original SWIFT subjects and R9."""
import hashlib
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parent
EX=ROOT.parent
LEGACY=Path("/root/autodl-tmp/SGLDSV_REDO")
P2=EX/"TAI-SPARSE-VERIFIER-PILOT-02"
SM=EX/"TPAMI3-SMALL-SCALE-AND-RM-01"
LM=EX/"TPAMI3-LM3-MATH-C1-NATIVE-01"
X=EX/"TPAMI3-CROSSBACKBONE-RESTORE-C1-18H-01"
sys.path.insert(0,str(LEGACY))
MODELS={"QM7":3584,"LM3":3072,"QM1.5":1536}
SEEDS=(42,123,456)
POOLS={"gsm8k":("QM7_GSM","test"),"svamp":("QM7_GSM","svamp"),"math":("QM7_MATH","math")}
def read(path):return json.loads(Path(path).read_text())
def sha(path):
    with Path(path).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def save(p,data):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_name("."+p.name+"."+str(os.getpid()));t.write_text(json.dumps(data,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+"\n");os.replace(t,p)
def sized(path):
    s=Path(path).stat();return [s.st_size,s.st_mtime_ns]
def offset(path):
    x=np.load(path,allow_pickle=False)
    if hasattr(x,"files"):
        with x as z:return np.asarray(z["roff" if "roff" in z else "response_offsets"],dtype=np.int64)
    return np.asarray(x,dtype=np.int64)
def check(a,msg):
    if not a:raise ValueError(msg)
def fref(o):
    return {"path":str(o["path"]),"sha256":o["sha256"]}

def main():
    qm=read(P2/"ASSETS_VERIFIED.json");small=read(SM/"INPUT_IDENTITY_LOCK.json");xt=read(X/"INPUT_IDENTITY_LOCK.json")
    llama=read(LM/"INPUT_IDENTITY_LOCK.json");sr=read(SM/"TARGET_CACHE_RECEIPT.json")["pools"]
    lmr=read(LM/"TARGET_CACHE_RECEIPT.json")["layers"]["28"];xr=read(X/"R1_CACHE_MANIFEST.json")["cells"]
    locks=[P2/"ASSETS_VERIFIED.json",SM/"INPUT_IDENTITY_LOCK.json",X/"INPUT_IDENTITY_LOCK.json",LM/"INPUT_IDENTITY_LOCK.json",
           SM/"TARGET_CACHE_RECEIPT.json",LM/"TARGET_CACHE_RECEIPT.json",X/"R1_CACHE_MANIFEST.json",LEGACY/"configs/protocol_frozen.json"]
    frozen=LEGACY/"analysis/frozen_subsets.json";fl=LEGACY/"manifests/frozen_subsets.lock.json"
    expected=read(fl)["sha256"];check(sha(frozen)==expected=="be1240890b16be0be7d7ef64d6bb7036e54d5fa5a22e0e34aaa030daf17a62b8","signed R9 plan")
    groups=read(frozen)["datasets"];locks.append(fl)
    models={"QM7":qm["models"]["QM7"],"LM3":xt["models"]["LM"]["model"],"QM1.5":small["model"]}
    for m,k in (("QM7","block"),("LM3","layer"),("QM1.5","readout_block")):
        check(models[m][k]==28 and models[m]["hook"]==27,"actual extraction block "+m)
    check(models["LM3"]["before_final_norm"] and models["QM1.5"]["pre_final_norm"],"pre-final normalization")
    def refs(c,is_qm):
        def get(k):
            v=c[k]
            return {"path":v,"sha256":qm["files"][v]} if is_qm else fref(v)
        return {"raw":get("values"),"offsets":get("offsets"),"shape":c["shape"]}
    legacy_names=["train.py","train_7b.py","heads.py","pair_dataset.py","pair_dataset_7b.py","evaluate.py",
                  "evaluate_7b.py","score.py","score_7b.py","wo03_config.py","wo06_config.py"]
    code={str(LEGACY/"vfrm"/n):sha(LEGACY/"vfrm"/n) for n in legacy_names}
    for n in ("05_train_swift_l21.py","15_train_main_7b.py","07_score_all.py","17_score_7b.py","08_evaluate_all.py","18_evaluate_7b.py"):
        code[str(LEGACY/"scripts"/n)]=sha(LEGACY/"scripts"/n)
    specs={}; verified_pairs={}; r9={}; checked_small={};meta_cache={}
    from vfrm.pair_dataset import build_problem_pairs
    def verify_small(f,h):
        key=str(f)
        if key not in checked_small:checked_small[key]=sha(f)
        check(checked_small[key]==h,"small asset "+key)
    for model,d in MODELS.items():
        for ds,split in [(u,v) for u in ("gsm8k","math") for v in ("train","val")]+[(u,"test") for u in POOLS]:
            name=model+"/"+ds+"_"+split
            case,pool=POOLS[ds];card=qm["cases"][case];training=split!="test"
            bfile=card["binding"] if training else card["pools"][pool]["binding"]
            verify_small(bfile,qm["files"][bfile])
            if model=="QM7": o=card["splits"][split] if training else card["pools"][pool]
            elif model=="QM1.5":o=small["training"][ds]["train_dev"][split] if training else sr[pool]
            elif training:o=xt["models"]["LM"]["train_dev"][split] if ds=="gsm8k" else llama["training"]["train_dev"][split]
            else:o=lmr if ds=="math" else xr["LM/"+pool]
            z=refs(o,model=="QM7");raw=z["raw"]["path"];offs=z["offsets"]["path"]
            verify_small(offs,z["offsets"]["sha256"]);off=offset(offs);lengths=np.diff(off)
            check(z["shape"]==[int(off[-1]),d] and off[0]==0 and np.all(lengths>0) and
                  Path(raw).stat().st_size==int(off[-1])*d*2,"shape/width/end offsets "+name)
            mmap=np.memmap(raw,dtype="<f2",mode="r",shape=tuple(z["shape"]))
            check(np.isfinite(mmap[[0,len(mmap)//2,-1]]).all(),"nonfinite sample "+name)
            legacy_model="qwen25math_1p5b" if model=="QM1.5" else "qwen25math_7b"
            meta=LEGACY/"caches"/legacy_model/(ds+"_"+split)/"candidate_meta.jsonl"
            if str(meta) not in meta_cache:meta_cache[str(meta)]=[json.loads(line) for line in meta.open() if line.strip()]
            md=meta_cache[str(meta)]
            with np.load(bfile,allow_pickle=False) as b:
                if training:
                    q,c,y=(b[split+"_"+k] for k in ("problem_id","candidate_index","label"))
                else:
                    q=b["problem_id"];c=b["candidate_id" if "candidate_id" in b else "candidate_index"];y=b["labels"]
                keys=[(str(a),int(i),int(v)) for a,i,v in zip(q,c,y,strict=True)]
                check(keys==[(str(r["problem_id"]),int(r["candidate_index"]),int(r["label"])) for r in md] and
                      len(keys)==len(set(k[:2] for k in keys))==len(lengths),"L21 vs native candidate ID/label/order "+name)
                if model!="LM3":check(np.array_equal(lengths,[r["response_tokens"] for r in md]),"token length "+name)
                if not training and ds not in r9:
                    table={str(r["problem_id"]):r["subsets"]["8"] for r in groups[ds]["problems"]};n=0;mini=8
                    for question,rr in zip(b["questions"],b["plan"],strict=True):
                        native=table[str(question)];check(len(native)==len(rr)==50,"R9 repeat count")
                        for a,hist in zip(rr,native,strict=True):
                            ix=a[a>=0];check(c[ix].astype(int).tolist()==hist and (q[ix].astype(str)==str(question)).all(),"R9 subject and member order");n+=1;mini=min(mini,len(ix))
                    check(n=={"gsm8k":57100,"svamp":44150,"math":17000}[ds],"R9 group count");r9[ds]={"groups":n,"minimum":mini,"questions":len(table)}
            z.update({"legacy_meta":str(meta),"meta_sha":sha(meta),"binding":bfile,"binding_sha":qm["files"][bfile],
                      "candidates":len(lengths),"stat":sized(raw),"layer":28,"hook":27,"pre_final_norm":True,"dtype":"float16"})
            specs[name]=z
            if training and name not in verified_pairs:
                sets={}
                for seed in SEEDS:
                    rec=LEGACY/"checkpoints"/legacy_model/ds/"swift_l21"/("seed_"+str(seed))/"run_result.json"
                    run=read(rec);arr,stats=build_problem_pairs(md,seed=seed)
                    check(run["status"]=="PASS" and run["train_pairs" if split=="train" else "validation_pairs"]==stats,"legacy pairing "+name)
                    coords=np.asarray([(p.positive_row,p.negative_row) for p in arr],dtype="<i8")
                    sets[str(seed)]={"pairs":len(arr),"sha":hashlib.sha256(coords.tobytes()).hexdigest(),"old_run_sha":sha(rec)}
                verified_pairs[name]=sets
            print("IDENTITY_OK",name,z["shape"],len(lengths),flush=True)
    check(len(specs)==21 and sum(r["groups"] for r in r9.values())==118250,"roster")
    def digest(item):
        name,z=item;f=z["raw"]["path"];check(sha(f)==z["raw"]["sha256"] and sized(f)==z["stat"],"raw SHA-256 "+name+" "+f)
        print("SHA_OK",name,flush=True)
    with ThreadPoolExecutor(3) as w:list(w.map(digest,specs.items()))
    protocol={"task":"TAI-SWIFT-L28-FULL-01","sources":code,"legacy_protocol":str(LEGACY/"configs/protocol_frozen.json"),
              "legacy_protocol_sha256":sha(LEGACY/"configs/protocol_frozen.json"),"seeds":list(SEEDS),"models":MODELS,
              "method":"swift_l28","head":"SWIFTL21Head","view":"Full","run_quota":18,"streams":27,
              "positives":"higher score wins strictly","pair_cap_per_question":256,"batch_pairs":32,
              "adamw":{"lr":.001,"weight_decay":.0001},"loss":"mean softplus(-(s_pos-s_neg))","gradient_clip":1.,
              "max_epochs":5,"patience":2,"selection":"strict improvement in DEV Pair-Macro, earliest on tie",
              "inference":"native target-score batch from historical scoring entry point","r9_sha256":expected}
    save(ROOT/"PROTOCOL.json",protocol)
    save(ROOT/"PREFLIGHT.json",{"status":"PASS","specs":specs,"source_hashes":code,"locks":{str(f):sha(f) for f in locks},
        "models":{m:{"d":MODELS[m],"block":28,"hook":27,"revision":v["revision"]} for m,v in models.items()},
        "pairs":verified_pairs,"r9":r9,"r9_path":str(frozen),"r9_sha":expected,"protocol_sha":sha(ROOT/"PROTOCOL.json")})
    print("PREFLIGHT_PASS",len(specs),flush=True)

if __name__=="__main__":main()
