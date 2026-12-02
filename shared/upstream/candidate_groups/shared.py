"""Read-only historical inputs and isolated G0 artifact writes."""
import csv, hashlib, json, os
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
EX=ROOT.parent
OLD=EX/"P4-MECH-08"
FDR=EX/"P4-FDR-01"
BASE=Path("/root/autodl-tmp/SGLDSV_REDO")
DATA=Path("/root/autodl-tmp/SGLDSV_DATA")
RONE=EX.parent
SEEDS=(42,123,456)
SPLITS={"gsm8k_train":"gsm8k","gsm8k_val":"gsm8k","math_train":"math","math_val":"math","GSM8K_FIXED":"gsm8k","SVAMP_OOD":"gsm8k","MATH_FIXED":"math"}
POOLS={"GSM8K_FIXED":"gsm8k","SVAMP_OOD":"svamp","MATH_FIXED":"math"}
COUNTS={"gsm8k_train":(1701,26967),"gsm8k_val":(189,2988),"math_train":(1418,18133),"math_val":(158,2046),"GSM8K_FIXED":(1142,17925),"SVAMP_OOD":(883,13941),"MATH_FIXED":(340,4174)}
ARMS={"R":4224,"Q":2144,"MS":6337,"SetMLP":6241}
RHO=("rho.0.weight","rho.0.bias","rho.2.weight","rho.2.bias")
def check(ok,msg):
    if not ok: raise RuntimeError(msg)
def sha(f):
    with Path(f).open("rb") as s:return hashlib.file_digest(s,"sha256").hexdigest()
def ah(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def key(*v):return hashlib.sha256("|".join(map(str,v)).encode("utf8")).digest()
def th(s):return hashlib.sha256(s.encode("utf8")).hexdigest()
def load(f):return json.loads(Path(f).read_text())
def out(n):
    p=(ROOT/n).resolve();check(p.is_relative_to(ROOT),"external write");p.parent.mkdir(parents=True,exist_ok=True);return p
def save(n,d):
    p=out(n);tmp=p.with_suffix(p.suffix+".partial")
    tmp.write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+"\n");tmp.replace(p);return p
def array(n,**items):
    p=out(n);temp=p.with_suffix(".partial.npz");np.savez_compressed(temp,**items);temp.replace(p);return p
def table(n,rows):
    p=out(n)
    with p.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),lineterminator="\n")
        w.writeheader();w.writerows(rows)
    return p
def csvrows(p):
    with Path(p).open(newline="") as s:return list(csv.DictReader(s))
def ref(f):
    p=Path(f);return {"path":str(p),"bytes":p.stat().st_size,"sha256":sha(p)}
def pin(r):
    p=Path(r["path"]);check(p.is_file() and sha(p)==r["sha256"],"source SHA "+str(p));return p
def locked():
    d=load(ROOT/"PRELOCK.json")
    for f,h in load(ROOT/"CODE_LOCK.json").items():check(sha(ROOT/f)==h,"code/protocol "+f)
    check(d["scope"]=="G0_ONLY" and d["optim_steps"]==0,"scope")
    return d
def read_cols(npz,keys):
    with np.load(npz,allow_pickle=False) as f:return {n:f[n] for n in keys}
def parent_sources():return load(OLD/"ASSET_LOCK.json"),{r["split"]:r["summary"] for r in load(OLD/"K0_SCAN_SEAL.json")["splits"]}
def raw_features(src,seed):
    with np.load(src,allow_pickle=False) as f:m,s=(f[f"LEARNED/{seed}/{k}"] for k in ("M","S"))
    check(m.shape==s.shape and m.shape[1]==32 and m.dtype==s.dtype==np.float64 and np.isfinite(m).all() and np.isfinite(s).all() and (m>=0).all() and (s>=0).all(),"sealed positive 32+32")
    return np.column_stack((m,s))
def setup_torch():
    import torch
    check(os.environ.get("CUDA_VISIBLE_DEVICES")=="-1","CPU only");torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest");torch.use_deterministic_algorithms(True)
