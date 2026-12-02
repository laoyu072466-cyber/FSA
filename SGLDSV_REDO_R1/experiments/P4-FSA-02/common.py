"""P4-FSA v62: scoped paths and frozen CPU inputs."""
import csv,hashlib,json,os,sys,time,math,shutil
from collections import defaultdict
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
import torch
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parent
EX=ROOT.parent
P08=EX/'P4-MECH-08';FDR=EX/'P4-FDR-01';SCCR=EX/'P4-SCCR-01'
SEEDS=(42,123,456);ARMS=('P','T','L','MC','FSA');SPLITS=('math_train','math_val','MATH_FIXED');POOLS=SPLITS[2:]
COUNTS=dict(zip(SPLITS,[(1418,18133),(158,2046),(340,4174)]))
RHO=('rho.0.weight','rho.0.bias','rho.2.weight','rho.2.bias')
KSET=('1','2','4','8','All','16')
FIELDS=('Best','Oracle','Loss','Mixed','AllCorrect','AllWrong','BestMixed')
def check(b,msg):
    if not b:raise RuntimeError(msg)
def clock():return datetime.now(ZoneInfo('Asia/Taipei')).isoformat(timespec='seconds')
def log(*args):print(clock(),*args,flush=True)
def js(p):return json.loads(Path(p).read_text())
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def ah(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def ref(p):
    p=Path(p);return dict(path=str(p),bytes=p.stat().st_size,sha256=sha(p))
def pin(r):
    p=Path(r['path']);check(p.stat().st_size==r['bytes'] and sha(p)==r['sha256'],'SHA '+str(p));return p
def path(n):
    p=(ROOT/n).resolve();check(p.is_relative_to(ROOT),'project path');p.parent.mkdir(parents=True,exist_ok=True);return p
def save(n,d):
    out=path(n);t=out.with_suffix(out.suffix+'.part');t.write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+'\n');t.replace(out);return out
def pack(n,**d):
    out=path(n);t=out.with_suffix('.partial.npz');np.savez_compressed(t,**d);t.replace(out);return out
def table(n,rows):
    if not rows:return
    out=path(n);t=out.with_suffix('.partial.csv')
    with t.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),lineterminator='\n');w.writeheader();w.writerows(rows)
    t.replace(out);return out
def readrows(p):
    with Path(p).open() as f:return list(csv.DictReader(f))
def readz(p,*keys):
    with np.load(p,allow_pickle=False) as f:return {k:f[k] for k in (keys or f.files)}
def setup():
    check(os.environ.get('CUDA_VISIBLE_DEVICES')=='-1','CPU only');torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);torch.set_float32_matmul_precision('highest')
def tnp(x):return x.detach().cpu().numpy()
def assets():return js(ROOT/'ASSETS.json')
class Data:
    def __init__(self,split,labels=False):
        check(split in SPLITS,'split scope')
        if labels and split in POOLS:check((ROOT/'PREDICTIONS_SEALED.json').is_file(),'seal all scores before TEST labels')
        self.split=split;rec=assets()['splits'][split];x=readz(rec['group']['path'],'questions','candidate_question','candidate_index')
        self.q=x['candidate_question'].astype(str);self.cid=x['candidate_index'];self.names=x['questions'].astype(str)
        lookup=defaultdict(list)
        for i,q in enumerate(self.q):lookup[q].append(i)
        rows=[np.asarray(sorted(lookup[q],key=lambda j:self.cid[j]),np.int64) for q in self.names];self.n=np.asarray(list(map(len,rows)))
        self.full=np.full((len(rows),int(self.n.max())),-1,np.int64)
        for i,r in enumerate(rows):self.full[i,:len(r)]=r
        self.rows=rows;self.valid=self.full>=0
        self.y=readz(rec['binding']['path'],'labels')['labels'].astype(bool) if labels else None
        self.g=readz(rec['binding']['path'],'plan')['plan'] if split!=SPLITS[0] else None
def raw64(split,s):
    src=assets()['splits'][split]['summary']['path'];cols=readz(src,f'LEARNED/{s}/M',f'LEARNED/{s}/S')
    return np.column_stack(tuple(cols.values()))
def X(split,s):
    raw=raw64(split,s);cal=readz(ROOT/f'NORMS/{s}.npz');x=np.ascontiguousarray((raw-cal['mean'])/cal['denom'],dtype=np.float32);check(np.isfinite(x).all(),'finite normalized input');return x
def init(s):
    r=assets()['fronts'][str(s)]['rho0'];return {k:torch.nn.Parameter(torch.from_numpy(v.copy())) for k,v in readz(pin(r),*RHO).items()}
def head(x,p):return F.linear(F.relu(F.linear(x,p[RHO[0]],p[RHO[1]])),p[RHO[2]],p[RHO[3]]).flatten()
def score(x,p):
    with torch.inference_mode():return tnp(head(torch.from_numpy(x),p)).copy()
def fromfile(f):return {k:torch.from_numpy(a) for k,a in readz(f,*RHO).items()}
def phash(p):return {k:ah(tnp(v)) for k,v in p.items()}
def common_best(score,y,g):
    valid=g>=0; rows=np.maximum(g,0); v=np.where(valid,score[rows],-np.inf)
    sel=valid & (v==v.max(-1,keepdims=True)); den=sel.sum(-1)
    check((den>0).all() and (840%den==0).all(),'R9 tie denominator')
    return ((sel & y[rows]).sum(-1)*(840//den)).astype(np.int64)
def B(n,k):return math.comb(int(n),int(k)) if 0<=k<=n else 0
def manifests():
    return js(P08/'ASSET_LOCK.json'),js(SCCR/'GROUP_MANIFEST.json'),js(FDR/'F0_GATE.json')
def seal_names(n,files):return save(n,{k:sha(ROOT/k) for k in files})
def verify_lock(n):
    for k,h in js(ROOT/n).items():check(sha(ROOT/k)==h,'code '+k)
