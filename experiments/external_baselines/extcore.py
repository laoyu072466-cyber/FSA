"""P4-EXT-01: read-only numerical evaluation of archived outputs."""
import csv,gzip,hashlib,json,math,os,random,time
from pathlib import Path
from collections import Counter,defaultdict
from functools import lru_cache
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
P=Path(__file__).resolve().parent
EX=P.parent
R1=EX.parent
OLD=R1.parent/'SGLDSV_REDO'
POOLS=('GSM8K_FIXED','SVAMP_OOD','MATH_FIXED')
SHORT=dict(zip(POOLS,['test','svamp','math']))
DATA=dict(zip(POOLS,['gsm8k','svamp','math']))
BPOOL=dict(zip(POOLS,['gsm8k_test','svamp','math_test']))
SEEDS=('42','123','456')
BOOTS=dict(zip(POOLS,[102025,202025,302025]))
SIZES=dict(zip(POOLS,[(1142,17925,916),(883,13941,744),(340,4174,16)]))
NA='NA'
def check(ok,why):
    if not ok:raise ValueError(str(why))
def now():return datetime.now(ZoneInfo('Asia/Taipei')).isoformat(timespec='seconds')
def log(*args):print(now(),*args,flush=True)
def J(p):return json.loads(Path(p).read_text())
@lru_cache(None)
def digest(f):
    with Path(f).open('rb') as t:return hashlib.file_digest(t,'sha256').hexdigest()
def hasharr(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def ref(f):
    f=Path(f);return dict(path=str(f),sha256=digest(f),bytes=f.stat().st_size)
def pin(r):
    f=Path(r['path']);check(digest(f)==r['sha256'],f'SHA {f}');return f
def dest(n):
    q=P/n;q.parent.mkdir(parents=True,exist_ok=True);return q
def save(n,x):dest(n).write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def csvrows(p):
    with (gzip.open(p,'rt') if str(p).endswith('.gz') else Path(p).open()) as f:return list(csv.DictReader(f))
def table(n,r):
    if not r:return
    with dest(n).open('w',newline='') as f:
        w=csv.DictWriter(f,list(dict.fromkeys(k for row in r for k in row)),lineterminator='\n');w.writeheader();w.writerows(r)
def pack(filename,/,**cols):np.savez_compressed(dest(filename),**cols)
def arr(p,*keys):
    with np.load(p,allow_pickle=False) as f:return {k:f[k] for k in (keys or f.files)}
def parent(pool):return EX/('P4-FSA-02' if pool=='MATH_FIXED' else 'P4-FSA-01')
def one(pattern):
    v=list(EX.glob(pattern));check(len(v)==1,pattern);return v[0]
def splitrows(q,names,c):
    by=defaultdict(list)
    for i,k in enumerate(q):by[str(k)].append(i)
    return [np.array(sorted(by[str(k)],key=lambda i:c[i]),dtype='i4') for k in names]
def regenerate(names,rows):
    g=np.full((len(names),50,8),-1,dtype='i4')
    for i,(k,raw) in enumerate(zip(names,rows)):
        r=raw.tolist();n=min(8,len(r));rng=random.Random(2024+int(k)*1000003+8*1009)
        g[i,:,:n]=[rng.sample(r,n) for _ in range(50)]
    return g
def eq(x,y,n):check(np.array_equal(x,y),n)
@lru_cache(None)
def historical_hashes(project):
    loc=Path(project);result={}
    for name in ['SHA256SUMS.txt','TASK52_RELEASE_SHA256.txt','SHA256SUMS','RELEASE_SHA256.txt']:
        f=loc/name
        if not f.is_file():continue
        for line in f.read_text(errors='replace').splitlines():
            x=line.strip().split(maxsplit=1)
            if len(x)==2 and len(x[0])==64:
                p=Path(x[1].lstrip('*'));p=p if p.is_absolute() else loc/p;result[str(p)]=x[0]
    return result
def verify_historical(f,project):
    h=historical_hashes(str(project)).get(str(f))
    if h:check(h==digest(f),'original archive mismatch '+str(f))
    return h
def append_slices(rows,values,keymap):
    for i,key in enumerate(keymap):rows[key]=values[i]
def metrics_primary(z,y,g,rows):
    valid=g>=0;ix=np.maximum(g,0);values=np.where(valid,z[ix],-np.inf);top=valid&(values==values.max(-1,keepdims=True));best=((top&y[ix]).sum(-1)/top.sum(-1)).mean(-1)
    pair=[]
    for r in rows:
        yp=y[r];a=z[r];pp=a[yp];nn=a[~yp]
        pair.append((pp[:,None]>nn).mean() if len(pp) and len(nn) else np.nan)
    pp=z[y];nn=np.sort(z[~y]);auc=(np.searchsorted(nn,pp,'left')+np.searchsorted(nn,pp,'right')).mean()/(2*len(nn))
    return best,np.array(pair),float(auc)
