"""Read-only frozen assets, fixed-head scoring and finite-candidate arithmetic."""
import csv,hashlib,json,math,os,platform,random,sys,time
from collections import Counter,defaultdict
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from zoneinfo import ZoneInfo
import numpy as np
R=Path(__file__).resolve().parent;EX=R.parent;P08=EX/'P4-MECH-08';C=EX/'P4-MECH-08-C'
POOLS=('GSM8K_FIXED','SVAMP_OOD','MATH_FIXED');SEEDS=(42,123,456);HEADS=('P','FSA')
SIZE=dict(zip(('gsm8k_train','gsm8k_val',*POOLS[:2],'math_train','math_val',POOLS[2]),[(1701,26967),(189,2988),(1142,17925),(883,13941),(1418,18133),(158,2046),(340,4174)]))
BOOT=dict(zip(POOLS,[102025,202025,302025]));RHO=('rho.0.weight','rho.0.bias','rho.2.weight','rho.2.bias')
KS=('1','2','4','8','All','16');REV='b101308fe89651ea5ce025f25317fea6fc07e96e'
def ck(flag,reason):
    if not flag:raise ValueError(str(reason))
def eq(a,b,name):ck(np.array_equal(a,b),name)
def near(a,b,name,atol=1e-10,rtol=1e-10):
    a=np.asarray(a);b=np.asarray(b);er=np.abs(a-b)
    ck(np.all(er<=atol+rtol*np.maximum(np.abs(a),np.abs(b))),(name,float(er.max())))
    return float(er.max(initial=0))
def ts():return datetime.now(ZoneInfo('Asia/Taipei')).isoformat(timespec='seconds')
def log(*a):print(ts(),*a,flush=True)
def dest(n):
    f=R/n;f.parent.mkdir(parents=True,exist_ok=True);return f
def J(f):return json.loads(Path(f).read_text())
def builtin(x):
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,np.ndarray):return x.tolist()
    raise TypeError(type(x))
def save(n,v):
    f=dest(n);t=f.with_suffix('.partial.json');t.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False,default=builtin)+'\n');t.replace(f);return f
def pack(name,/,**x):
    out=dest(name);tmp=out.with_suffix('.partial.npz');np.savez_compressed(tmp,**x);tmp.replace(out);return out
def table(name,rows):
    ck(bool(rows),name);f=dest(name)
    with f.open('w',newline='') as t:
        w=csv.DictWriter(t,list(dict.fromkeys(k for r in rows for k in r)),lineterminator='\n');w.writeheader();w.writerows(rows)
def readcsv(f):
    with Path(f).open() as t:return list(csv.DictReader(t))
@lru_cache(None)
def sha(f):
    with Path(f).open('rb') as t:return hashlib.file_digest(t,'sha256').hexdigest()
def ah(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def ref(f):
    f=Path(f);return dict(path=str(f),sha256=sha(f),bytes=f.stat().st_size)
def pin(r):
    f=Path(r['path']);ck(f.stat().st_size==r['bytes'] and sha(f)==r['sha256'],'original hash '+str(f));return f
def npz(f,*keys):
    with np.load(f,allow_pickle=False) as z:return {k:z[k] for k in (keys or z.files)}
def dom(p):return 'math' if p.startswith(('MATH','math')) else 'gsm8k'
def par(p):return EX/('P4-FSA-02' if dom(p)=='math' else 'P4-FSA-01')
@lru_cache(None)
def parents(p):return J(par(p)/'ASSETS.json')
def data(p):
    rec=parents(p)['splits'][p];b=npz(rec['binding']['path']);g=npz(rec['group']['path']);names=g['questions'].astype(str);q=b['problem_id'].astype(str);cid=b['candidate_index'];ix=defaultdict(list)
    for j,k in enumerate(q):ix[k].append(j)
    rows=[np.array(sorted(ix[k],key=lambda j:cid[j]),dtype='i4') for k in names];n=np.array([len(v) for v in rows]);full=np.full((len(rows),1,max(n)),-1,dtype='i4')
    for i,r in enumerate(rows):full[i,0,:len(r)]=r
    return dict(rows=rows,n=n,full=full,groups=b.get('plan'),q=q,cid=cid,names=names,y=b['labels'].astype(bool),offsets=b['offsets'])
def fields(p,s,*names):
    pref=f'LEARNED/{s}/';q=npz(parents(p)['splits'][p]['summary']['path'],*[pref+k for k in names]);return [q[pref+k] for k in names]
def inp(p,s):
    mu,sd,pr,vp=fields(p,s,'M','S','p','v_plus');s0=npz(C/f'FEATURES/{p}.npz',f'LEARNED/{s}/S0')[f'LEARNED/{s}/S0'];cal=npz(par(p)/f'NORMS/{s}.npz');c=cal['denom'];m=cal['mean']
    f=(np.column_stack((mu,sd))-m)/c;h=(np.column_stack((mu,s0))-m)/c
    return f,h,(sd-s0)/c[32:],pr*vp,c
def weights(p,s,h):return tuple(npz(par(p)/f'SELECTED/{s}_{h}.npz',*RHO).values())
def torchenv():
    import torch
    ck(os.getenv('CUDA_VISIBLE_DEVICES')=='-1','CPU isolation');torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);torch.set_float32_matmul_precision('highest')
def score32(x,w):
    import torch
    from torch.nn import functional as F
    v=[torch.from_numpy(np.ascontiguousarray(v)) for v in w]
    with torch.inference_mode():return F.linear(F.relu(F.linear(torch.from_numpy(np.ascontiguousarray(x,dtype='f4')),v[0],v[1])),v[2],v[3]).flatten().numpy().copy()
def linear64(x,w):
    W,b,a,d=w;return x.astype('d',copy=False)@W.astype('d').T+b.astype('d')
def score64(x,w):
    h=linear64(x,w);return (np.maximum(0,h)@w[2].astype('d').T+w[3].astype('d')).ravel()
def radius(q,w):
    W=w[0][:,32:].astype('d');a=w[2].ravel().astype('d')
    e1=np.linalg.norm(a)*np.linalg.norm(W,ord=2)*np.linalg.norm(q,axis=1);e2=np.abs(q@W.T)@np.abs(a)
    return np.minimum(e1,e2)
def path64(z,h,q,w):
    W=w[0].astype('d');a=w[2].ravel().astype('d');A=linear64(z,w);E=linear64(h,w);v=np.ones_like(A);v[(A<=0)&(E<=0)]=0;cross=(A>0)!=(E>0)
    frac=np.divide(A,A-E,out=np.zeros_like(A),where=cross)
    v[cross]=np.where(A>0,frac,1-frac)[cross];gg=(v*a)@W[:,32:];delta=score64(h,w)-score64(z,w);calc=-(gg*q).sum(1)
    er=near(delta,calc,'path integral');return delta,gg,er
def groupscore(z,y,g):
    ok=g>=0;idx=np.maximum(g,0);a=np.where(ok,z[idx],-np.inf);top=ok&(a==a.max(-1,keepdims=True));nt=top.sum(-1);t=(top&y[idx]).sum(-1);return t/nt,top,nt
def units(z,y,g):
    b,mask,nt=groupscore(z,y,g);return (np.rint(840*b).astype('i4'))
def sides(s,e,y):return s+np.where(y,-e,e),s+np.where(y,e,-e)
def topidx(names,v):
    # Ascending numeric original IDs break exact diagnostic ties without changing official winners.
    ids=np.array([int(z) for z in names]);return np.lexsort((ids,-v))[:math.ceil(len(ids)/5)]
def regen(names,rows):
    out=np.full((len(rows),50,8),-1,'i4')
    for i,(qn,r) in enumerate(zip(names,rows)):
        gen=random.Random(2024+1000003*int(qn)+8072);k=min(8,len(r));out[i,:,:k]=[gen.sample(r.tolist(),k) for _ in range(50)]
    return out
def area(scores,labels):
    pos=scores[labels];neg=np.sort(scores[~labels]);return (np.searchsorted(neg,pos,'left')+np.searchsorted(neg,pos,'right')).mean()/(2*len(neg))
def pairvec(z,y,rows):
    return np.array([(z[r][y[r]][:,None]>z[r][~y[r]]).mean() for r in rows])
def all_uniform(z,y,d,k):
    n=d['n'];ans=np.empty(len(n))
    for size in np.unique(n):
        use=np.where(n==size)[0];ids=d['full'][use,0,:size];v=z[ids];order=np.argsort(-v,axis=1,kind='stable');sv=np.take_along_axis(v,order,1);yy=np.take_along_axis(y[ids],order,1)
        start=np.ones_like(yy);end=np.ones_like(yy);start[:,1:]=sv[:,1:]!=sv[:,:-1];end[:,:-1]=start[:,1:];rank=np.arange(size)
        L=np.maximum.accumulate(np.where(start,rank,0),axis=1);Rgt=np.minimum.accumulate(np.where(end,rank+1,size)[:,::-1],axis=1)[:,::-1]
        K=int(size) if k=='All' else min(int(k),int(size));co=np.array([math.comb(j,K) if j>=K else 0 for j in range(size+1)])
        ans[use]=(((co[size-L]-co[size-Rgt])*yy)/((Rgt-L)*co[size])).sum(1)
    return ans
def choices(k,d):
    return d['full'] if k in ('All','16') else d['groups'][:,:,:int(k)]
def spans(p,d,k):
    if k!='16':yield 'all',np.ones(len(d['n']),bool)
    yield 'n16',d['n']==16
    if p==POOLS[2] and k=='8':yield 'n_ge8',d['n']>=8
def exact_U(s,e,y,d,k):
    n=d['n'];dn=np.zeros(len(n));up=dn.copy();support=np.ones(len(n),bool)
    for size in np.unique(n):
        use=np.where(n==size)[0];ids=d['full'][use,0,:size];order=np.argsort(-s[ids],axis=1,kind='stable');sv=np.take_along_axis(s[ids],order,1);ee=np.take_along_axis(e[ids],order,1);yy=np.take_along_axis(y[ids],order,1);rank=np.arange(size)
        strict=(np.diff(sv,axis=1)!=0).all(1);support[use]=strict
        danger=(sv[:,:,None]-sv[:,None,:]<=ee[:,:,None]+ee[:,None,:])&(yy[:,:,None]!=yy[:,None,:])&(rank[:,None]<rank[None,:])
        K=int(size) if k=='All' else min(int(k),int(size));j=K-1;co=np.array([math.comb(i,j) if i>=j else 0 for i in range(size+1)])
        later=size-1-rank;u=(co[later]-co[later-danger.sum(2)])/math.comb(int(size),K)
        dn[use]=(u*yy).sum(1);up[use]=(u*~yy).sum(1)
    return dn,up,support
