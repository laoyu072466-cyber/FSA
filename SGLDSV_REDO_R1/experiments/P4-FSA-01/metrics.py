"""Native R9, exact tie-block expectations, and conditional selection diagnostics."""
from common import *
from functools import lru_cache
@lru_cache(None)
def unit(n):return math.lcm(*range(1,n+1))
def score_blocks(s,y):
    order=np.argsort(-np.asarray(s),kind='stable');vals=s[order];start=np.r_[0,np.flatnonzero(vals[1:]!=vals[:-1])+1];end=np.r_[start[1:],len(s)]
    return order,[(int(lo),int(hi-lo),int(y[order[lo:hi]].sum())) for lo,hi in zip(start,end)]
def exact_one(n,p,blocks,k):
    if k<1 or k>n:return np.full(7,np.nan)
    den=B(n,k);u=unit(n);correct=0
    for a,b,c in blocks:correct+=(u//b)*c*(B(n-a,k)-B(n-a-b,k))
    pos=B(p,k);neg=B(n-p,k);mix=den-pos-neg;best=correct/(den*u);oracle=(den-neg)/den
    gap=((den-neg)*u-correct)/(den*u)
    return np.array([best,oracle,gap,mix/den,pos/den,neg/den,(correct-pos*u)/(mix*u) if mix else np.nan],np.float64)
def outcomes(score,d):
    records={k:np.full((len(d.names),len(FIELDS)),np.nan) for k in KSET}
    for i,r in enumerate(d.rows):
        y=d.y[r];s=score[r];_,blocks=score_blocks(s,y)
        for k in KSET:records[k][i]=exact_one(len(r),int(y.sum()),blocks,len(r) if k=='All' else int(k))
    return records
def r9_frac(s,y,g):
    vals=s[g];tops=vals==vals.max(-1,keepdims=True);st=(y[g]&tops).sum(-1);dn=tops.sum(-1)
    return st*(840//dn)
def ballots(codes,cids,idx):
    valid=idx>=0;r=np.maximum(idx,0);z=codes[r];same=(z[...,None]==z[...,None,:])&valid[...,None]&valid[...,None,:]
    counts=same.sum(-1);best=(counts==counts.max(-1,keepdims=True))&valid
    pos=np.argmin(np.where(best,cids[r],np.iinfo(np.int64).max),axis=-1)
    return np.take_along_axis(r,pos[...,None],axis=-1)[...,0]
def official_fixed(s,y,g,choice=None):
    lab=y[g];pos=lab.sum(-1);k=g.shape[-1];mix=(pos>0)&(pos<k);full=pos==k;none=pos==0
    units=(y[choice].astype(np.int64)*840 if choice is not None else r9_frac(s,y,g));M=units.shape[1]
    best=units.sum(1)/(840*M);oracle=(~none).sum(1)/M;lost=((~none)*840-units).sum(1)/(840*M)
    nm=mix.sum(1);cm=np.divide((units*mix).sum(1),840*np.maximum(nm,1));cm[nm==0]=np.nan
    return np.column_stack([best,oracle,lost,nm/M,full.sum(1)/M,none.sum(1)/M,cm]),units/840.
def all_members(score,d,choice=None):
    out=[]
    for i,r in enumerate(d.rows):
        y=d.y[r];p=int(y.sum());mixed=0<p<len(r)
        if choice is not None:best=float(d.y[choice[i]])
        else:
            v=score[r];top=v==v.max();best=y[top].sum()/int(top.sum())
        oracle=float(p>0);out.append([best,oracle,oracle-best,float(mixed),float(p==len(r)),float(p==0),best if mixed else np.nan])
    return np.asarray(out)
def pair_auc(scores,d):
    p=np.full(len(d.names),np.nan)
    for i,ix in enumerate(d.rows):
        y=d.y[ix];s=scores[ix]
        if y.any() and (~y).any():p[i]=(s[y][:,None]>s[~y][None,:]).mean()
    _,inv,c=np.unique(scores,return_inverse=True,return_counts=True);rank=(np.cumsum(c)-(c-1)*.5)[inv];n=int(d.y.sum())
    auc=(rank[d.y].sum()-n*(n+1)/2)/(n*(len(d.y)-n))
    return p,float(auc)
def negative_rank_mass(s,y,k):
    # Wrong-winner probability by candidate. Subtract pure-negative wins to isolate mixed groups.
    n=len(s);den=B(n,k);m=int((~y).sum());order,blocks=score_blocks(s,y)
    neg_order=order[~y[order]];rank={int(j):i+1 for i,j in enumerate(neg_order)}
    total=np.zeros((n+1,n+1,2));removed=np.zeros(n)
    if B(m,k):
        _,negblocks=score_blocks(s[neg_order],np.zeros(m,bool))
        for a,b,_ in negblocks:
            mass=(B(m-a,k)-B(m-a-b,k))/(den*b);removed[neg_order[a:a+b]]=mass
    for a,b,_ in blocks:
        share=(B(n-a,k)-B(n-a-b,k))/(b*den)
        for pos in range(a,a+b):
            j=int(order[pos])
            if not y[j]:total[pos+1,rank[j]]=(share,share-removed[j])
    return total
