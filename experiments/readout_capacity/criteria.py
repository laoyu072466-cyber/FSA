"""Sorted exact finite-set loss and a separately sampled, matched 32-group plan."""
from common import *
from functools import lru_cache
from itertools import combinations
@lru_cache(None)
def counts(p,m,k):
    return tuple(tuple(B(p+m-r-t,k-2) for t in range(1,m+1)) for r in range(1,p+1))
def mixed_num(p,m,k):return B(p+m,k)-B(p,k)-B(m,k)
@lru_cache(None)
def catalogue(p,m,k):
    # Bijection from a mixed-subset rank to its individual positive and negative class ranks.
    total=mixed_num(p,m,k);a=np.full((total,k),-1,np.int32);i=0
    for h in range(max(1,k-m),min(k-1,p)+1):
        neg=list(combinations(range(p,p+m),k-h))
        for plus in combinations(range(p),h):
            for minus in neg:
                a[i]=plus+minus;i+=1
    check(i==total,'complete mixed-subset rank space');return a
def uniform_rank(seed,q,ep,ordinal,total):
    limit=(1<<64)//total*total;attempt=0
    while True:
        message=f'P4-FSA-01/v62/mixed|{seed}|{q}|{ep}|{ordinal}|{attempt}'
        value=int.from_bytes(hashlib.sha256(message.encode()).digest()[:8],'big')
        if value<limit:return value%total
        attempt+=1
def sample_one(y,seed,q,ep):
    p=int(y.sum());m=len(y)-p;k=min(8,len(y));out=np.full((32,8),-1,np.int16)
    if not p or not m:return out
    c=catalogue(p,m,k);r=[uniform_rank(seed,q,ep,j,len(c)) for j in range(32)]
    # y is already ordered by candidate ID; sorting selected IDs fixes the tie subgradient.
    slots=np.r_[np.flatnonzero(y),np.flatnonzero(~y)];out[:,:k]=np.sort(slots[c[r]],axis=1);return out
class Batches:
    def __init__(self,d,x):
        self.d=d;self.x=torch.from_numpy(x);self.width=d.full.shape[1];nq=len(d.names);w=self.width
        self.g=torch.from_numpy(d.full);self.v=torch.from_numpy(d.valid);safe=np.maximum(d.full,0)
        self.y=torch.from_numpy(d.y[safe]&d.valid)
        self.pos=np.zeros((nq,w),dtype=np.int64);self.neg=self.pos.copy();self.pm=np.zeros((nq,w),bool);self.nm=self.pm.copy()
        self.wk=np.zeros((nq,w,w),dtype=np.float64)
        for i,r in enumerate(d.rows):
            yy=d.y[r];p=int(yy.sum());m=len(r)-p;check(p*m>0,'mixed training question')
            self.pos[i,:p]=np.flatnonzero(yy);self.neg[i,:m]=np.flatnonzero(~yy);self.pm[i,:p]=True;self.nm[i,:m]=True
            k=min(8,len(r));self.wk[i,:p,:m]=np.asarray(counts(p,m,k),dtype=np.float64)/mixed_num(p,m,k)
        self.pos,self.neg,self.pm,self.nm,self.wk=map(torch.from_numpy,(self.pos,self.neg,self.pm,self.nm,self.wk));self.wk=self.wk.float()
    def batch(self,ix,p,arm,draw=None):
        ix=torch.as_tensor(ix,dtype=torch.int64);valid=self.v[ix];g=self.g[ix];out=head(self.x[g[valid]],p)
        # Each real candidate has exactly one forward; padded slots carry no gradient or loss.
        s=torch.zeros(g.shape,dtype=out.dtype).masked_scatter(valid,out)
        a=objective(s,self.y[ix],self.pos[ix],self.neg[ix],self.pm[ix],self.nm[ix],self.wk[ix],arm,draw)
        return a,s
def objective(s,y,pi,ni,pm,nm,w,arm,draw=None):
    if arm in ('P','T','FSA'):
        plus=s.gather(1,pi);minus=s.gather(1,ni);pair=pm[:,:,None]&nm[:,None,:]
        if arm=='P':return (F.softplus(minus[:,None,:]-plus[:,:,None])*pair).sum((1,2))/pair.sum((1,2))
        if arm=='T':
            top=minus.masked_fill(~nm,-torch.inf).max(1).values
            return (F.softplus(top[:,None]-plus)*pm).sum(1)/pm.sum(1)
        sp=torch.sort(plus.masked_fill(~pm,-torch.inf),dim=1,descending=True,stable=True).values.masked_fill(~pm,0.)
        sn=torch.sort(minus.masked_fill(~nm,-torch.inf),dim=1,descending=True,stable=True).values.masked_fill(~nm,0.)
        return (F.softplus(sn[:,None,:]-sp[:,:,None])*w.to(s.dtype)).sum((1,2))
    check(arm in ('L','MC') and draw is not None,'known sampled objective')
    ix=torch.as_tensor(draw,dtype=torch.int64);keep=ix>=0;ii=ix.clamp_min(0).reshape(len(s),-1)
    z=s.gather(1,ii).reshape(ix.shape);yy=y.gather(1,ii).reshape(ix.shape);zp=z.masked_fill(~(keep&yy),-torch.inf)
    if arm=='L':return (torch.logsumexp(z.masked_fill(~keep,-torch.inf),dim=2)-torch.logsumexp(zp,dim=2)).mean(1)
    zn=z.masked_fill(~(keep&~yy),-torch.inf);return F.softplus(zn.max(2).values-zp.max(2).values).mean(1)
def risk_moments(scores,y,k):
    plus=np.sort(scores[y].astype(np.float64))[::-1];minus=np.sort(scores[~y].astype(np.float64))[::-1];den=mixed_num(len(plus),len(minus),k)
    if not den:return None
    w=np.asarray(counts(len(plus),len(minus),k),np.float64)/den;h=np.logaddexp(0.,minus[None,:]-plus[:,None]);avg=float(np.sum(w*h));variance=float(np.sum(w*(h-avg)**2))
    return avg,variance,w
