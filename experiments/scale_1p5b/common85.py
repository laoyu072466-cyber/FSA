from base85 import *

def populations(p,d,k):
    n=d['n']
    if k!='16':yield 'all',np.ones(len(n),bool)
    if k!='All':yield 'n16',n==16
    if p==POOLS[2] and k!='16':yield 'n_ge8',n>=8

def oracle(d,k):
    g=choices(k,d);valid=g>=0;idx=g.clip(0);Y=d['y'][idx]&valid;count=valid.sum(2);pos=Y.sum(2)
    nk=d['n'];nq=np.array([d['y'][r].sum() for r in d['rows']]);D=np.array([1-math.comb(int(n-p),int(min(n,int(k)) if k not in ('All','16') else n))/math.comb(int(n),int(min(n,int(k)) if k not in ('All','16') else n)) for n,p in zip(nk,nq)])
    return (pos>0).mean(1),D,(count,pos)

def verdict(lo,hi):
    return dict(positive=bool(lo>0),practical_gain=bool(lo>1),noninferior=bool(lo>-1),equivalent=bool(lo>=-1 and hi<=1),practical_loss=bool(hi< -1),negative=bool(hi<0),reverse_noninferior=bool(hi<1))

def bootstrap(p,X,reps,m,parent=None,track=False):
    X=np.ascontiguousarray(np.column_stack(X),dtype='d');n=len(X);rng=np.random.Generator(np.random.PCG64(BOOT[p]));h=hashlib.sha256();out=np.empty((reps,X.shape[1]))
    for j in range(0,reps,200):
        b=min(200,reps-j);idx=rng.integers(n,size=(b,n),dtype='i8')
        if track:h.update(idx.astype('<u2').tobytes())
        if parent is not None and j<10000:eq(idx,parent[j:j+b],'original bootstrap')
        counts=np.bincount((idx+np.arange(b)[:,None]*n).ravel(),minlength=b*n).reshape(b,n)
        out[j:j+b]=counts@X/n
    lo,hi=np.quantile(out,[.025/m,1-.025/m],axis=0)
    return [(float(np.mean(v)),float(l),float(u)) for v,l,u in zip(X.T,lo,hi)],h.hexdigest()

def statsrows(p,items,reps,m,parent=None,track=False):
    if not items:return [],''
    values,h=bootstrap(p,[v*100 for _,v in items],reps,m,parent,track)
    return [dict(pool=p,**label,point=pt,lo=lo,hi=hi,reps=reps,m=m,**verdict(lo,hi)) for (label,v),(pt,lo,hi) in zip(items,values)],h

def cover(p,k,d,info):
    sizes,positives=info
    return [dict(pool=p,k=k,scope=sc,questions=int(mask.sum()),groups=sizes[mask].size,min_k=int(sizes[mask].min()),max_k=int(sizes[mask].max()),all_correct=int((sizes[mask]==positives[mask]).sum()),all_wrong=int((positives[mask]==0).sum()),mixed=int(((positives[mask]>0)&(positives[mask]<sizes[mask])).sum())) for sc,mask in populations(p,d,k)]
def appendtables(bag):
    for file,rows in bag.items():
        if rows:table(file+'.csv',rows)
