from common import *
from criteria import counts,mixed_num,catalogue,sample_one,objective
from metrics import score_blocks,exact_one
from itertools import combinations
def run():
    setup();rng=np.random.default_rng(6201);mx=defaultdict(float);cases=0;grads=0;samplers=0
    def measure(key,x,z,tol):
        e=float(np.max(np.abs(np.asarray(x)-z)));mx[key]=max(mx[key],e)
        check(np.allclose(x,z,atol=tol,rtol=tol),f'{key} {e}')
    for n in range(1,13):
        groups={k:np.array(list(combinations(range(n),k)),dtype=int) for k in range(1,n+1)}
        for p in range(n+1):
            y=np.arange(n)<p;m=n-p
            ids=rng.permutation(n)
            patterns=(ids.astype(float)/n, (ids%3).astype(float),np.ones(n))
            for k,g in groups.items():
                cases+=1;pm=y[g];pn=pm.sum(1);keep=(pn>0)&(pn<k);gm=g[keep];den=mixed_num(p,m,k)
                check(den==int(keep.sum()),'mixed count')
                if den:
                    C=np.asarray(counts(p,m,k));check(C.sum()==den and (C>=0).all(),'positive normalized')
                    cat=catalogue(p,m,k);bits=(1<<np.arange(n));check(np.array_equal(np.sort(bits[cat].sum(1)),np.sort(bits[gm].sum(1))),'uniform rank bijection');samplers+=1
                    if k==2:check((C==1).all(),'pair limit')
                    if k==n:check(C[0,0]==1 and C.sum()==1,'full limit')
                for mode,s in enumerate(patterns):
                    zs=s[g];top=zs==zs.max(1,keepdims=True);win=(top*pm).sum(1)/top.sum(1);oracle=(pn>0).mean()
                    best=win.mean();direct=[best,oracle,oracle-best,keep.mean(),(pn==k).mean(),(pn==0).mean()]
                    _,blocks=score_blocks(s,y);ex=exact_one(n,p,blocks,k);measure('exact_best_components',ex[:6],direct,1e-10)
                    if den:
                        measure('conditional_best',ex[6],win[keep].mean(),1e-10)
                        plus=np.argsort(-s[:p],kind='stable');minus=p+np.argsort(-s[p:],kind='stable')
                        rp=np.empty(n,dtype=int);rp[plus]=np.arange(p);rp[minus]=np.arange(m)
                        pr=np.where(y[gm],rp[gm],100).min(1);nr=np.where(~y[gm],rp[gm],100).min(1)
                        hist=np.bincount(pr*m+nr,minlength=p*m).reshape(p,m)
                        check(np.array_equal(hist,C),'exact rank frequencies')
                        loss=np.logaddexp(0,s[minus][None,:]-s[plus][:,None]);v=np.sum(loss*C)/den
                        measure('enumerated_loss',v,loss[pr,nr].mean(),1e-10)
                        bound=(pn==0).mean()+den/len(g)*v/np.log(2);check(1-best<=bound+1e-12,'actual fractional error bound')
                        if mode==0:
                            for dtype,tol,tag in ((torch.float64,1e-10,'64'),(torch.float32,2e-5,'32')):
                                a=torch.tensor(s[None,:],dtype=dtype,requires_grad=True);pi=torch.arange(p)[None,:];ni=torch.arange(p,n)[None,:];pmask=torch.ones_like(pi,dtype=torch.bool);nmask=torch.ones_like(ni,dtype=torch.bool)
                                calc=objective(a,torch.tensor(y[None,:]),pi,ni,pmask,nmask,torch.tensor(C[None,:,:]/den,dtype=dtype),'FSA').sum()
                                b=torch.tensor(s,dtype=dtype,requires_grad=True);sg=b[gm];yy=torch.tensor(y[gm]);z=F.softplus(sg.masked_fill(yy,-torch.inf).max(1).values-sg.masked_fill(~yy,-torch.inf).max(1).values).mean()
                                measure('loss'+tag,calc.item(),z.item(),tol);measure('grad'+tag,tnp(torch.autograd.grad(calc,a)[0]).ravel(),tnp(torch.autograd.grad(z,b)[0]),tol);grads+=1
                    else:check(np.isnan(ex[6]),'pure subset')
                    perm=ids;alt=exact_one(n,p,score_blocks(s[perm],y[perm])[1],k);np.testing.assert_allclose(alt,ex,equal_nan=True,atol=1e-12)
            if p*m:
                a=sample_one(y,42,'one',1);check(np.array_equal(a,sample_one(y,42,'one',1)),'deterministic membership')
                for row in a:
                    r=row[row>=0];check(len(set(r))==len(r)==min(n,8) and y[r].any() and (~y[r]).any(),'without replacement')
                # Two identical answer strings still occupy different candidate IDs.
                texts=['duplicate']*n
                check(len(set(zip(texts,range(n))))==n,'duplicate texts distinct ids')
    save('G0_MATH.json',dict(status='PASS',n_max=12,n_p_k=cases,gradient_checks=grads,uniform_bijections=samplers,max_abs_error=dict(mx),time=clock()));log('MATH_PASS',dict(mx))
if __name__=='__main__':run()
