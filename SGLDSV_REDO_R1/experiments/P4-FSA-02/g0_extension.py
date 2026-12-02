"""Enumerate every actual MATH train label-count profile at K=min(8,n)."""
from criteria import *
from metrics import official_fixed,exact_one,score_blocks
from itertools import combinations
def run():
    setup()
    rows=readrows(ROOT/'SUBSET_COVERAGE.csv')
    actual=sorted({(int(r['n']),int(r['positive'])) for r in rows})
    maxloss=0.;maxgrad=0.;count=0
    for n,p in actual:
        k=min(8,n);yy=np.arange(n)<p;gx=np.array(list(combinations(range(n),k)))
        y=yy[gx];mixed=y.any(1)&(~y).any(1);gm=gx[mixed];den=mixed_num(p,n-p,k)
        check(den==len(gm),'actual mixed count')
        if not den:continue
        C=np.asarray(counts(p,n-p,k));check(C.sum()==den,'weight sum')
        for pattern in [np.linspace(-1,1,n),np.zeros(n)]:
            pos=np.argsort(-pattern[:p],kind='stable');neg=p+np.argsort(-pattern[p:],kind='stable')
            values=np.logaddexp(0,pattern[neg][None,:]-pattern[pos][:,None]);direct=np.logaddexp(0,np.where(~yy[gm],pattern[gm],-np.inf).max(1)-np.where(yy[gm],pattern[gm],-np.inf).max(1))
            exact=(C*values).sum()/den;maxloss=max(maxloss,abs(exact-direct.mean()))
            actual_scores=pattern[gx];tops=actual_scores==actual_scores.max(1,keepdims=True);err=1-np.mean((tops&y).sum(1)/tops.sum(1))
            check(err<=((~y.any(1)).sum()+den*exact/np.log(2))/len(y)+1e-10,'actual error bound')
            for dtype,tol in [(torch.float64,1e-10),(torch.float32,2e-5)]:
                z=torch.tensor(pattern[None],dtype=dtype,requires_grad=True);pi=torch.arange(p)[None];ni=torch.arange(p,n)[None]
                val=objective(z,torch.tensor(yy[None]),pi,ni,torch.ones_like(pi,dtype=torch.bool),torch.ones_like(ni,dtype=torch.bool),torch.tensor(C[None]/den,dtype=dtype),'FSA').sum()
                zz=torch.tensor(pattern,dtype=dtype,requires_grad=True);zg=zz[gm];labels=torch.tensor(yy[gm])
                brute=F.softplus(zg.masked_fill(labels,-torch.inf).max(1).values-zg.masked_fill(~labels,-torch.inf).max(1).values).mean()
                g1=tnp(torch.autograd.grad(val,z)[0]).ravel();g2=tnp(torch.autograd.grad(brute,zz)[0])
                delta=np.max(abs(g1-g2));maxgrad=max(float(delta),maxgrad)
                check(np.isclose(val.item(),brute.item(),rtol=tol,atol=tol) and np.allclose(g1,g2,rtol=tol,atol=tol),'actual gradients')
            count+=1
    # Invalid slots must never turn into a last-candidate score or label.
    plan=np.array([[[0,1,2,3,-1,-1,-1,-1]]]);z=np.array([0.,1.,1.,0.,1e4]);y=np.array([False,True,False,True,True])
    m,w=official_fixed(z,y,plan);check(w.item()==.5 and m[0,3]==1,'padded tie example')
    save('G0_MATH_PROFILES.json',dict(status='PASS',real_profiles=len(actual),comparisons=count,max_abs_loss64=maxloss,max_abs_grad_all_dtypes=maxgrad))
    log('MATH_PROFILES_PASS',len(actual))
if __name__=='__main__':run()
