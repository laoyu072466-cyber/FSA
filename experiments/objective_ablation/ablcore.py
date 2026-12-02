from base85 import *
from types import SimpleNamespace
import torch
from torch.nn import functional as F
# Use the parent's deterministic packing, stable sorting, masked forward, and original autograd path.
sys.path.insert(0,str(EX/'P4-FSA-01'))
import criteria as parent_loss
NEW=('K4','KAll','AllPos');ARMS=('K2','K4','K8','KAll','AllPos','MC');OLD={'K2':'P','K8':'FSA','MC':'MC'}
def B(n,k):return math.comb(int(n),int(k)) if 0<=k<=n else 0
@lru_cache(None)
def matrix(p,m,k,ap=False):
    den=B(p+m,k)-B(p,k)-B(m,k)
    if not den:return np.zeros((p,m))
    if ap:
        beta=np.array([(B(p+m-t,k-1)-B(m-t,k-1))/den for t in range(1,m+1)]);return np.tile(beta/p,(p,1))
    return np.array([[B(p+m-r-t,k-2)/den for t in range(1,m+1)] for r in range(1,p+1)])
def kk(arm,n):return {'K2':2,'K4':min(4,n),'K8':min(8,n),'MC':min(8,n),'KAll':n,'AllPos':min(8,n)}[arm]
def X(p,s):
    mu,S=fields(p,s,'M','S');cal=npz(par(p)/f'NORMS/{s}.npz')
    return np.ascontiguousarray((np.column_stack([mu,S])-cal['mean'])/cal['denom'],dtype='f4')
def head_np(p):return {k:v.detach().numpy().copy() for k,v in p.items()}
def init(domain,s):return npz(R/f'INITIAL/{domain}/{s}.npz',*RHO)
def select(domain,s,arm):
    return par(domain)/f'SELECTED/{s}_{OLD[arm]}.npz' if arm in OLD else R/f'SELECTED/{domain}/{s}_{arm}.npz'
class Batch(parent_loss.Batches):
    def __init__(self,d,x,arm):
        full=d['full'][:,0,:].astype('i8');super().__init__(SimpleNamespace(full=full,valid=full>=0,names=d['names'],rows=d['rows'],y=d['y']),x)
        w=np.zeros(tuple(self.wk.shape),'d')
        for i,rr in enumerate(d['rows']):
            p=int(d['y'][rr].sum());m=len(rr)-p;w[i,:p,:m]=matrix(p,m,kk(arm,len(rr)),arm=='AllPos')
        self.wk=torch.from_numpy(w).float()
def ids(x):return {k:ah(a) for k,a in x.items()}
def chkcode():
    for n,h in J(R/'TRAIN_CODE_LOCK.json')['files'].items():ck(sha(R/n)==h,'locked '+n)
def snapshot(d,x,s,domain):
    dt=d+'_'+x if x else d;return dt
def common_l(z,d,arm):
    vals=[]
    for ix in d['rows']:
        p=np.sort(z[ix][d['y'][ix]].astype('d'))[::-1];m=np.sort(z[ix][~d['y'][ix]].astype('d'))[::-1];ww=matrix(len(p),len(m),kk(arm,len(ix)),arm=='AllPos')
        vals.append(np.sum(np.logaddexp(0,m[None,:]-p[:,None])*ww))
    return np.array(vals)
