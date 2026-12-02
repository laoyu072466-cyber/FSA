"""Common model bookkeeping. The actual two objectives come unmodified from v62."""
from common import *
from criteria import counts,mixed_num
from metrics import official_fixed, outcomes, pair_auc, score_blocks, exact_one
PARENT=EX/'P4-FSA-01'
CONDS=('P96','F96','P384','F384')
EFFECTS=('G_P','G_F','Delta_384','J')
EXPECTED_EPOCHS={42:(17,1),123:(3,3),456:(7,3)}
def parent_arm(c):return 'FSA' if c.startswith('F') else 'P'
def width(c):return 384 if c.endswith('384') else 96
def parent_ep(s,c,e):return PARENT/f'FIT/{s}/{parent_arm(c)}/e{e:02}.npz'
def epoch_path(s,c,e):return parent_ep(s,c,e) if width(c)==96 else ROOT/f'FITS/{s}/{c}/e{e:02}.npz'
def selected_path(s,c):return ROOT/f'SELECTED/{s}_{c}.npz'
def extra_seed(s):return int.from_bytes(hashlib.sha256(f'P4-CAP-01|wide-extra|{s}'.encode()).digest()[:8],'big')%(2**63-1)
def build_initial(s):
    p={k:v.detach().clone() for k,v in init(s).items()}
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(extra_seed(s));before=torch.get_rng_state().clone()
        layer=torch.nn.Linear(64,288,device='cpu',dtype=torch.float32)
        after=torch.get_rng_state().clone()
    old=[p[k] for k in RHO]
    wide=[torch.cat([old[0],layer.weight.detach()]),torch.cat([old[1],layer.bias.detach()]),torch.cat([old[2],torch.zeros(1,288)],1),old[3].clone()]
    return p,dict(zip(RHO,wide)),before,after
def as_params(values,dtype=torch.float32):
    return {k:torch.nn.Parameter(torch.as_tensor(values[k]).detach().to(dtype).clone()) for k in RHO}
def state_count(p):return sum(p[k].numel() for k in RHO)
def effects(scores):
    gp=scores['P384']-scores['P96'];gf=scores['F384']-scores['F96']
    dn=scores['F96']-scores['P96'];dw=scores['F384']-scores['P384'];interaction=dw-dn
    check(np.allclose(interaction,gf-gp,atol=1e-12,rtol=0,equal_nan=True),'two difference-in-differences paths')
    return dict(G_P=gp,G_F=gf,Delta_384=dw,J=interaction)
class RiskPanel:
    def __init__(self,d):
        self.d=d;self.rows=np.maximum(d.full,0)
        self.pos=d.valid&d.y[self.rows];self.neg=d.valid&~d.y[self.rows]
        w=d.full.shape[1];pp=self.pos.sum(1);mm=self.neg.sum(1);self.pairs=pp*mm
        check((self.pairs>0).all(),'all training and development questions mixed')
        self.validpair=(np.arange(w)[None,:]<pp[:,None])[:,:,None]&(np.arange(w)[None,:]<mm[:,None])[:,None,:]
        self.weights=np.zeros((len(pp),w,w))
        for i,(p,m) in enumerate(zip(pp,mm)):
            p,m=int(p),int(m);k=min(8,p+m);self.weights[i,:p,:m]=np.asarray(counts(p,m,k))/mixed_num(p,m,k)
    def both(self,z):
        vals=z[self.rows].astype(np.float64)
        plus=-np.sort(-np.where(self.pos,vals,-np.inf),axis=1,kind='stable')
        minus=-np.sort(-np.where(self.neg,vals,-np.inf),axis=1,kind='stable')
        plus=np.where(np.isfinite(plus),plus,0.);minus=np.where(np.isfinite(minus),minus,0.)
        loss=np.logaddexp(0,minus[:,None,:]-plus[:,:,None])
        return (loss*self.validpair).sum((1,2))/self.pairs,(loss*self.weights).sum((1,2))
def panel_metrics(d,z,panel):
    l2,l8=panel.both(z);pair,auc=pair_auc(z,d)
    if d.split=='gsm8k_train':
        result=np.stack([exact_one(len(r),int(d.y[r].sum()),score_blocks(z[r],d.y[r])[1],min(8,len(r))) for r in d.rows]);mode='uniform_exact_min8'
    else:
        result,_=official_fixed(z,d.y,d.g);mode='official_R9'
    return dict(q=len(d.names),candidates=len(z),L2=float(l2.mean()),L8=float(l8.mean()),Best_pct=float(result[:,0].mean()*100),Pair_pct=float(np.nanmean(pair)*100),AUROC_pct=auc*100,Oracle_pct=float(result[:,1].mean()*100),loss_pp=float(result[:,2].mean()*100),Best_definition=mode)
