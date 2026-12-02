"""Teacher-forced evaluation of immutable GSM8K heads; no fitting or target labels."""
import argparse
import gc
import os
import time
import traceback

import torch
from torch import nn

from common57 import *

paths(ROOT,T55)
from engine55 import Packed, SGLDSVHead, capture_model, old_hsrm_class


BLOCK = 192
WALL = OUT/'GPU_SESSIONS.json'


class FrozenSparse(nn.Module):
    def __init__(self, width, state):
        super().__init__()
        self.proj=nn.Linear(width,128,bias=False)
        self.proj_ln=nn.LayerNorm(128)
        self.phi=nn.Sequential(nn.Linear(128,32),nn.ReLU())
        self.rho=nn.Sequential(nn.Linear(32,186),nn.ReLU(),nn.Linear(186,1))
        self.load_state_dict(state,strict=True)
        self.requires_grad_(False).eval()

    def forward(self, x, mask):
        u=self.phi(self.proj_ln(self.proj(x)))
        if x.shape[1]==1:
            z=u[:,0]
        else:
            valid=mask.sum(dim=1).float().log()[:,None]
            z=torch.logsumexp(u.masked_fill(~mask[:,:,None],-torch.inf),dim=1)-valid
        return self.rho(z).flatten(),z


def pinned_head(r):
    path=pinned(r,digest=False)
    return torch.load(path,map_location='cpu',weights_only=True)


def network_bundle(lock, m, mwidth):
    specs=lock['models'][m]['heads']
    native, phase, other, centers = {},{},{},{}
    if m!='QM':
        for k in ('E','F','L4','S4'):
            native[k]={s:FrozenSparse(mwidth,pinned_head(x['file'])['head']).cuda() for s,x in specs[k].items()}
        for k in ('SG21','SG28','HS'):
            cls=old_hsrm_class() if k=='HS' else SGLDSVHead
            other[k]={}
            for s,x in specs[k].items():
                a=pinned_head(x['file'])
                h=cls(mwidth)
                h.load_state_dict(a['head_state_dict'] if x['status']=='R4_REPLAY' else a['state'],strict=True)
                other[k][s]=h.requires_grad_(False).eval().cuda()
        for k in ('CL','CA'):
            centers[k]=arr(pinned(specs[k]['deterministic']['file']))['center'][1]
    if m in BRIDGES:
        b=lock['bridges'][m]
        for s in SEEDS:
            tail=arr(pinned(b['tail'][s]))
            for v in VIEWS:
                h=FrozenSparse(mwidth,pinned_head(b['heads'][f'{v}/{s}'])['head'])
                for k,w in zip(('W1','b1','W2','b2'),(h.rho[0].weight,h.rho[0].bias,h.rho[2].weight,h.rho[2].bias),strict=True):
                    require(np.array_equal(tail[v+'_'+k].ravel(),w.numpy().ravel()),'frozen phase-tail weights')
                phase[v,s]=h.cuda()
    return native,phase,other,centers


def limited_pack(raw, off, mode):
    list_local=[mask_indices(int(n),mode) for n in np.diff(off)]
    length=np.array([len(x) for x in list_local])
    ii=np.concatenate([start+x for start,x in zip(off[:-1],list_local,strict=True)])
    return Packed(raw[ii],np.r_[0,length.cumsum()])


def raw_view(r):
    p=pinned(r['value'],digest=False)
    offsets=np.load(pinned(r['offsets']),allow_pickle=False) if 'offsets' in r else arr(pinned(r['plan']))['roff']
    require(int(offsets[-1])==r['shape'][0] and r['value']['bytes']==2*np.prod(r['shape']),'cached response shape')
    return np.memmap(p,mode='r',dtype='<f2',shape=tuple(r['shape'])),offsets


@torch.inference_mode()
def check_anchor(m, lock, cap, batch):
    origin=lock['anchors'][m]
    raw,off=raw_view(origin['raw'])
    plan=arr(pinned(origin['plan']))
    for a in (0,256):
        z=a+batch
        _,_,out=cap.block(plan,origin['pad_id'],a,z,False,True)
        require(np.array_equal(out,raw[off[a]:off[z]]),f'Task55 BF16→FP16 block28 anchor {m}/{a}')
    return batch*2


@torch.inference_mode()
def score_block(raw, mid, d, off, step_ii, step_off, bundle, cl_score):
    native,phase,other,centers=bundle
    out, feature, clocks={},{},{}
    for k,heads in native.items():
        begin=time.monotonic()
        data=Packed(raw,off) if k=='F' else limited_pack(raw,off,k)
        stream={s:[] for s in heads}
        for a in range(0,data.n,48):
            x,mask=data.batch(np.arange(a,min(a+48,data.n)))
            for s,h in heads.items():
                stream[s].append(h(x,mask)[0].cpu().numpy())
        out.update({f'{k}_{s}':np.concatenate(z) for s,z in stream.items()})
        clocks[k]=time.monotonic()-begin
    if phase:
        begin=time.monotonic()
        for target,name in VIEWS.items():
            data=limited_pack(raw,off,name)
            stream={k:[] for k in phase}; rep={k:[] for k in phase}
            for a in range(0,data.n,48):
                x,mask=data.batch(np.arange(a,min(a+48,data.n)))
                for k,h in phase.items():
                    score,z=h(x,mask)
                    stream[k].append(score.cpu().numpy()); rep[k].append(z.cpu().numpy())
            for v,s in phase:
                out[f'B_{v}_{"Native" if target==v else "Cross"}_{s}']=np.concatenate(stream[v,s])
                feature[f'{v}_{target}_{s}']=np.concatenate(rep[v,s])
        clocks['phase']=time.monotonic()-begin
    for k,heads in other.items():
        begin=time.monotonic()
        if k=='HS':
            take=np.repeat(off[:-1],np.diff(step_off))+step_ii
            data=Packed(raw[take],step_off)
        else:
            data=Packed(mid if k=='SG21' else raw,off)
        stream={s:[] for s in heads}
        batch=96 if k=='HS' else 64
        for a in range(0,data.n,batch):
            x,mask=data.batch(np.arange(a,min(a+batch,data.n)))
            for s,h in heads.items():
                value=h(x,mask)
                stream[s].append((value if k=='HS' else value['score']).flatten().cpu().numpy())
        out.update({f'{k}_{s}':np.concatenate(z) for s,z in stream.items()})
        clocks[k]=time.monotonic()-begin
    for k,center in centers.items():
        begin=time.monotonic()
        def states(i,z):
            if k=='CA':
                return d[i:z].astype(np.float64)
            return (raw[off[i+1:z+1]-1].astype(np.float64)-raw[off[i:z]].astype(np.float64))[:,None,:]
        out[f'{k}_deterministic']=np.concatenate([cl_score(states(i,min(i+32,len(off)-1)),center) for i in range(0,len(off)-1,32)])
        clocks[k]=time.monotonic()-begin
    require(all(np.isfinite(v).all() for v in (*out.values(),*feature.values())),'nonfinite frozen score')
    return out,feature,clocks


class ResourceGate(Exception):
    pass


def gpu_cost(lock, past, start, cases, block=None):
    resources=lock['resources']
    spent=past+time.monotonic()-start
    rest=0.
    for m,p in cases:
        dur=resources['history_scaled_seconds'].get(f'{m}/{p}',90.)
        if block and block[:2]==(m,p):
            done, wall, forward_frac=block[2:]
            dur=max(0.,1-forward_frac)*max(dur,wall/max(forward_frac,1e-9)*1.35) if done else dur
        elif (case_dir(p,m)/'GPU_RECEIPT.json').exists():
            dur=0.
        rest+=dur
    return spent,spent+rest


def case(lock,m,p,cap,bundle,cl_score,start,past,remaining):
    out=case_dir(p,m)
    target=out/'GPU_RECEIPT.json'
    if target.is_file():
        ready=read(target)
        require(ready['lock_sha256']==sha(LOCK),'resumed GPU receipt')
        pinned(ready['scores']); pinned(ready['features'])
        return
    out.mkdir(parents=True,exist_ok=True)
    tick=time.monotonic()
    tok=lock['tokens'][m][p]
    b=arr(pinned(tok['plan']))
    lens=np.diff(b['token_offsets'])
    offsets=b['response_offsets']
    steps=b['step_offsets']
    batch=lock['models'][m]['backbone']['batch']
    n=len(offsets)-1
    stored,old_off=raw_view(lock['qm_cache'][p]) if cap is None else (None,None)
    if old_off is not None:
        require(np.array_equal(old_off,offsets),'existing cache masks disagree with new token plan')
    scores,features,clocks={},{},{}
    extracted=0.; padded=0
    torch.cuda.reset_peak_memory_stats()
    for a in range(0,n,BLOCK):
        z=min(a+BLOCK,n)
        lb=offsets[a:z+1]-offsets[a]
        sb=steps[a:z+1]-steps[a]
        if stored is not None:
            raw,mid,d=stored[offsets[a]:offsets[z]],None,None
        else:
            begun=time.monotonic()
            rr,mm,dd=[],[],[]
            for i in range(a,z,batch):
                j=min(i+batch,z)
                delta,midd,last=cap.block(b,tok['pad_id'],i,j,True,True)
                dd.append(delta); mm.append(midd); rr.append(last)
                padded+=(j-i)*int(lens[i:j].max())
            raw,mid,d=map(np.concatenate,(rr,mm,dd))
            extracted+=time.monotonic()-begun
        require(raw.shape==(lb[-1],lock['models'][m]['backbone']['width']),'frozen state alignment')
        ss,ff,cc=score_block(raw,mid,d,lb,b['step_indices'][steps[a]:steps[z]],sb,bundle,cl_score)
        for k,v in ss.items():
            scores.setdefault(k,[]).append(v)
        for k,v in ff.items():
            features.setdefault(k,[]).append(v)
        for k,v in cc.items():
            clocks[k]=clocks.get(k,0.)+v
        if a==0 or z==n or a//BLOCK%12==11:
            progress=(padded/tok['padded_tokens']) if stored is None else z/n
            spent,guess=gpu_cost(lock,past,start,remaining,(m,p,z,time.monotonic()-tick,progress))
            print('TASK57_GPU_PROGRESS',m,p,f'{z}/{n}',f'{spent:.1f}s',f'projected_total_{guess/3600:.3f}h',flush=True)
            if guess>lock['resources']['warn_seconds']:
                print('TASK57_GPU_WARNING_4H',m,p,flush=True)
            if guess>lock['resources']['pause_seconds']:
                raise ResourceGate(f'{m}/{p} would raise projected total to {guess/3600:.3f} GPU hours')
    raw_scores={k:np.concatenate(v) for k,v in scores.items()}
    rep={k:np.concatenate(v) for k,v in features.items()}
    pre_expected={k for k in expected_streams(m,include_main=m!='QM') if not k.startswith('B_') or '_Native_' in k or '_Cross_' in k}
    require(set(raw_scores)==pre_expected and all(v.shape==(n,) for v in raw_scores.values()),'frozen score completion')
    require(len(rep)==(12 if m in BRIDGES else 0) and all(v.shape==(n,32) for v in rep.values()),'phase feature coverage')
    r={'status':'PASS','lock_sha256':sha(LOCK),'model':m,'pool':p,'scores':save(out/'gpu_scores.npz',**raw_scores),'features':save(out/'phase_features.npz',**rep),
       'candidates':n,'transformer_rows':n if stored is None else 0,'extract_s':extracted,'readout_s':clocks,'wall_s':time.monotonic()-tick,
       'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'source':('Target frozen BF16 decoder, no generation' if stored is None else 'Prior block28 hidden state cache')}
    write(target,r)
    print('TASK57_GPU_CASE_PASS',m,p,n,f'{r["wall_s"]:.1f}s',flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.parse_args()
    t=time.monotonic()
    lock=frozen('score57.py'); require(torch.cuda.is_available(),'Task57 requires CUDA for frozen evaluation')
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32=False
    for a in ('engine55.py','common55.py','extractor','HSRM','CLUE'):
        pinned(lock['source'][a])
    cl_score=module('task52_fixed_clue',pinned(lock['source']['CLUE'])).score
    sessions=read(WALL) if WALL.exists() else []
    prevtime=sum(a['seconds'] for a in sessions)
    runs=[(m,p) for m in ('QM',*NEW) for p in TARGETS]
    fails=[]; models={}
    try:
        _,budget=gpu_cost(lock,prevtime,t,runs)
        if budget>lock['resources']['pause_seconds']:
            raise ResourceGate(f'initial static estimate {budget/3600:.3f} GPU hours exceeds six')
        for m in ('QM',*NEW):
            if all((case_dir(p,m)/'GPU_RECEIPT.json').exists() for p in TARGETS):
                continue
            cap=None; bundle=None; load_start=time.monotonic()
            try:
                width=lock['models'][m]['backbone']['width']
                bundle=network_bundle(lock,m,width)
                rows_count=0
                if m!='QM':
                    cap=capture_model({'models':{m:lock['models'][m]['backbone']}},m)
                    rows_count=check_anchor(m,lock,cap,lock['models'][m]['backbone']['batch'])
                models[m]={'load_and_dev_anchor_s':time.monotonic()-load_start,'dev_anchor_rows_bitwise':rows_count}
                for p in TARGETS:
                    try:
                        case(lock,m,p,cap,bundle,cl_score,t,prevtime,runs)
                    except ResourceGate:
                        raise
                    except Exception as e:
                        fails.append({'model':m,'pool':p,'error':str(e)})
                        traceback.print_exc()
            except ResourceGate:
                raise
            except Exception as e:
                fails.append({'model':m,'error':str(e)})
                traceback.print_exc()
            finally:
                if cap is not None:
                    cap.close()
                del cap,bundle
                gc.collect();torch.cuda.empty_cache()
    except ResourceGate as e:
        fails.append({'resource_gate':str(e)})
        print('TASK57_GPU_RESOURCE_PAUSE',str(e),flush=True)
    finally:
        sessions.append({'seconds':time.monotonic()-t,'utc':utc(),'models':models,'failures':fails,
                         'gpu':torch.cuda.get_device_name(0),'torch':torch.__version__})
        write(WALL,sessions)
    done=sum((case_dir(p,m)/'GPU_RECEIPT.json').is_file() for m,p in runs)
    print('TASK57_GPU_COMPLETE' if done==8 else 'TASK57_GPU_PARTIAL',done,round(sessions[-1]['seconds'],1),flush=True)


if __name__=='__main__':
    main()
