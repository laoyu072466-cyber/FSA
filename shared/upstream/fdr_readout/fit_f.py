"""Native P08 fit loop with the v46 input and historical 64-dimensional rho."""
import time
import numpy as np
import torch
from torch.nn import functional as F
from common_f import *
from common_f import ref as reference,arrays as save_arrays,digest as sha
from p408_extract import normalize,transform,tail
from p408_io import paired,telemetry,cpu_torch
PROTOCOL=ROOT/"PRELOCK.json"
FITTING=load(P/"PROTOCOL.json")["fit"]

def save_torch(path,obj):
    target=out(path)
    staging=target.with_suffix(".pt.partial")
    torch.save(obj,staging)
    staging.replace(target)
    return target


def score(weights,x):
    with torch.inference_mode():
        return tail(weights,x).numpy()


def fit_cell(phase, domain, seed, state, operator, train, dev, orders, archived_hashes, ini):
    start=time.monotonic()
    base=f"TAILS/{domain}/{seed}/{state}/{operator}"
    receipt=ROOT/base/"receipt.json"
    recipe=dict(phase=phase,domain=domain,seed=seed,state=state,operator=operator)
    if receipt.exists():
        r=load(receipt)
        check(all(r[k]==v for k,v in recipe.items()),"resume exact fit identity")
        for key in ("weights","norm","dev_scores","init"):
            pin(r[key])
        return r

    key=operator
    raw=train[key]
    norm=normalize(raw)
    x=transform(raw,norm)
    y=transform(dev[key],norm)
    check(x.shape[1]==64 and y.shape[1]==64 and torch.isfinite(x).all() and torch.isfinite(y).all(),"64D standardized input")
    pairs=dev["pairs"]
    with np.load(pin(ini["frozen"]),allow_pickle=False) as f:
        initial={k:torch.from_numpy(f[k]) for k in RHO}
    check({k:ah(v.numpy()) for k,v in initial.items()}==ini["tensor_sha256"],"ρ fixed archived initial tensors")
    theta={k:torch.nn.Parameter(v.clone()) for k,v in initial.items()}
    nparams=sum(w.numel() for w in theta.values())
    check(nparams==6337,"same parameter count")
    epoch0=reference(save_torch(f"{base}/epoch_00.pt",initial))
    opt=torch.optim.AdamW(theta.values(),lr=FITTING["lr"],weight_decay=FITTING["weight_decay"])
    untrained=score(theta,y)
    pm,mi,ties=paired(untrained,pairs)
    traces=[dict(epoch=0,dev_pair_macro=pm,dev_pair_micro=mi,dev_ties=ties,train_updates=0)]
    preds={"epoch_00":untrained}
    best=-np.inf
    selected=0
    selected_state=None
    histories=[]
    provenance={"recipe":recipe,"protocol_sha256":sha(PROTOCOL),"init_sha256":ini["frozen"]["sha256"],
                "feature_train_sha256":ah(raw),"feature_dev_sha256":ah(dev[key]),"train_order_sha256":archived_hashes}

    for epoch,order in enumerate(orders,1):
        t0=time.monotonic()
        archive=ROOT/base/f"epoch_{epoch:02d}.pt"
        if archive.exists():
            pack=torch.load(archive,mmap=True,weights_only=True,map_location="cpu")
            check(pack["identity"]==provenance and pack["trace"]["epoch"]==epoch,"resume sealed epoch")
            with torch.no_grad():
                for k in RHO:
                    theta[k].copy_(pack["weights"][k])
            opt.load_state_dict(pack["optimizer"])
            current=score(theta,y)
            record=pack["trace"]
            pm,mi,ties=paired(current,pairs)
            check((pm,mi,ties)==(record["dev_pair_macro"],record["dev_pair_micro"],record["dev_ties"]),"resume DEV identity")
        else:
            total=0.
            grad=[]
            for start_row in range(0,len(order),FITTING["batch_pairs"]):
                pos,neg=order[start_row:start_row+FITTING["batch_pairs"]].T
                opt.zero_grad(set_to_none=True)
                pred=tail(theta,x[np.r_[pos,neg]])
                loss=F.softplus(-(pred[:len(pos)]-pred[len(pos):])).mean()
                check(torch.isfinite(loss),"finite logistic pair loss")
                loss.backward()
                g=torch.nn.utils.clip_grad_norm_(theta.values(),FITTING["clip"],error_if_nonfinite=True)
                opt.step()
                grad.append(float(g))
                total+=float(loss.detach())*len(pos)
            check(max(grad)>0 and all(torch.isfinite(w).all() for w in theta.values()),"finite optimizer updates")
            current=score(theta,y)
            pm,mi,ties=paired(current,pairs)
            record=dict(epoch=epoch,dev_pair_macro=pm,dev_pair_micro=mi,dev_ties=ties,train_loss=total/len(order),
                        train_pairs=len(order),train_updates=len(grad),train_grad_l2_min=min(grad),
                        train_grad_l2_max=max(grad),train_grad_l2_mean=float(np.mean(grad)),
                        train_clipped_batches=sum(v>FITTING["clip"] for v in grad),
                        pair_order_sha256=archived_hashes[epoch-1],wall_seconds=time.monotonic()-t0)
            save_torch(f"{base}/{archive.name}",dict(identity=provenance,trace=record,
                       weights={k:v.detach().clone() for k,v in theta.items()},optimizer=opt.state_dict()))
        check(np.isfinite(current).all(),"finite DEV logits")
        histories.append(reference(archive))
        traces.append(record)
        preds[f"epoch_{epoch:02d}"]=current
        if pm>best:
            best,selected,selected_state=pm,epoch,{k:v.detach().clone() for k,v in theta.items()}
        print("FIT_EPOCH",phase,domain,seed,state,operator,epoch,round(100*pm,5),
              round(record["train_loss"],6),flush=True)
        if epoch-selected>=FITTING["patience"]:
            break
    check(selected==max(traces[1:],key=lambda r:r["dev_pair_macro"])["epoch"] and selected_state is not None,
          "earliest highest DEV strict Pair-Macro")
    check(any(not torch.equal(selected_state[k],initial[k]) for k in RHO),"trained selected rho changed")
    cp=save_torch(f"{base}/rho.pt",selected_state)
    loaded=torch.load(cp,weights_only=True,map_location="cpu")
    replay=score(loaded,y)
    check(np.array_equal(replay,preds[f"epoch_{selected:02d}"]),"selected DEV exact")
    standardization=save_arrays(f"{base}/standardization.npz",norm)
    zeros=np.flatnonzero((raw==0).all(axis=0)).tolist()
    active=np.flatnonzero(~norm["flagged"])
    repeats=[(int(i),int(j)) for t,i in enumerate(active) for j in active[:t] if np.array_equal(raw[:,i],raw[:,j])]
    output=save_arrays(f"{base}/dev_scores.npz",dict(**preds,selected_dev=replay))
    r=dict(**recipe,params=nparams,epoch0=epoch0,init=ini["frozen"],initial_tensor_sha256=ini["tensor_sha256"],
           normalization_train_feature_sha256=provenance["feature_train_sha256"],train_candidates=len(x),dev_candidates=len(y),
           trained_epochs=len(traces)-1,selected_epoch=selected,selected_dev_pair=best,trace=traces,epochs=histories,
           effective_columns=len(active),low_variance_columns=np.flatnonzero(norm["flagged"]).tolist(),
           zero_columns=zeros,repeated_nonconstant_columns=repeats,
           weights=reference(cp),norm=reference(standardization),dev_scores=reference(output),**telemetry(start))
    save(f"{base}/receipt.json",r)
    return r


def main():
    check_lock();cpu_torch();gate=load(ROOT/"F0_GATE.json")
    check(gate["status"]=="PASS","F0 gate")
    lock=load(P/"ASSET_LOCK.json");chosen=[]
    for d in ("gsm8k","math"):
        src=lock["pair_archives"][d];hashes=src["counts"]["orders_sha256"]
        with np.load(pin(src),allow_pickle=False) as f:
            orders=[f[f"order_{e}"] for e in range(1,6)];pairs=f["val_pairs"]
        check([ah(v) for v in orders]==hashes,"five archived orders")
        for s in SEEDS:
            tr=raw_blocks(d+"_train",s);va=raw_blocks(d+"_val",s)
            ini=gate["common_init"][f"{d}/{s}"]
            for arm in ARMS:
                x=matrix(tr,arm);y=matrix(va,arm)
                r=fit_cell("F1",d,s,"LEARNED",arm,{arm:x},{arm:y,"pairs":pairs},orders,hashes,ini)
                with np.load(pin(r["norm"]),allow_pickle=False) as norm,np.load(pin(r["dev_scores"]),allow_pickle=False) as dev:
                    for k,v in normalize(x).items():check(np.array_equal(v,norm[k]),"TRAIN scaler replay")
                    w=torch.load(pin(r["weights"]),weights_only=True,map_location="cpu")
                    verify_bits(score(w,transform(y,norm)),dev["selected_dev"],"DEV "+arm)
                    for t in r["trace"]:
                        pm,mi,ti=paired(dev[f"epoch_{t['epoch']:02d}"],pairs)
                        check((pm,mi,ti)==(t["dev_pair_macro"],t["dev_pair_micro"],t["dev_ties"]),"DEV all epochs")
                for e in r["epochs"]:pin(e)
                chosen.append(r)
            print("DOMAIN_SEED_SEALED",d,s,flush=True)
    check(len(chosen)==len({(r["domain"],r["seed"],r["operator"]) for r in chosen})==36,"all 36")
    table("TRAINING_TRACE.csv",[dict(domain=r["domain"],seed=r["seed"],arm=r["operator"],selected_epoch=r["selected_epoch"],
                effective_columns=r["effective_columns"],**t) for r in chosen for t in r["trace"]])
    table("SELECTION.csv",[dict(domain=r["domain"],seed=r["seed"],arm=r["operator"],selected_epoch=r["selected_epoch"],
              trained_epochs=r["trained_epochs"],dev_pair_pct=100*r["selected_dev_pair"],effective_columns=r["effective_columns"],
              updates=sum(t["train_updates"] for t in r["trace"]),init_sha=r["init"]["sha256"],weights_sha=r["weights"]["sha256"],
              norm_sha=r["norm"]["sha256"]) for r in chosen])
    save("FITS_SEAL.json",dict(status="PASS",heads=36,runs=chosen,protocol=ref(PROTOCOL),code=ref(ROOT/"CODE_LOCK.json"),
                              evaluation={k:ref(ROOT/k) for k in ("score_f.py","audit_f.py","common_f.py")},gate=ref(ROOT/"F0_GATE.json")))
    print("ALL_36_TAILS_LOCKED",flush=True)
if __name__=="__main__":main()
