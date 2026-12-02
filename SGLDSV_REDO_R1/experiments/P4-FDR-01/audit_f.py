"""Fresh-process reconstruction, directly from both parents and all original candidate keys."""
import numpy as np
import torch
from torch.nn import functional as nnf
from common_f import *
from p408_io import cpu_torch,load_binding,verify_bindings
from p408_verify import weights

def source_coordinates(arm,pool,seed):
    one,two=sources();pre=f"LEARNED/{seed}/"
    with np.load(one[pool]["path"],allow_pickle=False) as f,np.load(two[pool]["path"],allow_pickle=False) as c:
        # Independent mapping and concatenation, no feature values from the scoring run.
        mean=f[pre+"M"];p=f[pre+"p"]
        if arm=="F":left,right=mean,p
        elif arm=="E":left,right=mean,c[pre+"S0"]
        elif arm=="A":left,right=f[pre+"a"],p
        elif arm=="M":left,right=mean,np.zeros_like(mean)
        elif arm=="MS":left,right=mean,f[pre+"S"]
        elif arm=="ML":left,right=mean,f[pre+"L"]
        else:raise ValueError(arm)
        return np.concatenate((left,right),axis=1)

def main():
    check_lock();cpu_torch();seal=load(ROOT/"TARGET_SEAL.json");ff=load(pin(seal["fits_seal"]));mainrows=rows(pin(seal["results"]["PRIMARY_SIM15"]))
    fits={(r["domain"],r["seed"],r["operator"]):r for r in ff["runs"]};one,_=sources()
    replay=[];recalc=[]
    for r in seal["pools"]:
        pool=r["pool"];d=POOLS[pool]
        b=load_binding(pin(one[pool]),pool);verify_bindings(b,load_binding(pin(r["scores"]),pool),"replayed bindings")
        pos,neg,q=b["pairs"].T;n=len(b["questions"]);count=np.bincount(q,minlength=n);mixed=count>0
        W=weights(n,pool)
        with np.load(pin(r["scores"]),allow_pickle=False) as sc,np.load(pin(r["bootstrap"]),allow_pickle=False) as draws:
            check(np.array_equal(W,draws["question_multiplicities"]),"independent PCG64 count stream")
            values={}
            for s in SEEDS:
                for arm in ARMS:
                    fit=fits[d,s,arm];wa=torch.load(pin(fit["weights"]),weights_only=True,map_location="cpu")
                    train=source_coordinates(arm,d+"_train",s);mean=train.mean(0);sd=train.std(0);den=np.where(sd<1e-6,1.,sd);del train
                    with np.load(pin(fit["norm"]),allow_pickle=False) as nrm:
                        check(all(np.array_equal(v,nrm[k]) for k,v in [("mean",mean),("population_std",sd),("denominator",den),("flagged",sd<1e-6)]),"TRAIN scaler from independent coordinates")
                    x=(source_coordinates(arm,pool,s)-mean)/den
                    inp=torch.tensor(x,dtype=torch.float32)
                    with torch.inference_mode():
                        # Independent call chain, same PyTorch CPU kernels as the sealed tail.
                        hid=nnf.linear(inp,wa["rho.0.weight"],wa["rho.0.bias"]).clamp_min(0)
                        v=nnf.linear(hid,wa["rho.2.weight"],wa["rho.2.bias"]).reshape(-1).numpy()
                    stored=sc[f"{arm}/{s}"];verify_bits(v,stored,pool+"/"+arm+"/"+str(s))
                    replay.append(dict(pool=pool,seed=s,arm=arm,candidates=len(v),bit_mismatches=0,max_abs=0,array_sha=ah(stored),weight_sha=fit["weights"]["sha256"]))
                    wins=v[pos]>v[neg];a=np.zeros(n,np.float64)
                    np.divide(np.bincount(q,weights=wins,minlength=n),count,out=a,where=mixed);values[arm,s]=a
            denom=W@mixed.astype(float)
            for arm in COMPS:
                qeff=sum((values["F",s]-values[arm,s]) for s in SEEDS)/3.
                pt=qeff[mixed].mean()*100.;rep=(W@qeff)/denom
                dl,dh=np.percentile(rep*100,[2.5/15,100-2.5/15]);old=next(row for row in mainrows if row["pool"]==pool and row["contrast"]=="F-"+arm)
                draw_error=float(np.max(abs(rep-draws[f"delta/F-{arm}/equal_seed/strict Pair-Macro"]))*100)
                errors=[abs(pt-float(old["estimate"])),abs(dl-float(old["sim_lo"])),abs(dh-float(old["sim_hi"]))]
                check(max(errors+[draw_error])<=1e-10,"independent paired effect and all draws "+pool+arm)
                check(all(str(v)==old[k] for k,v in decisions(dl,dh).items()),"unrounded decision replay")
                recalc.append(dict(pool=pool,contrast="F-"+arm,point_pp=pt,lo=dl,hi=dh,max_draw_error_pp=draw_error,max_summary_error_pp=max(errors),all_flags_match=True))
        print("INDEPENDENT_PASS",pool,flush=True);del W
    check(len(replay)==54 and len(recalc)==15,"complete independent audit")
    table("SCORE_REPLAY.csv",replay);table("INDEPENDENT_SIM15.csv",recalc)
    save("AUDIT.json",dict(status="PASS",streams=54,score_values=sum(r["candidates"] for r in replay),mismatched_float32_bits=0,
                    independent_intervals=15,max_bootstrap_discrepancy_pp=max(r["max_draw_error_pp"] for r in recalc),
                    max_point_or_interval_discrepancy_pp=max(r["max_summary_error_pp"] for r in recalc),target=ref(ROOT/"TARGET_SEAL.json")))
if __name__=="__main__":main()
