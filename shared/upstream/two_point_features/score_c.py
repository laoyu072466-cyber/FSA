"""Independent scoring after selection; paired statistics using native P08 definitions."""
import sys
from pathlib import Path

import numpy as np
import torch

from common_c import (ROOT,EX,OLD,OPS,POOLS,SEEDS,METRICS,ah,arrays,check,check_lock,csvrows,learned_runs,load,
                      original,pin,ref,save,table,verify_bits)
from p408_io import load_binding,verify_bindings
from p408_score import auc_kernel


def decide(lo,hi):
    if hi < -1: outcome="实用损失"
    elif lo > -1: outcome="非劣"
    else: outcome="未决"
    return dict(outcome=outcome,noninferior=lo>-1,loss=hi< -1,approx_equivalent=lo>=-1 and hi<=1,
                practical_advantage=lo>1,direction="正" if lo>0 else "负" if hi<0 else "跨零或触零")


def abs_stat(point,draw):
    check(len(draw)==10000 and np.isfinite(draw).all() and np.isfinite(point),"finite paired bootstrap")
    lo,hi=np.quantile(draw,[.025,.975])*100
    return dict(estimate=point*100,lo=float(lo),hi=float(hi))


def main():
    cfg=check_lock();ext,fit=original()
    selected=load(ROOT/"C1_SELECTION_LOCK.json");check(selected["heads"]==12,"all selected before target use")
    for key in ("source_lock","protocol","c0_gate"):pin(selected[key])
    new={(r["domain"],r["seed"],r["operator"]):r for r in selected["runs"]}
    for r in new.values():
        for key in ("weights","norm","init","dev_scores"):pin(r[key])
    check(len(new)==12,"unique fit combinations")
    baseline=learned_runs()
    selections=load(OLD/"K1_SCORES_SEALED.json")["pools"]; score_refs={node["pool"]:node for node in selections}
    scan={r["split"]:r["summary"] for r in load(OLD/"K0_SCAN_SEAL.json")["splits"]}
    gate=load(ROOT/"C0_GATE.json")
    sys.path.insert(0,str(EX/"P4-MECH-01"))
    import p4_core as core
    from p408_verify import points
    fn=auc_kernel();absolute=[];contrasts=[];primary=[];states=[];receipts=[]
    old_absolute={(r["pool"],r["operator"],r["seed"],r["metric"]):r for r in csvrows(OLD/"K1_RESULTS.csv") if r["state"]=="LEARNED"}
    for pool,domain in POOLS.items():
        b=load_binding(pin(scan[pool]),pool)
        oldscores=pin(score_refs[pool]["score"])
        verify_bindings(b,load_binding(oldscores,pool),"old target raw score ordered IDs and R9")
        an=core.Analysis(pool,b)
        check(core.POOLS[pool][-1]==cfg["bootstrap"]["pcg64"][pool] and len(an.w)==10000,"original shared question draws")
        out_scores={};boots={"question_multiplicities":an.w};mom={};replay=[]
        with np.load(pin(gate["derived"][pool]),allow_pickle=False) as packed,np.load(pin(scan[pool]),allow_pickle=False) as summary,np.load(oldscores,allow_pickle=False) as stored:
            for s in SEEDS:
                for op0,op in OPS.items():
                    for tag,store,rec,key in [(op,summary,baseline[domain,s,op],f"LEARNED/{s}/{op}"),
                                              (op0,packed,new[domain,s,op0],f"LEARNED/{s}/{op0}")]:
                        with np.load(pin(rec["norm"]),allow_pickle=False) as norm: x=ext.transform(store[key],norm)
                        w=torch.load(pin(rec["weights"]),weights_only=True,map_location="cpu")
                        raw=fit.score(w,x)
                        if tag==op:
                            old=stored[f"LEARNED/{op}/{s}"]
                            verify_bits(raw,old,"original target "+pool+"/"+tag)
                            replay.append(dict(pool=pool,seed=s,operator=op,candidates=len(old),max_abs=0,raw_array_sha256=ah(old)))
                            raw=old
                        check(raw.dtype==np.float32 and raw.shape==an.y.shape and np.isfinite(raw).all(),"target score coverage")
                        out_scores[f"{tag}/{s}"]=raw
                        measure=an.metrics(raw,fn);mom[tag,s]=measure
                        pair,active,best,au=points(raw,an.y.astype(bool),an.g,b["pairs"],an.n)
                        check(np.allclose([measure[k][0] for k in METRICS],[pair[active].mean(),best.mean(),au],atol=2e-12,rtol=0),"independent native points")
                        p=raw[an.i];n=raw[an.j]
                        win,tie,loss=(p>n,p==n,p<n)
                        base=dict(pool=pool,domain=domain,seed=s,operator=tag,questions=an.n,mixed_questions=int((an.base>0).sum()),
                                  candidates=an.rows,pairs=len(p),r9_groups=int(np.prod(an.g.shape[:2])),min_group=int((an.g>=0).sum(2).min()),
                                  max_group=int((an.g>=0).sum(2).max()))
                        sr={**base}
                        for k,yes in [("strict_win",win),("tie",tie),("strict_loss",loss)]:
                            sr[k+"_pairs"]=int(yes.sum());sr[k+"_micro_pct"]=float(100*yes.mean())
                            num=np.bincount(an.pair_q,weights=yes,minlength=an.n)
                            sr[k+"_macro_pct"]=float(100*np.mean(num[an.base>0]/an.base[an.base>0]))
                        states.append(sr)
                        for metric,(pt,dr) in measure.items():
                            boots[f"{tag}/{s}/{metric}"]=dr
                            absolute.append(dict(**base,metric=metric,**abs_stat(pt,dr)))
                    a=out_scores[f"{op0}/{s}"];c=out_scores[f"{op}/{s}"]
                    ix,jx,owner=b["pairs"].T
                    old_state=np.sign(c[ix]-c[jx]).astype(int)+1;new_state=np.sign(a[ix]-a[jx]).astype(int)+1
                    transitions=np.bincount(old_state*3+new_state,minlength=9).reshape(3,3)
                    boots[f"three_state_transition_counts/{op0}/{s}"]=transitions
        for op0,op in OPS.items():
            for tag in (op,op0):
                mom[tag,"equal_seed"]={k:core.mean([mom[tag,s][k] for s in SEEDS]) for k in METRICS}
                for m,(p,d) in mom[tag,"equal_seed"].items():
                    boots[f"{tag}/equal_seed/{m}"]=d;absolute.append(dict(**(base|{"seed":"equal_seed","operator":tag}),metric=m,**abs_stat(p,d)))
            for s in (*SEEDS,"equal_seed"):
                for m in METRICS:
                    p,d=core.diff(mom[op0,s][m],mom[op,s][m])
                    boots[f"delta/{op0}-{op}/{s}/{m}"]=d
                    row=dict(pool=pool,contrast=op0+"-"+op,seed=s,metric=m,unit="pp",**abs_stat(p,d))
                    if s=="equal_seed" and m==METRICS[0]:
                        v=[(out_scores[f"{op0}/{u}"][an.i]>out_scores[f"{op0}/{u}"][an.j]).astype(float)-
                           (out_scores[f"{op}/{u}"][an.i]>out_scores[f"{op}/{u}"][an.j]).astype(float) for u in SEEDS]
                        aq,ad=an.per_question(np.bincount(an.pair_q,weights=np.mean(v,axis=0),minlength=an.n),an.base)
                        check(abs(p-aq)<2e-12 and np.max(abs(d-ad))<2e-12,"independent questionwise paired resampling")
                        lo,hi=np.quantile(d,[.025/6,1-.025/6])*100
                        row.update(sim_lo=float(lo),sim_hi=float(hi),family_size=6,**decide(lo,hi))
                        primary.append(row)
                    contrasts.append(row)
        # Every old metric and its question-wise distribution must replay independently.
        with np.load(pin(score_refs[pool]["bootstrap"]),allow_pickle=False) as oldboot:
            for op in OPS.values():
                for s in (*SEEDS,"equal_seed"):
                    for m in METRICS:
                        pt,dr=mom[op,s][m];reference=old_absolute[pool,op,str(s),m]
                        check(abs(100*pt-float(reference["estimate"]))<2e-10 and
                              np.max(abs(dr-oldboot[f"LEARNED/{op}/{s}/{m}"]))<2e-12,"original P08 point and resample replay")
        scorefile=arrays("SCORES/"+pool+".npz",{**b,**out_scores})
        drawfile=arrays("BOOTSTRAP/"+pool+".npz",boots)
        receipts.append(dict(pool=pool,domain=domain,formal_streams=6,old_streams=6,original_target_replays=replay,
                             score=ref(scorefile),draws=ref(drawfile),draw_sha256=ah(an.w),old_score_archive=score_refs[pool]["score"]))
        print("TARGET_PASS",pool,6,flush=True)
        del an,boots,mom,out_scores
    check(len(primary)==6 and len(absolute)==144 and len(contrasts)==72 and len(states)==36,"fixed statistical family coverage")
    table("ABSOLUTE_METRICS.csv",absolute);table("CONTRASTS.csv",contrasts);table("PRIMARY_SIM6.csv",primary);table("THREE_STATES.csv",states)
    table("ORIGINAL_TARGET_REPLAY.csv",[r for node in receipts for r in node["original_target_replays"]])
    save("TARGET_SEAL.json",dict(status="PASS",formal_streams=18,archive_replays=18,bootstrap_draws=10000,primary_family=6,pools=receipts))
    print("FORMAL_SCORING_COMPLETE",flush=True)


if __name__=="__main__":
    main()
