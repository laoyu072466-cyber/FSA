"""Exactly 24 one-shot fits on TRAIN/DEV; no target features, labels or scores."""
import collections, resource, time
import numpy as np
import torch
from torch.nn import functional as F
from torch.optim.lbfgs import _strong_wolfe
from trial import *

RIDGE=1e-4
MAX_CALLS=200
TOL=1e-6

def cv_fit(arm,X,gg,dev,base,initial,expect):
    # Standard two-loop L-BFGS with the native strong-Wolfe line search.
    # Explicit control of the closure enforces the hard inclusive evaluation cap.
    class BudgetReached(Exception):pass
    history=[];records=[];gradients=[];accepted=[];by_id={};x=initial[0].detach().clone()
    rows=[];begin=time.monotonic()
    def obj(v):
        if len(records)>=MAX_CALLS:raise BudgetReached()
        p=v.detach().clone().requires_grad_(True);r=native.run_objective(arm,[p],X,gg)
        check(np.isfinite(r["objective"]),"finite convex objective")
        idx=len(records)+1;grad=p.grad.detach().clone();hh=ah(v.numpy())
        rec=dict(stage="objective_call",call=idx,parameter_sha=hh,**r)
        records.append(rec);gradients.append(grad.numpy().copy());by_id[hh]=idx
        return float(r["objective"]),grad
    def capture(i,alpha):
        rec=records[by_id[ah(x.numpy())]-1];dm=dev_metrics(arm,[x],*dev)
        accepted.append(dict(stage="accepted_iterate",iteration=i,call=rec["call"],calls_used=len(records),step_length=float(alpha),**{k:rec[k] for k in ("objective","data_loss","explicit_regularization","gradient_inf","gradient_l2","parameter_sha")},**dm))
    value,grad=obj(x)
    check(abs(value-float(expect["objective"]))<1e-10 and abs(float(grad.abs().max())-float(expect["gradient_inf"]))<1e-10,"G0 convex gradient at zero")
    capture(0,0.);iteration=0;reason="gradient_tolerance"
    while float(grad.abs().max())>TOL:
        if len(records)>=MAX_CALLS:reason="objective_call_limit";break
        q=grad.clone();alist=[]
        for sk,yk,rho in reversed(history):
            a=rho*torch.dot(sk,q);alist.append(a);q=q-a*yk
        gamma=torch.dot(history[-1][0],history[-1][1])/torch.dot(history[-1][1],history[-1][1]) if history else 1.
        hq=q*gamma
        for (sk,yk,rho),a in zip(history,reversed(alist)):
            hq=hq+sk*(a-rho*torch.dot(yk,hq))
        direction=-hq;gtd=float(torch.dot(grad,direction))
        if gtd>=0 or not np.isfinite(gtd):reason="no_finite_descent_direction";break
        step=min(1.,1./float(grad.abs().sum())) if iteration==0 else 1.
        def directional(v,t,d):return obj(v+float(t)*d)
        try:
            vnew,gnew,step,_=_strong_wolfe(directional,x,step,direction,value,grad,gtd,c1=1e-4,c2=.9,tolerance_change=1e-12,max_ls=25)
        except BudgetReached:
            reason="objective_call_limit_in_line_search";break
        xnew=x+float(step)*direction
        if float(step)==0 or torch.equal(xnew,x):reason="line_search_no_progress";break
        svec=xnew-x;yvec=gnew-grad;ys=float(torch.dot(yvec,svec))
        if ys>1e-12*float(yvec.norm())*float(svec.norm()):
            history.append((svec,yvec,1./ys));history=history[-100:]
        x,value,grad=xnew,float(vnew),gnew;iteration+=1;capture(iteration,step)
    final=accepted[-1];tech=final["gradient_inf"]<=TOL
    check(len(records)<=MAX_CALLS and final["parameter_sha"]==ah(x.numpy()),"selected accepted iterate")
    wfile=dump_params(base+"/selected.npz",arm,[x])
    gf=arrays(base+"/objective_gradients.npz",{"gradient":np.stack(gradients)})
    table(base+"/closure_calls.csv",records);table(base+"/accepted_iterates.csv",accepted)
    return dict(accepted_iterations=iteration,objective_calls=len(records),selected=iteration,trained_epochs=None,stop_reason=reason,technical_pass=tech,
                selected_objective=final["objective"],gradient_inf=final["gradient_inf"],dev_best=final["dev_best"],dev_full_pair=final["dev_full_pair"],
                wall_s=time.monotonic()-begin,weights=ref(wfile),gradients=ref(gf)),records+accepted

def mlp_fit(arm,X,gg,dev,base,p,orders,owners,expect):
    tic=time.monotonic();x=torch.from_numpy(np.ascontiguousarray(X,dtype=np.float32))
    initdev=dev_metrics(arm,p,*dev);full=native.run_objective(arm,p,X,gg)
    check(abs(full["data_loss"]-float(expect["data_loss"]))<5e-8 and abs(full["gradient_inf"]-float(expect["gradient_inf"]))<5e-7,"G0 initial MLP loss/gradient")
    def grads():return torch.cat([v.grad.flatten() for v in p]).detach().numpy().copy()
    gr=[grads()];trace=[dict(stage="epoch",epoch=0,updates=0,**full,**initdev)];micro=[];history={};best_num=-1;chosen=0;allsteps=0;reason="max_epochs"
    opt=torch.optim.AdamW(p,lr=.001,weight_decay=.0001)
    by_q={int(q):np.flatnonzero(owners==q) for q in np.unique(owners)};nq=len(by_q)
    for ep,order in enumerate(orders,1):
        t=time.monotonic();l=0.;ns=0;gradnorms=[]
        for start in range(0,len(order),32):
            qq=order[start:start+32];ii=np.concatenate([by_q[int(q)] for q in qq])
            v=native.evaluate(arm,p,x[gg["g"][ii]],gg["keep"][ii])
            weight=(gg["wp"][ii]*(nq/len(qq))).to(v.dtype)
            loss=(F.softplus(-(v[:,:,None]-v[:,None,:]))*weight).sum()
            check(torch.isfinite(loss),"finite MLP batch loss");opt.zero_grad(set_to_none=True);loss.backward()
            g=float(torch.nn.utils.clip_grad_norm_(p,1.,error_if_nonfinite=True));opt.step();gradnorms.append(g);allsteps+=1
            lv=float(loss.detach());l+=lv*len(qq);ns+=len(qq)
            micro.append(dict(epoch=ep,update=allsteps,batch_questions=len(qq),pair_occurrences=int(torch.count_nonzero(gg["wp"][ii])),data_loss=lv,gradient_l2_unclipped=g))
        check(ns==nq and all(torch.isfinite(v).all() for v in p),"all active questions updated once")
        full=native.run_objective(arm,p,X,gg);gr.append(grads());dm=dev_metrics(arm,p,*dev)
        history[str(ep)]=ref(dump_params(base+f"/epoch_{ep:02}.npz",arm,p))
        trace.append(dict(stage="epoch",epoch=ep,updates=len(gradnorms),cumulative_updates=allsteps,online_loss=l/ns,
            max_unclipped_norm=max(gradnorms),mean_unclipped_norm=float(np.mean(gradnorms)),clipped_updates=sum(z>1 for z in gradnorms),
            question_order_sha=ah(order),epoch_wall_s=time.monotonic()-t,**full,**dm))
        if dm["dev_best_numerator"]>best_num:best_num=dm["dev_best_numerator"];chosen=ep
        if ep-chosen>=5:reason="patience_5";break
    check(chosen==max(trace[1:],key=lambda t:t["dev_best_numerator"])["epoch"],"earliest highest trained DEV Best")
    pars=toparams(arm,pin(history[str(chosen)]));wf=dump_params(base+"/selected.npz",arm,pars)
    selected=trace[chosen];dm=dev_metrics(arm,pars,*dev)
    check(dm["dev_best_numerator"]==best_num and dm["dev_full_pair"]==selected["dev_full_pair"],"selected DEV replay")
    gf=arrays(base+"/epoch_gradients.npz",{"gradient":np.stack(gr)})
    table(base+"/train_updates.csv",micro);table(base+"/epochs.csv",trace)
    return dict(accepted_iterations=None,objective_calls=None,selected=chosen,trained_epochs=len(trace)-1,stop_reason=reason,
         technical_pass=allsteps>0 and all(np.isfinite(t["objective"]) for t in trace),updates=allsteps,selected_objective=selected["objective"],
         gradient_inf=selected["gradient_inf"],dev_best=selected["dev_best"],dev_full_pair=selected["dev_full_pair"],
         wall_s=time.monotonic()-tic,weights=ref(wf),gradients=ref(gf),epochs=history),trace

def main():
    cfg=lock();hist.setup_torch();gate=load(HERE/"RESUME_GATE.json");check(gate["status"]=="PASS","scientific acceptance of G0")
    expect={(r["domain"],int(r["seed"]),r["arm"]):r for r in csvrows(G0/"FULL_TRAIN_OBJECTIVE.csv")}
    old=load(hist.FDR/"F0_GATE.json")["common_init"];records=[];alltrace=[]
    for d in DOMAINS:
        gram=members(d+"_train");ys=labels(d+"_train");gref=g0refs()[0]["records"][d+"_train"]["group"]
        gg=native.ordered_groups(gref["path"],ys)
        gm=gram["members"];ok=gm>=0;np1=((ys[np.maximum(gm,0)]==1)&ok).sum(1);mixed=(np1>0)&(np1<ok.sum(1));owners=gram["owner"][mixed]
        check(np.array_equal(np.maximum(gm[mixed],0),gg["g"].numpy()),"same G0 mixed groups")
        active=np.unique(owners);b=members(d+"_val");devy=labels(d+"_val");fp=full_plan(b)
        for s in SEEDS:
            X=standardized(d+"_train",s,True);dev=(standardized(d+"_val",s),b["members"],fp,devy)
            gen=torch.Generator(device="cpu").manual_seed(s);orders=[active[torch.randperm(len(active),generator=gen).numpy()].astype(np.int32) for _ in range(20)]
            of=arrays(f"ORDERS/{d}_{s}.npz",{f"epoch_{i+1:02}":o for i,o in enumerate(orders)})
            for arm in ARMS:
                base=f"FITS/{d}/{s}/{arm}";check(not path(base+"/receipt.json").exists(),"unique fit")
                init=native.theta(arm,d,s,old[f"{d}/{s}"]);n=sum(v.numel() for v in init);check(n==ARMS[arm],"parameter count")
                ini=ref(dump_params(base+"/epoch_00.npz",arm,init));hashes="|".join(ah(v.detach().numpy()) for v in init)
                check(hashes==expect[d,s,arm]["weight_identity"],"G0 initial tensor bit identity")
                if arm in ("Q","R"):rec,logs=cv_fit(arm,X,gg,dev,base,init,expect[d,s,arm])
                else:rec,logs=mlp_fit(arm,X,gg,dev,base,init,orders,owners,expect[d,s,arm])
                rec=dict(domain=d,seed=s,arm=arm,parameters=n,initial=ini,norm=ref(G0/f"NORMS/{d}_{s}.npz"),question_orders=ref(of),
                    training_group=gref,peak_process_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,**rec)
                # Serialize NumPy booleans as native JSON.
                rec["technical_pass"]=bool(rec["technical_pass"])
                save(base+"/receipt.json",rec);records.append(rec);alltrace.extend(dict(domain=d,seed=s,arm=arm,**row) for row in logs)
                print("FIT_RECORDED",d,s,arm,rec["stop_reason"],rec["selected"],f"gradient={rec['gradient_inf']:.3g}",flush=True)
    check(len(records)==len({(r["domain"],r["seed"],r["arm"]) for r in records})==24,"24 unique fits")
    table("TRAIN_TRACE.csv",alltrace);table("FIT_SUMMARY.csv",[{k:v for k,v in r.items() if not isinstance(v,dict)} for r in records])
    save("TRAINING_COMPLETE.json",dict(status="24_FITS_RECORDED",heads=24,runs=records,failed_technical=[r["domain"]+"/"+str(r["seed"])+"/"+r["arm"] for r in records if not r["technical_pass"]],
          target_model_scores=0,source_code=ref(HERE/"G1_CODE_LOCK.json"),protocol=ref(HERE/"PRELOCK.json"),end=clock()))
if __name__=="__main__":main()
