"""Asset identity, exact arithmetic and actual FP32 representations. No optimizer."""
import platform
import shutil
import time
import numpy as np
import torch
from torch.nn import functional as tf
from common_f import *
from gate_c import bindings,logmix,close,verify_release
from p408_io import cpu_torch
from p408_extract import normalize,transform,tail

def resource_check(additional_elapsed=0):
    old=load(C/"RESOURCE_LEDGER.json")
    updates=sum(int(r.get("train_updates") or 0) for r in rows(C/"TRAINING_TRACE.csv"))
    fit_s=next(r["wall_seconds"] for r in old["stages"] if r["stage"]=="fit_c.py")
    a=load(P/"ASSET_LOCK.json")
    worst=0
    for v in a["pair_archives"].values():
        with np.load(v["path"],allow_pickle=False) as f:
            worst+=18*sum((len(f[f"order_{e}"])+31)//32 for e in range(1,6))
    # Prior gate includes release hashes and scores. Allow 1.45x per optimizer step and separate
    # allowances for the expanded gate, target and independent audit, sealing and reports.
    predict=fit_s/updates*worst*1.45+max(95.,additional_elapsed+8)+100.
    cg=Path("/sys/fs/cgroup")
    quota=(cg/"cpu.max").read_text().split();cores=int(quota[0])/int(quota[1]);mem=int((cg/"memory.max").read_text())
    stats={k:int(v) for k,v in (l.split() for l in (cg/"memory.stat").read_text().splitlines())}
    # Called from inside the new gate, so current anon includes this process. Remove its
    # own RSS anon only and budget the complete largest sequential child, plus headroom.
    rss_anon=int(next(l.split()[1] for l in Path("/proc/self/status").read_text().splitlines() if l.startswith("RssAnon:")))*1024
    base=max(0,int((cg/"memory.current").read_text())-stats["file"]-rss_anon)
    peak=base+int(old["max_stage_rss_kib"]*1024*1.40)+128*1024**2
    disk=640*1024**2
    r=dict(historical_updates=updates,historical_fit_s=fit_s,worst_updates=worst,forecast_wall_s=predict,
           forecast_non_file_peak_bytes=peak,baseline_other_nonfile_bytes=base,forecast_output_bytes=disk,
           free_disk=shutil.disk_usage(ROOT).free,cpu_quota=cores,memory_limit=mem)
    save("RESOURCE_PREFLIGHT.json",r)
    check(cores==.5 and mem==2**31 and peak<mem and disk<=LIMIT and r["free_disk"]>disk and predict<1200,"resource forecast outside v46 caps "+str(r))
    return r

def err(outrows,info,name,est,real,valid=None):
    valid=np.ones(real.shape,bool) if valid is None else valid
    diff=np.abs(est[valid]-real[valid])
    check(np.isfinite(diff).all(),name)
    q=np.quantile(diff,[0,.5,.95,.99,1]) if len(diff) else [None]*5
    outrows.append(dict(**info,diagnostic=name,valid_values=len(diff),invalid_values=int(real.size-len(diff)),
                        q0=q[0],q50=q[1],q95=q[2],q99=q[3],max_abs=q[4]))
def duplicates(m):
    z=np.ascontiguousarray(m)
    flat=z.view(np.dtype((np.void,z.itemsize*z.shape[1]))).ravel()
    a,c=np.unique(flat,return_counts=True)
    return len(z)-len(a),int(c.max())

def main():
    start=time.monotonic();cfg=check_lock();budget=resource_check();cpu_torch()
    ix=verify_release(cfg)
    lines=(C/"SHA256SUMS.txt").read_text().splitlines()
    for ln in lines:
        h,n=ln.split("  ",1);f=(C/n).resolve();check(f.is_relative_to(C) and digest(f)==h,"P08-C SHA "+n)
    ix[C.name]=dict(files=len(lines),sha256=digest(C/"SHA256SUMS.txt"))
    check(load(C/"COMPLETE.json")["status"]=="P08_C_VERIFIED","P08-C receipt")
    parent=load(P/"PROTOCOL.json");check(parent["backbone"]==cfg["backbone"],"QM7 extraction identification")
    lock=load(P/"ASSET_LOCK.json");one,two=sources();cov=[];num=[];fp=[];dups=[];batches=[];inits={};ext={};norms={}
    for split,d in SPLITS.items():
        f=pin(one[split]);pin(two[split])
        b,ct=bindings(split,lock["splits"][split],lock,f,ext)
        if split in POOLS:
            check(tuple(ct[n] for n in ("questions","candidates","pairs","r9_groups"))==COUNTS[split],"pool counts")
        cov.append(ct)
    check(sum(r["candidates"] for r in cov)==86174,"all candidates")
    for d in ("gsm8k","math"):
        for s in SEEDS:
            key=f"{d}/{s}";src=lock["fronts"][key];init={}
            for state,r in src.items():
                cp=torch.load(pin(r["checkpoint"]),weights_only=True,map_location="cpu")
                check(cp["epoch"]==r["epoch"] and cp["identity"]["arm"]=="MS" and cp["identity"]["seed"]==s,"MS source")
                pin(r["dev_scores"])
                with np.load(pin(r["frozen"]),allow_pickle=False) as f:
                    for k,v in cp["head"].items():
                        check(ah(v.numpy())==ah(f[k])==r["tensor_sha256"][k],"original MS tensor "+k)
                    if state=="INIT":init={k:f[k] for k in RHO}
            check([v.shape for v in init.values()]==[(96,64),(96,),(1,96),(1,)],"initial shapes")
            ini_ref=ref(arrays("INIT/"+key+".npz",init))
            inits[key]=dict(frozen=ini_ref,tensor_sha256={k:ah(v) for k,v in init.items()},origin=src["INIT"],front=src["LEARNED"])
            train=raw_blocks(d+"_train",s); norms[key]={k:normalize(v) for k,v in train.items()}
            with np.load(lock["pair_archives"][d]["path"],allow_pickle=False) as z:pos,neg=z["order_1"][:32].T
            for arm in ARMS:
                raw=matrix(train,arm);ns=normalize(raw);lo,hi=ARMS[arm]
                check(all(np.array_equal(v,np.r_[norms[key][lo][k],norms[key][hi][k]]) for k,v in ns.items()),"block normalization "+arm)
                xx=transform(raw[np.r_[pos,neg]],ns)
                theta={k:torch.nn.Parameter(torch.from_numpy(v).clone()) for k,v in init.items()}
                val=tail(theta,xx); loss=tf.softplus(-(val[:32]-val[32:])).mean();loss.backward()
                grad=float(torch.nn.utils.clip_grad_norm_(theta.values(),float("inf"),error_if_nonfinite=True))
                params=sum(w.numel() for w in theta.values())
                check(params==6337 and torch.isfinite(val).all() and np.isfinite(float(loss.detach())) and grad>0,"dry gradient")
                if arm=="M":check(torch.count_nonzero(theta[RHO[0]].grad[:,32:])==0,"zero-block data gradient")
                batches.append(dict(domain=d,seed=s,arm=arm,params=params,first_pair_sha=ah(np.column_stack([pos,neg])),
                  gradient=grad,loss=float(loss.detach()),optimizer_steps=0,initial_sha=ini_ref["sha256"],effective_columns=int((~ns["flagged"]).sum())))
            del train
    for split,d in SPLITS.items():
        for s in SEEDS:
            info=dict(split=split,seed=s);pre=f"LEARNED/{s}/";x=raw_blocks(split,s);p,a,m,s0=x["p"],x["a"],x["M"],x["S0"]
            zero,onep=p==0,p==1;on=p>0
            check(all(v.dtype==np.float64 and v.shape==(next(vv["candidates"] for vv in cov if vv["split"]==split),32) and np.isfinite(v).all() for v in x.values()),"dtype/finite")
            check(((p>=0)&(p<=1)).all() and (a[on]>0).all() and all((v[zero]==0).all() for v in (m,a,s0,x["S"],x["L"])) and (s0[onep]==0).all(),"endpoints")
            rad=np.hypot(m[on],s0[on]);pE=(m[on]/rad)**2;aE=rad*(rad/m[on])
            with np.load(two[split]["path"],allow_pickle=False) as f,np.load(one[split]["path"],allow_pickle=False) as g:
                lc=logmix(p,a);sc=a*np.sqrt(p*(1-p))
                e=dict(mu_pa=close(m,p*a,"mu"),S0_C=close(sc,s0,"C S0"),S0_P08=close(sc,g[pre+"S_two"],"P08 S0"),
                  L0_C=close(lc,f[pre+"L0"],"C L0"),L0_P08=close(lc,g[pre+"L_two"],"P08 L0"),
                  E_to_p=close(pE,p[on],"E p"),E_to_a=close(aE,a[on],"E a"),F_to_a=close(m[on]/p[on],a[on],"F a"))
                check(np.array_equal(zero,g[pre+"all_zero"]) and np.array_equal(onep,g[pre+"all_positive"]),"endpoint identities")
            num.append(dict(**info,values=p.size,p0=int(zero.sum()),p1=int(onep.sum()),near_positive_a_le_1e7=int(((a>0)&(a<=1e-7)).sum()),
                            min_positive_a=float(a[on].min()),nonfinite=0,**e))
            ns=norms[f"{d}/{s}"];z={k:transform(v,ns[k]).numpy() for k,v in x.items()}
            back={k:v.astype("float64")*ns[k]["denominator"]+ns[k]["mean"] for k,v in z.items()}
            for k in x:err(fp,info,"de_standardize_"+k,back[k],x[k])
            m1,bp,ss,aa=(back[k] for k in ("M","p","S0","a"))
            valid=on&(bp>0)&(bp<=1)&(m1>0);fv=np.zeros_like(m)
            np.divide(m1,bp,out=fv,where=valid);err(fp,info,"F_to_a_on_positive_support",fv,a,valid)
            good=on&(m1>0)&(ss>=0);hp=np.hypot(m1[good],ss[good])
            ep=np.zeros_like(m);ea=ep.copy();ep[good]=(m1[good]/hp)**2;ea[good]=hp*(hp/m1[good])
            err(fp,info,"E_to_p_on_positive_support",ep,p,good);err(fp,info,"E_to_a_on_positive_support",ea,a,good)
            err(fp,info,"A_to_mu",aa*bp,m)
            num[-1].update(F_invalid_active=int((on&~valid).sum()),E_invalid_active=int((on&~good).sum()),
                  p0_roundtrip_nonzero=int(np.count_nonzero(bp[zero])),p1_roundtrip_nonunit=int(np.count_nonzero(bp[onep]!=1)))
            for arm,(b1,b2) in ARMS.items():
                mat=matrix(x,arm); n={k:np.r_[ns[b1][k],ns[b2][k]] for k in ns[b1]}
                zm=transform(mat,n).numpy()
                verify_bits(zm[:,:32],z[b1],arm+" block1");verify_bits(zm[:,32:],z[b2],arm+" block2")
                if arm=="M":check(np.count_nonzero(zm[:,32:])==0,"M zero block")
                before,mb=duplicates(mat);after,ma=duplicates(zm)
                colhash=[ah(col) for col in mat.T]
                dups.append(dict(**info,arm=arm,rows=len(mat),duplicated_rows_fp64=before,duplicated_rows_fp32=after,new_collisions=after-before,
                     max_multiplicity_fp64=mb,max_multiplicity_fp32=ma,zero_cols=int((mat==0).all(0).sum()),
                     duplicate_cols=64-len(set(colhash)),flagged_train_cols=int(n["flagged"].sum()),common_blocks_bitwise=True))
        print("F0_SPLIT",split,flush=True)
    for name,data in [("COVERAGE",cov),("ARITHMETIC",num),("PRECISION",fp),("DUPLICATES",dups),("DRY_BATCH",batches)]:table(name+".csv",data)
    budget=resource_check(time.monotonic()-start)
    gate=dict(status="PASS",parent_release=ix,external_source_sha=ext,coverage=cov,common_init=inits,
             lock=ref(ROOT/"CODE_LOCK.json"),raw_reads=0,resource=budget,python=platform.python_version(),numpy=np.__version__,torch=str(torch.__version__))
    save("F0_GATE.json",gate)
    out("ASSET_GATE.md").write_text("# F0 资产与数值验收\n\n三个父清单全部逐文件通过。七划分 86,174 条、三池 118,250 个 R9 组均与封存候选顺序、标签、题号、偏移一致。模型、历史前端、原始检查点、历史分数及哈希在 F0_GATE.json 与父清单。六套真实初始张量均可复用。\n\nFP64 所有数学检查通过；FP32 逆变换误差、碰撞数和边界分列于 PRECISION、DUPLICATES、ARITHMETIC。36 次真实 TRAIN 梯度测试均通过，优化步数为零。资源预测见 RESOURCE_PREFLIGHT。\n")
    print("F0_PASS",flush=True)
if __name__=="__main__":main()
