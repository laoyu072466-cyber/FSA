"""Raw target predictions and vote choices. No test labels used in this stage."""
from trial import *
def fits():
    seal=load(HERE/"FIT_SEAL.json");check(seal["status"]=="ALL_24_LOCKED_BEFORE_TARGET" and seal["heads"]==24,"fit gate")
    for k in ("code","prelock","training","evaluation_contract","G0_membership","group_manifest","donor_manifest"):pin(seal[k])
    return {(v["domain"],v["seed"],v["arm"]):v for v in seal["sources"]}
def answer_ids(pool,b):
    gr,_=g0refs();src=pin(gr["sources"][pool]["canonical"])
    keys={};codes=[];unparsed=0
    with src.open() as f:
        for i,line in enumerate(f):
            row=json.loads(line);q=str(row["problem_id"]);cid=int(row["candidate_index"])
            check(q==str(b["candidate_question"][i]) and cid==int(b["candidate_index"][i]),"answer key binding")
            ans=row.get("answer_key");ok=ans is not None and bool(str(ans).strip())
            key=("parsed",str(ans)) if ok else ("unparsed",q,cid)
            if not ok:unparsed+=1
            if key not in keys:keys[key]=len(keys)
            codes.append(keys[key])
    check(len(codes)==len(b["candidate_index"]),"answer keys for all candidates")
    return np.array(codes,np.int32),unparsed
def vote(g,codes,cids):
    ok=g>=0;ix=np.maximum(g,0);k=codes[ix];same=(k[:,:,None]==k[:,None,:]) & ok[:,None,:] & ok[:,:,None]
    counts=same.sum(2);tie=(counts==counts.max(1,keepdims=True)) & ok
    winner=np.argmin(np.where(tie,cids[ix],np.iinfo(np.int64).max),axis=1)
    # Number of distinct answers tied for first, counted once per answer class.
    leaders=tie & ~np.tril(same,k=-1).any(2)
    return dict(choice=g[np.arange(len(g)),winner].astype(np.int32),answer_repeat=counts.max(1)>1,leader_answer_ties=leaders.sum(1).astype(np.int8))
@torch.inference_mode()
def donor_scores(param,X,src,g,donor):
    z0=score_groups("Q",[param[0][:2144]],X,g)
    dval=np.full_like(z0,np.nan);_,_,aa=native.maps("R",param)
    xt=torch.from_numpy(X);source=torch.from_numpy(src)
    for i in range(0,len(g),128):
        row=g[i:i+128];bank=donor[i:i+len(row)]
        valid=row>=0;k=valid.sum(1);n_d=(bank>=0).sum(1)
        present=(n_d==np.maximum(k-2,0));ix=np.maximum(row,0)
        z=xt[ix];ds=(source[np.maximum(bank,0)]*torch.from_numpy((bank>=0)[:,:,None])).sum(1)
        addon=((z@aa)*ds[:,None]).sum(2).numpy()/np.maximum(k-1,1)[:,None]
        val=z0[i:i+len(row)]+addon
        val[~valid | ~present[:,None]]=np.nan
        dval[i:i+len(row)]=val
    return z0,dval
def main():
    lock("CODE_LOCK.json");hist.setup_torch();selected=fits();_,don=g0refs()
    records=[]
    for pool in POOLS:
        d=SPLITS[pool];b=members(pool);g=b["members"];fp=full_plan(b);dr=next(v for v in don["pools"] if v["pool"]==pool)
        bank=read_cols(pin(dr["sha"]),["source_train_row"])["source_train_row"];codes,unparsed=answer_ids(pool,b)
        v=vote(g,codes,b["candidate_index"]);items=dict(r9_members=g,r9_owner=b["owner"],full_members=fp,questions=b["questions"],
                    candidate_question=b["candidate_question"],candidate_index=b["candidate_index"],ordinal=b["ordinal"],answer_codes=codes,**v)
        for s in SEEDS:
            x=standardized(pool,s);source=standardized(d+"_train",s)
            for arm in ARMS:
                rr=selected[d,s,arm];p=toparams(arm,pin(rr["weights"]))
                items[f"r9/{arm}/{s}"]=score_groups(arm,p,x,g)
                items[f"full/{arm}/{s}"]=score_groups(arm,p,x,fp)
                if arm=="R":
                    z,dd=donor_scores(p,x,source,g,bank)
                    items[f"r9/Z/{s}"]=z;items[f"r9/D/{s}"]=dd
                    check(np.isfinite(dd[g>=0]).all() if dr["missing"]==0 else True,"donor scores where G0 had full coverage")
        f=arrays("RAW/"+pool+".npz",items)
        records.append(dict(pool=pool,groups=len(g),candidates=len(codes),questions=len(fp),arm_source_streams_per_scope=12,unparsed=unparsed,
                 tied_majority_answer_groups=int((v["leader_answer_ties"]>1).sum()),donor_missing=dr["missing"],file=ref(f)))
        print("SEALED_RAW_POOL",pool,len(g),flush=True)
    save("TARGET_SEAL.json",dict(status="PREDICTIONS_LOCKED_BEFORE_LABEL_ANALYSIS",fit_seal=ref(HERE/"FIT_SEAL.json"),
         raw=records,R9_arm_streams=36,full_question_arm_streams=36,additional_ZD_R9_streams=18,majority_choice_streams=3,
         R9_groups=sum(r["groups"] for r in records),time=clock()))
if __name__=="__main__":main()
