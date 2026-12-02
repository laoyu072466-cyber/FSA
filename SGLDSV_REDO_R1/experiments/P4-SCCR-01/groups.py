"""G0 group membership, provenance and donor selection. No per-candidate labels consumed."""
import collections, random
from shared import *

def read_meta(split,src):
    q=[];cid=[];qt=[];tx=[];ans=[]
    with Path(src).open() as fd:
        for line in fd:
            r=json.loads(line)
            # Do not expose labels or reference answers to either membership algorithm.
            q.append(str(r["problem_id"]));cid.append(int(r["candidate_index"]));qt.append(th(r["problem"]))
            tx.append(th(r["solution_text"]));v=r.get("answer_key")
            ans.append("A"+th(str(v)) if v is not None and str(v).strip() else "U"+str(r["problem_id"])+"/"+str(r["candidate_index"]))
    q=np.array(q);cid=np.array(cid);bucket=collections.defaultdict(list)
    for i,qq in enumerate(q):bucket[str(qq)].append(i)
    reg={}
    for qq,ii in bucket.items():
        ii=sorted(ii,key=lambda i:int(cid[i]));check(cid[ii].tolist()==list(range(len(ii))) and len({qt[i] for i in ii})==1,"qid, unique local ID")
        reg[qq]=ii
    check((len(reg),len(q))==COUNTS[split],"candidate counts "+split)
    return dict(q=q,cid=cid,qt=qt,tx=tx,ans=ans,reg=reg)

def train_groups(d,b):
    rows=[];owners=[];ordinals=[];questions=sorted(b["reg"],key=int)
    for j,qq in enumerate(questions):
        ii=b["reg"][qq]
        for g in range(1 if len(ii)<8 else 8):
            selected=ii if len(ii)<8 else sorted(ii,key=lambda i:(key("SCCR-v51",d,qq,g,int(b["cid"][i])),int(b["cid"][i])))[:8]
            selected=sorted(selected,key=lambda i:int(b["cid"][i]))
            rows.append(selected+[-1]*(8-len(selected)));owners.append(j);ordinals.append(g)
    return np.array(rows,np.int32),np.array(owners,np.int32),np.array(questions),np.array(ordinals,np.int16)

def r9_groups(split,b,stored,old):
    is_test=split in POOLS
    rows=[];owners=[];questions=stored["questions"].astype(str);pmap={str(rec["problem_id"]):rec for rec in old["problems"]}
    check(set(pmap)==set(questions)==set(b["reg"]),"group source qids "+split)
    for oi,qq in enumerate(questions):
        ii=b["reg"][qq];v=pmap[qq];k=len(ii);check(v["candidate_count"]==k,"group K")
        rng=random.Random(2024+int(qq)*1000003+8*1009)
        listed=v["subsets"]["8"] if is_test else v["subsets_8"]
        check(len(listed)==50,"50 repeats")
        for g,group in enumerate(listed):
            zr=rng.sample(list(range(k)),min(8,k));check(zr==group and len(set(group))==len(group),"blind replay "+split)
            row=[ii[i] for i in group];row+= [-1]*(8-len(row))
            check(row==stored["plan"][oi,g].tolist(),"ordered summary vs R9 "+split)
            rows.append(row);owners.append(oi)
    return np.array(rows,np.int32),np.array(owners,np.int32),questions,np.tile(np.arange(50,dtype=np.int16),len(questions))

def duplicates(split,b,g):
    diag={"split":split,"questions":len(b["reg"]),"candidates":len(b["q"]),"groups":len(g)}
    for k in ("tx","ans"):
        shared=0;extra=0;affected=0
        for ii in b["reg"].values():
            v=collections.Counter(b[k][i] for i in ii);shared+=sum(n for n in v.values() if n>1);extra+=sum(n-1 for n in v.values());affected+=int(len(v)<len(ii))
        ngrp=0
        for row in g:
            vs=[b[k][i] for i in row if i>=0];ngrp+=int(len(set(vs))<len(vs))
        diag.update({k+"_questions_with_repeat":affected,k+"_candidates_in_repeat_classes":shared,k+"_repeat_excess":extra,k+"_groups_with_repeat":ngrp})
    diag["unparsed_answers"]=sum(k.startswith("U") for k in b["ans"])
    return diag

def donors(pool,b,train,g,owner,questions,ordinal):
    # The exact date-independent salt, eligible order, and matching fields are prelocked.
    rows=np.full((len(g),6),-1,np.int32);qindex=np.full(len(g),-1,np.int32)
    tq=sorted(train["reg"],key=int);imap={q:i for i,q in enumerate(tq)}
    sizes=(g>=0).sum(1);eligible={int(k):[q for q in tq if len(train["reg"][q])>=max(int(k)-2,0)] for k in np.unique(sizes)}
    by_k=collections.Counter();miss=0
    for ri,row in enumerate(g):
        k=int(sizes[ri]);need=k-2;qq=str(questions[owner[ri]]);tid=b["qt"][row[0]]
        if need<=0:continue
        pool_q=eligible[k]
        if not pool_q:miss+=1;continue
        start=int.from_bytes(key("SCCR-v51-DQ",SPLITS[pool],pool,qq,int(ordinal[ri]),k),"big")%len(pool_q)
        found=None
        for jj in range(len(pool_q)):
            aq=pool_q[(start+jj)%len(pool_q)];ii=train["reg"][aq]
            if aq!=qq and train["qt"][ii[0]]!=tid:found=aq;break
        if found is None:miss+=1;continue
        take=sorted(train["reg"][found],key=lambda i:(key("SCCR-v51-DC",SPLITS[pool],pool,qq,int(ordinal[ri]),k,found,int(train["cid"][i])),int(train["cid"][i])))[:need]
        check(len(set(take))==need and all(train["q"][i]==found and train["qt"][i]!=tid for i in take),"same distinct donor question")
        rows[ri,:need]=take;qindex[ri]=imap[found];by_k[k]+=1
    dest=array("DONORS/"+pool+".npz",source_train_row=rows,source_question_index=qindex,source_question_ids=np.array(tq))
    return dict(pool=pool,groups=len(g),covered=int((qindex>=0).sum()),missing=miss,unneeded=int((sizes==2).sum()),
           groups_by_k=dict(by_k),distinct_donor_questions=len(set(qindex[qindex>=0].tolist())),sha=ref(dest))

def main():
    cfg=locked();lock,sums=parent_sources();verified={};assets=[]
    for n,h in cfg["parent_manifests"].items():
        root=EX/n;f=root/"SHA256SUMS.txt";check(sha(f)==h,"parent "+n)
        lines=f.read_text().splitlines()
        for line in lines:
            hh,nm=line.split("  ",1);p=(root/nm).resolve()
            check(p.is_relative_to(root) and not (p.name.endswith(".mmap") or p.name=="hidden_states.npy"),"parent file scope")
            check(sha(p)==hh,"signed parent content "+str(p))
        verified[n]=dict(index=ref(f),files=len(lines))
    check(load(FDR/"COMPLETE.json")["status"]=="P4_FDR_01_VERIFIED" and load(FDR/"AUDIT.json")["status"]=="PASS","FDR completed")
    model=load(OLD/"PROTOCOL.json")["backbone"];check(model==cfg["backbone"],"frozen QM7 backbone")
    testfile=BASE/"analysis/frozen_subsets.json";devfile=RONE/"manifests/r9_e8_validation_subsets_seed2024.json"
    test=load(testfile);dev=load(devfile);testlock=load(BASE/"manifests/frozen_subsets.lock.json")
    step=EX/"AIJ-Task22-Pooling-Benchmark/frozen_configuration.json"
    check(sha(testfile)==cfg["test_r9_sha"]==testlock["sha256"] and sha(devfile)==cfg["dev_r9_sha"]==load(step)["provenance"]["sources"]["r9_sha256"],"original plans and locks")
    check(test["subset_seed"]==dev["seed"]==2024 and test["repeats"]==dev["repeats"]==50,"R9 protocol")
    starts={};groupinfo={};dup=[];sources={}
    for split,d in SPLITS.items():
        st=lock["splits"][split];src=pin(st["canonical"]);sp=pin(sums[split]);frozen=pin(st["frozen_binding"])
        assets.append(dict(split=split,kind="canonical",**ref(src)));assets.append(dict(split=split,kind="learned summaries",**ref(sp)));assets.append(dict(split=split,kind="archived row binding",**ref(frozen)))
        b=read_meta(split,src);starts[split]=b;columns=["problem_id","candidate_index","offsets"]+([] if split.endswith("_train") else ["questions","owner","plan"])
        binding=read_cols(frozen,columns);sb=read_cols(sp,columns)
        check(all(np.array_equal(binding[k],sb[k]) for k in columns),"summary identity "+split)
        check(np.array_equal(b["q"],binding["problem_id"].astype(str)) and np.array_equal(b["cid"],binding["candidate_index"]) and
              len(binding["offsets"])==len(b["q"])+1 and (np.diff(binding["offsets"])>0).all(),"candidate binding "+split)
        if split.endswith("_train"):g,ow,qs,ords=train_groups(d,b);scope="TRAIN_SHA256"
        else:
            db=test["datasets"][POOLS[split]] if split in POOLS else dev["datasets"][d]
            g,ow,qs,ords=r9_groups(split,b,binding,db);scope="frozen_R9"
            if split not in POOLS:
                with np.load(pin(lock["pair_archives"][d]),allow_pickle=False) as orig:check(np.array_equal(g.reshape(-1,50,8),orig["plan"]),"DEV training archive plan")
        for j in range(len(g)):
            valid=g[j][g[j]>=0]
            check(len(valid)==len(set(valid.tolist())) and (valid<len(b["q"])).all() and np.all(b["q"][valid]==qs[ow[j]]),"group ID/visibility")
        sizes=(g>=0).sum(1);hs,hn=np.unique(sizes,return_counts=True);qgroup=collections.Counter(np.bincount(ow,minlength=len(qs)).tolist())
        groupref=ref(array("GROUPS/"+split+".npz",members=g,owner=ow,questions=qs,ordinal=ords,candidate_question=b["q"],candidate_index=b["cid"]))
        groupinfo[split]=dict(split=split,kind=scope,questions=len(qs),groups=len(g),candidates=len(b["q"]),group=groupref,
                  K={str(int(k)):int(v) for k,v in zip(hs,hn)},groups_per_question=dict(qgroup),duplicated_groups_retained=sum(len(z)-len({tuple(sorted(a[a>=0].tolist())) for a in z}) for z in np.split(g,np.cumsum(np.bincount(ow))[:-1])),
                  identical_ordered_members=len(g) if scope=="frozen_R9" else None)
        dup.append(duplicates(split,b,g));sources[split]=dict(canonical=ref(src),summary=ref(sp),binding=ref(frozen))
        print("GROUPS_ONLY",split,len(g),flush=True)
    check(sum(x["groups"] for k,x in groupinfo.items() if k in POOLS)==118250,"R9 total")
    save("GROUP_MANIFEST.json",dict(status="MEMBERS_SEALED_WITHOUT_LABELS",sources=sources,records=groupinfo,model=model,parent_seals=verified,
         provenance={str(f):ref(f) for f in (testfile,devfile,BASE/"manifests/frozen_subsets.lock.json",BASE/"vfrm/evaluate.py",BASE/"vfrm/data.py",BASE/"vfrm/sc_grouping.py",step)}))
    # Donors also use only the ID/text identity table. TEST/DEV labels still unopened here.
    gens={name:load(DATA/path/"gen_stats.json") for name,path in [("gsm8k","gsm8k_gen"),("svamp","svamp_gen"),("math","math_gen7b")]}
    rec=[]
    for pool,pd in POOLS.items():
        d=SPLITS[pool];g=read_cols(groupinfo[pool]["group"]["path"],["members","owner","questions","ordinal"])
        match={k:gens[pd].get(k)==gens[d].get(k) and gens[d].get(k) is not None for k in ["model","n_samples","sampling","seed"]}
        drow=donors(pool,starts[pool],starts[d+"_train"],g["members"],g["owner"],g["questions"],g["ordinal"])
        drow.update(source_domain=d,generation_fields_match=match,field_granularity="archived dataset/run config; no individual candidate configuration ID");rec.append(drow)
    table("DUPLICATE_COVERAGE.csv",dup);table("ASSET_MANIFEST.csv",assets)
    save("DONOR_MANIFEST.json",dict(status="LABEL_BLIND_ID_PLAN_ONLY",condition="fixed source TRAIN donor bank, no phenotype or score supplied",pools=rec,gen_files={str(DATA/p/"gen_stats.json"):ref(DATA/p/"gen_stats.json") for p in ["gsm8k_gen","svamp_gen","math_gen7b"]}))
    save("MEMBERSHIP_SEAL.json",dict(group=ref(ROOT/"GROUP_MANIFEST.json"),donor=ref(ROOT/"DONOR_MANIFEST.json"),protocol=ref(ROOT/"PRELOCK.json"),code=ref(ROOT/"CODE_LOCK.json"),test_labels_used_for_membership=0))
if __name__=="__main__":main()
