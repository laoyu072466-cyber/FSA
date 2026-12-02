"""Independent membership replay; no TEST labels, predictions, training or optimizer."""
from collections import defaultdict
from hashlib import sha256
import random
from shared import *

def rank(text):return sha256(text.encode("utf-8")).digest()
def main():
    locked();sel=load(ROOT/"MEMBERSHIP_SEAL.json");g=load(pin(sel["group"]))["records"];don=load(pin(sel["donor"]))
    src,_=parent_sources();results=[];alltxt={}
    for sp in SPLITS:
        meta=src["splits"][sp]["canonical"]["path"];prompt={}
        with open(meta) as f:
            for line in f:
                row=json.loads(line);prompt[str(row["problem_id"])]=row["problem"]
        alltxt[sp]=prompt
        with np.load(pin(g[sp]["group"]),allow_pickle=False) as data:
            qi=data["questions"];ow=data["owner"];idx=data["candidate_index"];rawq=data["candidate_question"];p=data["members"];o=data["ordinal"]
            idmap=defaultdict(dict)
            for i,(q,c) in enumerate(zip(rawq,idx)):idmap[str(q)][int(c)]=i
            successes=0;duplicate_id=0;outside=0
            for qidx,q in enumerate(qi):
                candidates=idmap[str(q)];nums=sorted(candidates);rng=random.Random(int(q)*1000003+1009*8+2024)
                for i in np.flatnonzero(ow==qidx):
                    if sp.endswith("_train"):
                        pre=f"SCCR-v51|{SPLITS[sp]}|{q}|{int(o[i])}|"
                        exp=nums if len(nums)<8 else sorted(sorted(nums,key=lambda j:rank(pre+str(j)))[:8])
                    else:exp=rng.sample(nums,min(8,len(nums)))
                    seen=[int(ix) for ix in p[i] if ix>=0]
                    check(seen==[candidates[j] for j in exp],"independent ordered plan")
                    duplicate_id+=len(seen)-len(set(seen));outside+=sum(str(rawq[v])!=str(q) for v in seen);successes+=1
            results.append(dict(split=sp,verified_groups=successes,duplicate_member_ids=duplicate_id,group_outside_candidates=outside,donor_groups_verified=0,donor_errors=0))
    for drec in don["pools"]:
        pool=drec["pool"];d=SPLITS[pool];bank=d+"_train"
        p=read_cols(pin(g[pool]["group"]),["members","owner","ordinal","questions"])
        srcrows=read_cols(pin(g[bank]["group"]),["candidate_question","candidate_index"])
        dd=read_cols(pin(drec["sha"]),["source_train_row","source_question_index","source_question_ids"])
        bankids=defaultdict(list)
        for i,(q,j) in enumerate(zip(srcrows["candidate_question"],srcrows["candidate_index"])):bankids[str(q)].append((int(j),i))
        sortedbank=sorted(bankids,key=int);keys={k:[u for u in sortedbank if len(bankids[u])>=k-2] for k in range(2,9)}
        n=0
        for ir,row in enumerate(p["members"]):
            q=str(p["questions"][p["owner"][ir]]);k=int((row>=0).sum());ordinal=int(p["ordinal"][ir]);ids=keys[k]
            if k<=2:continue
            pos=int(rank(f"SCCR-v51-DQ|{d}|{pool}|{q}|{ordinal}|{k}").hex(),16)%len(ids) if ids else 0
            eligible=next((ids[(pos+j)%len(ids)] for j in range(len(ids)) if ids[(pos+j)%len(ids)]!=q and alltxt[bank][ids[(pos+j)%len(ids)]]!=alltxt[pool][q]),None)
            actual=dd["source_train_row"][ir];live=actual[actual>=0].tolist()
            if eligible is None:check(not live,"unavailable donor");continue
            expected=sorted(bankids[eligible],key=lambda t:rank(f"SCCR-v51-DC|{d}|{pool}|{q}|{ordinal}|{k}|{eligible}|{t[0]}"))[:k-2]
            check(live==[b for _,b in expected] and str(dd["source_question_ids"][dd["source_question_index"][ir]])==eligible,"independent donor")
            n+=1
        next(rr for rr in results if rr["split"]==pool)["donor_groups_verified"]=n
    table("INDEPENDENT_MEMBERSHIP.csv",results)
    save("G0_REPLAY.json",dict(status="PASS",all_ordered_members=True,groups=sum(r["verified_groups"] for r in results),
             test_R9_groups=sum(r["verified_groups"] for r in results if r["split"] in POOLS),
             donor_groups=sum(r["donor_groups_verified"] for r in results),test_labels_read=0,score_replay_not_applicable=True))
if __name__=="__main__":main()
