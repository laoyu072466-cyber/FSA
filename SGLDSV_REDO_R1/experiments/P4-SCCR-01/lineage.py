"""After membership seal: read-only forensic strata on already fixed membership. No group writes."""
import collections
import re
from shared import *

def iterate(path):
    with Path(path).open() as f:
        for line in f:yield json.loads(line)
def signature(y):
    return "mixed" if len(y)>1 else "all_correct" if 1 in y else "all_wrong" if 0 in y else "empty"
def source_groups(f,typ):
    ans={}
    for r in iterate(f):
        pid=str(r["problem_id"]);prompt=th(r["problem"]);tx=th(r["solution_text"])
        b=ans.setdefault((pid,prompt),[])
        fmt=bool(re.search(r"\\boxed\s*\{",r["solution_text"])) if typ=="math" else "####" in r["solution_text"]
        b.append((tx,int(r["label"]),fmt))
    return ans

def test_pool(pool,pd,rawsrc,final,canonical):
    original=source_groups(rawsrc,pd);frozen=source_groups(final,pd);canon=source_groups(canonical,pd)
    check(list(frozen)==list(canon) and all(frozen[k]==canon[k] for k in frozen),"prepared vs canonical text/labels, per-question order "+pool)
    by_prompt=collections.defaultdict(list)
    for k in original:by_prompt[k[1]].append(k)
    pairs={};issues=[];used=set()
    for fkey,records in frozen.items():
        ds=collections.Counter(z[0] for z in records)
        options=[k for k in by_prompt[fkey[1]] if not(ds-collections.Counter(z[0] for z in original[k]))]
        if fkey in options: chosen=fkey
        elif len(options)==1:chosen=options[0]
        else:issues.append({"final_id":fkey[0],"matching_raw_question_count":len(options)});continue
        if chosen in used:issues.append({"final_id":fkey[0],"matching_raw_question_count":len(options),"ambiguous_reuse":True});continue
        used.add(chosen);pairs[chosen]=fkey
    strata=[];summary=collections.Counter();formats=collections.Counter();cross=collections.Counter()
    for k,data in original.items():
        retained=k in pairs;matched=frozen[pairs[k]] if retained else []
        left=collections.Counter(a[0] for a in matched);group=[];flat_raw=collections.Counter(a[0] for a in data)
        ambiguous=sum(n for tx,n in left.items() if 0<n<flat_raw[tx] and flat_raw[tx]>1)
        for tx,y,fmt in data:
            keep=left[tx]>0
            if keep:left[tx]-=1
            group.append(keep);formats[(retained,fmt,keep)]+=1
        allraw=signature({a[1] for a in data});marked=signature({a[1] for a in data if a[2]})
        retained_type=signature({a[1] for a in matched})
        cross[(retained,allraw,marked,retained_type)]+=1
        drop_in_q=len(data)-len(matched) if retained else 0
        strata.append(dict(pool=pool,original_question_id=k[0],prompt_sha256=k[1],frozen_question_id=pairs[k][0] if retained else "",
                    retained_question=retained,raw_candidates=len(data),retained_candidates=len(matched),raw_label_status=allraw,
                    literal_format_status=marked,retained_label_status=retained_type,identical_text_partial_multiset_ambiguity=ambiguous))
        summary.update(dict(raw_questions=1,raw_candidates=len(data),matched_questions=int(retained),matched_candidates=len(matched),
             removed_questions=int(not retained),matched_question_dropped_candidates=drop_in_q,removed_question_raw_candidates=len(data) if not retained else 0,
             retained_mixed_questions=int(retained and retained_type=="mixed"),changed_numeric_question_id=int(retained and k[0]!=pairs[k][0]),
             candidate_attribution_ambiguity=ambiguous))
    summary.update({"unresolved_final_questions":len(issues),"final_questions":len(frozen),"final_candidates":sum(map(len,frozen.values()))})
    return dict(pool=pool,**summary),strata,[dict(pool=pool,retained_question=a,literal_format=b,retained_candidate=c,count=n) for (a,b,c),n in sorted(formats.items())],[
        dict(pool=pool,retained_question=a,all_raw_label_status=b,literal_format_label_status=c,final_label_status=d,questions=n) for (a,b,c,d),n in sorted(cross.items())],issues

def main():
    locked();m=load(ROOT/"MEMBERSHIP_SEAL.json")
    for n in ("group","donor","code","protocol"):pin(m[n])
    sig_before=sha(ROOT/"MEMBERSHIP_SEAL.json");groups=load(pin(m["group"]));ss=groups["sources"]
    labelchecks=[]
    for sp,rr in ss.items():
        with np.load(rr["binding"]["path"],allow_pickle=False) as b,np.load(rr["summary"]["path"],allow_pickle=False) as z:
            y=b['labels'];y2=z['labels']
        c=np.fromiter((int(row["label"]) for row in iterate(rr["canonical"]["path"])),dtype=y.dtype,count=len(y))
        check(np.array_equal(y,c) and np.array_equal(y,y2) and np.isin(y,[0,1]).all(),"frozen label identity "+sp)
        labelchecks.append(dict(split=sp,rows=len(y),label_array_sha=ah(y),passed=True))
    summary=[];states=[];formats=[];qinfo=[];issues={};provenance=[]
    manifest=load(BASE/"manifests/canonical_data_manifest.json");approved={str(v["path"]):v["sha256"] for v in manifest["source_files"]}
    for pool,pd in POOLS.items():
        parent=DATA/{"gsm8k":"gsm8k_gen","svamp":"svamp_gen","math":"math_gen7b"}[pd]
        raw=parent/("raw_test_full.jsonl" if pd=="gsm8k" else "raw_test.jsonl");final=parent/"test.jsonl";canonical=ss[pool]["canonical"]
        for kind,p in [("raw_generation",raw),("prepared_test",final),("immutable_canonical",Path(canonical["path"]))]:
            rr=ref(p)
            if str(p) in approved:check(rr["sha256"]==approved[str(p)],"historical input integrity "+str(p))
            provenance.append(dict(pool=pool,kind=kind,**rr,historical_manifest_hash=approved.get(str(p),canonical["sha256"] if kind=="immutable_canonical" else "")))
        sr,qr,fr,cr,ir=test_pool(pool,pd,raw,final,canonical["path"])
        summary.append(sr);states+=cr;formats+=fr;qinfo+=qr;issues[pool]=ir
    prov=BASE/"manifests/provenance"
    for p in [prov/"gsm8k_prep_stats_filter_summary.json",prov/"wo02_provenance_manifest.json",prov/"wo03_math_prepare_filter_summary.json",prov/"wo03_math_prepare_summary.json",BASE/"analysis/canonical_report.json",BASE/"manifests/canonical_data_manifest.json"]:
        provenance.append(dict(pool="source_audit",kind="historical_evidence",**ref(p),historical_manifest_hash=""))
    ma=load(prov/"wo03_math_prepare_filter_summary.json");gs=load(prov/"gsm8k_prep_stats_filter_summary.json")
    check(sha(ma["source_path"])==ma["source_sha256"]==ma["copied_sha256"]==sha(prov/"wo03_math_prepare_summary.json"),"MATH documented filter")
    check(sha(gs["source_path"])==gs["source_sha256"] and sha(prov/"gsm8k_prep_stats_filter_summary.json")==load(prov/"wo02_provenance_manifest.json")["prep_stats_filter_summary"]["copy_sha256"],"GSM provenance")
    math=load(prov/"wo03_math_prepare_summary.json")
    check(math["mixed_filter"]["raw_test"]==dict(n_problems_after_dirty=500,n_mixed=340,n_all_correct=29,n_all_wrong=131) and math["splits"]["test"]["n_candidates"]==4174,"historic MATH sieve")
    preliminary=gs["selected_fields"]["raw_test"];check(preliminary["n_raw_problems"]==500 and preliminary["after_mixed_filter"]["n_mixed_problems_kept"]==428,"GSM initial subset")
    for name,data in [("LABEL_IDENTITY",labelchecks),("RETENTION_COUNTS",summary),("RETENTION_STRATA",states),("RETENTION_FORMAT",formats),("RETENTION_BY_QUESTION",qinfo),("LINEAGE_SOURCES",provenance)]:table(name+".csv",data)
    save("RETENTION_EVIDENCE.json",dict(math_record=math["mixed_filter"]["raw_test"],math_dirty_rule=math["dirty_filter"],gsm_first_500=preliminary,
        gsm_full_rule_documentation="The 500-question preparation log alone does not establish the same historical implementation for all 1319.",
        svamp_rule_documentation="Canonical source and raw/final membership available; no per-step preparation receipt in the identified SVAMP source directory.",
        observed_retention=summary,unmatched=issues,forensic_strata="already fixed membership, raw/format/retained label distribution, no model predictions",
        before_membership_receipt_sha=sig_before,after_membership_receipt_sha=sha(ROOT/"MEMBERSHIP_SEAL.json")))
    check(sig_before==sha(ROOT/"MEMBERSHIP_SEAL.json"),"immutable groups")
if __name__=="__main__":main()
