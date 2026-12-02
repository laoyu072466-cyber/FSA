"""G2 starts once, after G1. Frozen scientific files are never overwritten."""
from phase import *
from statistics import median

def ledger():
    stages=[load(HERE/"STAGES"/(n+".json")) for n in ("fit.py","seal_fits.py","predict.py","analysis.py","audit.py")]
    st=(Path("/sys/fs/cgroup")/"cpu.stat").read_text().splitlines()
    return dict(cpu_cores=.5,memory_cgroup_bytes=2**31,project_limit_bytes=2**30,wall_cap_seconds=None,gpu_seconds=0,
                new_candidates=0,backbone_forwards=0,frontend_fits=0,raw_hidden_bytes_read=0,tail_fits=24,
                start=load(HERE/"G1_START.json")["start"],numeric_end=stages[-1]["end"],stages=stages,
                stage_wall_seconds=sum(r["wall_seconds"] for r in stages),peak_child_rss_kib=max(max(r["process_peak_rss_kib"],r["children_highwater_rss_kib"]) for r in stages),
                project_tree_bytes_before_report=size(),g2_cpu_user_sys_seconds=resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime+resource.getrusage(resource.RUSAGE_CHILDREN).ru_stime,
                cgroup_cpu_stat_at_finish=st,g0_ledger=ref(G0/"RESOURCE_LEDGER.json"))

def seal():
    excludes={"COMPLETE.json","SHA256SUMS.txt","RUN_G1.log","RUN_G2.log","g1.lock","g2.lock"}
    files=[f for f in sorted(HERE.rglob("*")) if f.is_file() and str(f.relative_to(HERE)) not in excludes and "__pycache__" not in f.parts]
    check(not any(".partial" in f.name for f in files),"incomplete writes")
    ix=path("SHA256SUMS.txt")
    with ix.open("x") as out:
        for f in files:out.write(sha(f)+"  "+str(f.relative_to(HERE))+"\n")
    for l in ix.read_text().splitlines():
        h,n=l.split("  ",1);check(sha(HERE/n)==h,"final SHA "+n)
    for l in (G0/"SHA256SUMS.txt").read_text().splitlines():
        h,n=l.split("  ",1);check(sha(G0/n)==h,"G0 immutability "+n)
    for n in ("g1","g2"):check((HERE/(n+".lock")).exists(),"stage receipt")
    tr=load(HERE/"TRAINING_COMPLETE.json");au=load(HERE/"INDEPENDENT_REPLAY.json");de=load(HERE/"DECISIONS.json")
    check(au["status"]=="PASS" and len(de["primary"])==9 and len(de["mechanism"])==6 and size()+8192<2**30,"G2 finish")
    save("COMPLETE.json",dict(status="SCCR_V51_G1_G2_COMPLETE_STOP",finish=clock(),fits=24,failed_fit_technical=tr["failed_technical"],
                primary=9,mechanism=6,independent=au["status"],adopted_pools=de["adopted"],manifest=ref(ix),hashed_files=len(files),
                raw=ref(HERE/"TARGET_SEAL.json"),report=ref(HERE/"P4_SCCR_01_REPORT.md"),handover=ref(HERE/"HANDOVER.md"),
                project_bytes_before_receipt=size(),previous_G0_index=ref(G0/"SHA256SUMS.txt"),stop_after=True))
    print("SCCR_V51_G1_G2_COMPLETE_STOP",flush=True)

if __name__=="__main__":
    with path("g2.lock").open("a") as hold:
        fcntl.flock(hold,fcntl.LOCK_EX|fcntl.LOCK_NB)
        check(not any((HERE/n).exists() for n in ("G2_START.json","G2_STOP.json","COMPLETE.json")),"G2 once only")
        check((HERE/"TRAINING_COMPLETE.json").exists() and (HERE/"STAGES/fit.py.json").exists(),"G1 stage closed")
        lock("CODE_LOCK.json")
        try:
            save("G2_START.json",dict(start=clock(),controller_pid=os.getpid()))
            for script in ("seal_fits.py","predict.py","analysis.py","audit.py"):runstage(script)
            save("RESOURCE_LEDGER.json",ledger());runstage("render.py");seal()
        except BaseException as exc:
            save("G2_STOP.json",dict(reason=str(exc),end=clock()));raise
