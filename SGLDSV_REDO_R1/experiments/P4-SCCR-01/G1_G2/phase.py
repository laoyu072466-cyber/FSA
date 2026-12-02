"""Serial stage supervisor, separate per-phase receipts and a shared project size cap."""
import fcntl, os, resource, signal, subprocess, sys, time
import hashlib,json
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
HERE=Path(__file__).resolve().parent
G0=HERE.parent
def check(b,m):
    if not b:raise RuntimeError(m)
def sha(f):
    with Path(f).open("rb") as h:return hashlib.file_digest(h,"sha256").hexdigest()
def load(f):return json.loads(Path(f).read_text())
def path(n):
    f=(HERE/n).resolve();check(f.is_relative_to(HERE),"outside continuation");f.parent.mkdir(parents=True,exist_ok=True);return f
def save(n,d):
    f=path(n);t=f.with_suffix(f.suffix+".partial");t.write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+"\n");t.replace(f);return f
def ref(f):
    f=Path(f);return dict(path=str(f),bytes=f.stat().st_size,sha256=sha(f))
def pin(r):
    f=Path(r["path"]);check(sha(f)==r["sha256"],"SHA "+str(f));return f
def clock():return datetime.now(ZoneInfo("Asia/Taipei")).isoformat(timespec="seconds")
def lock(which="G1_CODE_LOCK.json"):
    cfg=load(HERE/"PRELOCK.json")
    for n,h in load(HERE/which).items():check(sha(HERE/n)==h,"stage lock "+n)
    for n,h in cfg["g0_files"].items():check(sha(G0/n)==h,"G0 file "+n)
    return cfg
def g0refs():
    rec=load(G0/"MEMBERSHIP_SEAL.json");return load(pin(rec["group"])),load(pin(rec["donor"]))

def size():return sum(f.stat().st_size for f in G0.rglob("*") if f.is_file())
def runstage(file):
    env=dict(os.environ,CUDA_VISIBLE_DEVICES="-1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",PYTHONDONTWRITEBYTECODE="1",PYTHONUNBUFFERED="1")
    t=time.monotonic();maxrss=0
    log=path("LOGS/"+file+".log")
    with log.open("x") as h:
        p=subprocess.Popen([sys.executable,"-Bu",str(HERE/file)],cwd=HERE,env=env,stdout=h,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            while p.poll() is None:
                try:
                    st=(Path("/proc")/str(p.pid)/"status").read_text()
                    maxrss=max(maxrss,max([int(l.split()[1]) for l in st.splitlines() if l.startswith("VmHWM:")]+[0]))
                except FileNotFoundError:pass
                check(size()<2**30,"project additional output >=1GiB");time.sleep(.55)
        except BaseException:
            if p.poll() is None:os.killpg(p.pid,signal.SIGTERM);p.wait()
            raise
    check(p.returncode==0,file+" stopped: "+" | ".join(log.read_text().splitlines()[-5:]))
    ru=resource.getrusage(resource.RUSAGE_CHILDREN)
    ret=dict(script=file,wall_seconds=time.monotonic()-t,process_peak_rss_kib=maxrss,children_highwater_rss_kib=ru.ru_maxrss,project_bytes=size(),end=clock())
    save("STAGES/"+file+".json",ret);print("STAGE_SEALED",file,flush=True);return ret
def resume_gate():
    cfg=lock()
    man=G0/"SHA256SUMS.txt";entries=man.read_text().splitlines()
    for l in entries:
        h,n=l.split("  ",1);check(sha(G0/n)==h,"G0 digest "+n)
    c=load(G0/"COMPLETE.json");rr=load(G0/"G0_REPLAY.json");check(c["status"]=="G0_COMPLETE_HOLD_FOR_GROUP_REVIEW" and c["fits"]==0 and rr["test_R9_groups"]==rr["donor_groups"]==118250,"G0 handoff verified")
    gr,do=g0refs()
    for name,meta in gr["sources"].items():
        for key in ("canonical","binding","summary"):pin(meta[key])
    for r in gr["records"].values():pin(r["group"])
    for r in do["pools"]:pin(r["sha"])
    f=load(G0/"CAPACITY.json");m=Path("/sys/fs/cgroup")
    cap=int((m/"memory.max").read_text());stat={s.split()[0]:int(s.split()[1]) for s in (m/"memory.stat").read_text().splitlines()}
    w=int((m/"memory.current").read_text())-stat["file"]
    # Parent G0 and FDR observations; do not reload any raw hidden-state caches.
    previous=load(G0/"RESOURCE_LEDGER.json")["peak_rss_kib"]*1024
    est=w+int(previous*1.35)+128*2**20
    check((m/"cpu.max").read_text().split()==["50000","100000"] and cap==2**31 and est<cap,"CPU or memory headroom")
    save("RESUME_GATE.json",dict(status="PASS",G0_manifest=ref(man),hashed_G0_files=len(entries),membership=ref(G0/"MEMBERSHIP_SEAL.json"),
          R9=rr["test_R9_groups"],donor_replayed=rr["donor_groups"],cpu_quota=.5,memory_limit=cap,projected_nonfile_bytes=est,no_wall_cap=True,
          max_output_bytes=2**30,approval="G0 scientific review accepted. Same official pools and R9. Authorized G1 and G2.",start=clock()))
if __name__=="__main__":
    with path("g1.lock").open("a") as hold:
        fcntl.flock(hold,fcntl.LOCK_EX|fcntl.LOCK_NB)
        check(not any((HERE/n).exists() for n in ("G1_START.json","TRAINING_COMPLETE.json","G1_STOP.json")),"existing G1 run")
        try:
            save("G1_START.json",dict(start=clock(),controller_pid=os.getpid()));resume_gate();runstage("fit.py")
        except BaseException as e:
            save("G1_STOP.json",dict(reason=str(e),end=clock(),existing_fit_receipts=len(list((HERE/"FITS").glob("*/*/*/receipt.json")))));raise
