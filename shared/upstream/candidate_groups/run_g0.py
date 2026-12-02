"""One-shot G0 controller. The stage allowlist contains no fit or test-scoring entry."""
import fcntl, os, platform, resource, signal, subprocess, sys, time
from datetime import datetime
from zoneinfo import ZoneInfo
from shared import *

def now():return datetime.now(ZoneInfo("Asia/Taipei")).isoformat(timespec="seconds")
def disk():return sum(p.stat().st_size for p in ROOT.rglob("*") if p.is_file())
def run():
    cfg=locked();start=time.monotonic();cg=Path("/sys/fs/cgroup")
    stat=lambda n:int((cg/n).read_text().strip())
    quota=(cg/"cpu.max").read_text().split();cores=int(quota[0])/int(quota[1]);cap=stat("memory.max");mem={p.split()[0]:int(p.split()[1]) for p in (cg/"memory.stat").read_text().splitlines()}
    baseline=stat("memory.current")-mem["file"];peak=load(FDR/"RESOURCE_LEDGER.json")["max_stage_rss_kib"]*1024
    conservative=int(baseline+peak*1.30+128*2**20)
    save("START.json",dict(taipei=now(),scope="G0_ONLY",cpu_cores=cores,memory_cap_bytes=cap,output_cap_bytes=2**30,wall_cap_s=None))
    env=dict(os.environ,CUDA_VISIBLE_DEVICES="-1",OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1",PYTHONDONTWRITEBYTECODE="1",PYTHONUNBUFFERED="1")
    stages=[];pidstats=[]
    def stage(n):
        tic=time.monotonic();peakrss=0
        with out("logs/"+n+".log").open("xb") as log:
            p=subprocess.Popen([sys.executable,"-Bu",str(ROOT/n)],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            try:
                while p.poll() is None:
                    f=Path("/proc")/str(p.pid)/"status"
                    try:
                        lines=f.read_text().splitlines();peakrss=max(peakrss,max([int(l.split()[1]) for l in lines if l.startswith("VmHWM:")]+[0]))
                    except FileNotFoundError:pass
                    check(disk()<2**30,"1GiB project output")
                    time.sleep(.35)
            except BaseException:
                if p.poll() is None:os.killpg(p.pid,signal.SIGTERM);p.wait()
                raise
        check(p.returncode==0,n+" | "+" | ".join((ROOT/"logs"/(n+".log")).read_text().splitlines()[-5:]))
        ru=resource.getrusage(resource.RUSAGE_CHILDREN)
        stages.append(dict(stage=n,wall_s=time.monotonic()-tic,stage_sample_peak_rss_kib=peakrss,children_highwater_rss_kib=ru.ru_maxrss,
                    cumulative_cpu_user_s=ru.ru_utime,cumulative_cpu_system_s=ru.ru_stime))
        save("STAGE_STATUS.json",dict(completed=stages,elapsed_s=time.monotonic()-start))
        print("G0_STAGE_PASS",n,flush=True)
    try:
        save("CAPACITY.json",dict(cpu_cores=cores,memory_bytes=cap,baseline_nonfile_bytes=baseline,previous_FDR_peak_rss_bytes=peak,
             projected_nonfile_total_bytes=conservative,headroom_bytes=cap-conservative,wall_limit_s=None,output_limit_bytes=2**30,
             formula="other nonfile + 1.30 x previous FDR child RSS + 128MiB system margin"))
        check(cores==.5 and cap==2**31 and conservative<cap,"cgroup capacity criterion")
        for n in ("groups.py","lineage.py","numerics.py","check_groups.py","resources.py"):stage(n)
        save("RESOURCE_LEDGER.json",dict(scope="G0 only",numeric_wall_s=time.monotonic()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
             bytes_before_report=disk(),stages=list(stages),actual_training_steps=0,fits=0,target_model_score_streams=0,gpu_s=0,backbone_forward=0,
             new_candidates=0,frontend_calls=0,raw_hidden_bytes_read=0,cap=load(ROOT/"CAPACITY.json"),engineering_notes=[
             "Read-only environment survey found no SciPy in the selected Python. G0 needed only NumPy/PyTorch; no package installation or change to the prescribed G1 solver method.",
             "G0 scope superseded the earlier conditional authorization for G1/G2 following the MATH mixed-filter evidence."]))
        stage("render.py")
        files=sorted(p for p in ROOT.rglob("*") if p.is_file() and p.name not in ("RUN.log","run.lock","SHA256SUMS.txt","COMPLETE.json","BLOCKED.json") and "__pycache__" not in p.parts)
        f=out("SHA256SUMS.txt");f.write_text("".join(sha(p)+"  "+str(p.relative_to(ROOT))+"\n" for p in files))
        for line in f.read_text().splitlines():
            h,n=line.split("  ",1);check(sha(ROOT/n)==h,"final digest "+n)
        save("COMPLETE.json",dict(status="G0_COMPLETE_HOLD_FOR_GROUP_REVIEW",numeric_gate="COMPLETE",
           G1_authorized_to_start=False,G2_authorized_to_start=False,fits=0,optimizer_steps=0,formal_test_scores=0,
           full_gradient_measurements=24,test_R9_replayed=118250,hash_verified_files=len(files),sha256_manifest=ref(f),
           report=ref(ROOT/"P4_SCCR_01_REPORT.md"),handover=ref(ROOT/"HANDOVER.md"),footprint_bytes_before_receipt=disk(),end_taipei=now(),total_wall_s=time.monotonic()-start))
        print("SCCR_G0_COMPLETE_STOP",flush=True)
    except BaseException as exc:
        save("BLOCKED.json",dict(reason=str(exc),stages=stages,wall_s=time.monotonic()-start,formal_fits=0,scope="G0_ONLY"));raise
if __name__=="__main__":
    with out("run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        check(not any((ROOT/n).exists() for n in ("START.json","COMPLETE.json","BLOCKED.json")),"existing run; do not repeat")
        run()
