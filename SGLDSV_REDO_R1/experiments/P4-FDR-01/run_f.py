"""Single-entry, CPU-only, wall/disk-limited P4-FDR-01 controller and CPU replay."""
import argparse
import fcntl
import os
import resource
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from common_f import ROOT, LIMIT, check, check_lock, digest, load, out, ref, save

WALL=1200
def bytes_now():
    return sum(f.stat().st_size for f in ROOT.rglob("*") if f.is_file())


def cgroup(name,fallback):
    p=Path("/sys/fs/cgroup")/name
    return p.read_text().strip() if p.exists() else fallback


def run():
    start=time.monotonic()
    env=dict(os.environ,CUDA_VISIBLE_DEVICES="-1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",
             OPENBLAS_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1",PYTHONDONTWRITEBYTECODE="1",PYTHONUNBUFFERED="1")
    cfg=check_lock()
    for name,h in cfg["original_modules"].items():
        check(digest(ROOT.parent/"P4-MECH-08"/name)==h,"original module "+name)
    records=[]
    def stage(script):
        t=time.monotonic()
        log=out("logs/"+script+".log")
        with log.open("xb") as f:
            p=subprocess.Popen([sys.executable,"-Bu",str(ROOT/script)],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,env=env,start_new_session=True)
            try:
                while p.poll() is None:
                    check(time.monotonic()-start < WALL,"1200 s total CPU wall-clock reached")
                    check(bytes_now() < LIMIT,"additional disk limit 1 GiB reached")
                    time.sleep(.4)
            except BaseException:
                if p.poll() is None:os.killpg(p.pid,signal.SIGTERM)
                try:p.wait(timeout=2)
                except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
                raise
        check(p.returncode==0,script+" failed: "+" | ".join(log.read_text().splitlines()[-4:]))
        t1=time.monotonic()
        z=resource.getrusage(resource.RUSAGE_CHILDREN)
        records.append(dict(stage=script,wall_seconds=t1-t,child_highwater_rss_kib=z.ru_maxrss,
                            children_cumulative_user_s=z.ru_utime,children_cumulative_system_s=z.ru_stime))
        save("STAGE_PROGRESS.json",dict(completed=records,elapsed_seconds=t1-start))
        print("PHASE_PASS",script,round(t1-start,2),flush=True)
    started=datetime.now(ZoneInfo("Asia/Taipei")).isoformat(timespec="seconds")
    save("START.json",dict(started_taipei=started,device="CPU",cpu_max=cgroup("cpu.max","unknown"),
         memory_limit=cgroup("memory.max","unknown"),threads=1,device_environment="-1",wall_cap_seconds=WALL,disk_cap_bytes=LIMIT,continue_after_failure=False,formal_fit_restarts=0))
    try:
        for script in ("gate_f.py","fit_f.py","score_f.py","audit_f.py"):stage(script)
        cpu,period=cgroup("cpu.max","50000 100000").split()
        ledger=dict(device="CPU",gpu_seconds=0,raw_hidden_bytes_read=0,backbone_forwards=0,new_candidates=0,new_frontend_fits=0,heads=36,
                    cpu_quota_cores=float(cpu)/float(period),memory_limit_bytes=int(cgroup("memory.max","2147483648")),
                    max_stage_rss_kib=max(r["child_highwater_rss_kib"] for r in records),compute_wall_seconds=time.monotonic()-start,
                    bytes_before_report=bytes_now(),stages=list(records),wall_cap_s=WALL,additional_bytes_cap=LIMIT,error_recovery=["Before lock, corrected a read-only inventory path display; no numerical runs or fitting were affected.","No exceptions or fit restarts during formal phases."])
        save("RESOURCE_LEDGER.json",ledger);stage("report_f.py")
        frozen_files=sorted(f for f in ROOT.rglob("*") if f.is_file() and f.name not in
            ("run.lock","RUN.log","COMPLETE.json","SHA256SUMS.txt","BLOCKED.json") and "__pycache__" not in f.parts)
        seal=out("SHA256SUMS.txt");seal.write_text("".join(digest(f)+"  "+str(f.relative_to(ROOT))+"\n" for f in frozen_files))
        for line in seal.read_text().splitlines():
            h,n=line.split("  ",1);check(digest(ROOT/n)==h,"final SHA "+n)
        finish=time.monotonic()-start
        check(finish<WALL and bytes_now()+8192<LIMIT,"end-to-end resource limits")
        c=dict(status="P4_FDR_01_VERIFIED",heads=36,target_streams=54,independent_target_replays=54,primary_intervals=15,
               full_execution_wall_s=finish,measured_bytes_before_receipt=bytes_now(),end_taipei=datetime.now(ZoneInfo("Asia/Taipei")).isoformat(timespec="seconds"),
               hashed_files=len(frozen_files),report=ref(ROOT/"P4_FDR_01_REPORT.md"),sha256_manifest=ref(seal),next="STOP")
        c["measured_bytes_with_receipt_excluding_live_log"]=0
        for _ in range(4):
            size=len((__import__("json").dumps(c,ensure_ascii=False,indent=2,allow_nan=False)+"\n").encode())
            c["measured_bytes_with_receipt_excluding_live_log"]=bytes_now()-(ROOT/"RUN.log").stat().st_size+size
        save("COMPLETE.json",c);print("P4_FDR_01_COMPLETE",flush=True)
    except BaseException as e:
        save("BLOCKED.json",dict(status="STOPPED",reason=str(e),elapsed_seconds=time.monotonic()-start,
                                phases=records,selected_receipts=len(list((ROOT/"TAILS").glob("*/*/*/*/receipt.json"))),
                                disk_bytes=bytes_now(),gpu_seconds=0))
        raise


if __name__=="__main__":
    with (ROOT/"run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        check(not any((ROOT/n).exists() for n in ("START.json","COMPLETE.json","BLOCKED.json")),"existing run; no automatic repeat")
        run()
