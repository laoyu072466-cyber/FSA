from extcore import *
import platform,subprocess,sys,time,zipfile,resource
def hashes(pathlist):
    return ''.join(digest(f)+'  '+f.relative_to(P).as_posix()+'\n' for f in sorted(pathlist))
def nbytes():
    return sum(f.stat().st_size for f in P.rglob('*') if f.is_file())
def stage(script):
    t=time.monotonic()
    with dest(script+'.release.log').open('w') as f:
        subprocess.run([sys.executable,'-Bu',str(P/script)],cwd=P,stdout=f,stderr=subprocess.STDOUT,check=True)
    return time.monotonic()-t
def main():
    assert not (P/'COMPLETE.json').exists()
    numeric=J(P/'NUMERIC_RESOURCE.json');assert J(P/'INDEPENDENT_REPLAY.json')['status']=='PASS'
    cb=stage('budget_checks71.py');rr=stage('report71.py');bchk=J(P/'BUDGET_CHECKS.json');s=J(P/'STATISTICS_DONE.json');lock=J(P/'FAMILY_LOCK.json')
    for name,h in lock['locks'].items():check(digest(P/name)==h,'sealed '+name)
    for nm in ['INVENTORY.csv','BENCHMARK_MAIN.csv','BUDGET_ABSOLUTES.csv','FSA_EXTERNAL_CONTRASTS.csv','PROTOCOL_MATCH.csv','MISSING_ASSETS.csv','EXTERNAL_BENCHMARK_REPORT.md','PAPER_MAIN_TABLE.csv','PAPER_TABLE.csv','REPRODUCE.md','PARAMETERS_AND_COSTS.csv','FIGURES/budgets_A.png','FIGURES/budgets_B.png','FIGURES/all_external_budgets.pdf','BOOTSTRAP/GSM8K_FIXED.json','SUPPLEMENT_RECEIPTS.json']:assert (P/nm).stat().st_size>50,nm
    elapsed=numeric['numeric_elapsed_s']+cb
    led=dict(status='PASS',cpu=numeric['cpu'],python=numeric['python'],numpy=numeric['numpy'],numeric_seconds_active=elapsed,numeric_limit_s=1800,gpu_jobs=0,new_model_forwards=0,new_fits=0,new_candidates=0,thread_env=numeric['thread_env'],numeric_stages=numeric['stages'],budget_check_process_s=cb,charts_and_reporting_process_s=rr,dimension='阶段墙钟；复算、便携校验首次报错及修正均计。发布计时另列。',additional_bytes_before_zip=nbytes(),additional_bytes_limit=2**30,measurement='服务器部署目录全体新增文件。发布后的实测字节数和 ZIP SHA 见 DELIVERY_RECEIPT.json。没有逐阶段进程树级内存采样。',release_subprocess_peak_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
    check(elapsed+rr<1800 and nbytes()<2**30,'pre-release quotas');save('RESOURCE_LEDGER.json',led)
    complete=dict(status='COMPLETE_AND_STOP',task='P4-EXT-01 / v71',time=now(),family=lock['count'],formal_A_rows=len(lock['cases']),statistics=s,all_R9_slots_and_bootstrap_indices_replayed=True,independent=J(P/'INDEPENDENT_REPLAY.json')['status'],portable=J(P/'PORTABLE_VERIFICATION.json')['status'],budget_checks=bchk['status'],no_new_training_or_model_inference=True,new_fit_count=0,new_forward_count=0,scope='只读归集；新家族只用于本轮追加比较')
    cm=(json.dumps(complete,indent=2,ensure_ascii=False)+'\n').encode();ch=hashlib.sha256(cm).hexdigest()
    omitted={'COMPLETE.json','SHA256SUMS.txt','PORTABLE_SHA256SUMS.txt','DELIVERY_RECEIPT.json','P4_EXT_01_RESULTS.zip','_portable_build.zip'}
    active=sys.argv[1:] or ['RELEASE_FIRST.log','RELEASE_RETRY.log','RELEASE_FINAL.log']
    inputs=[f for f in P.rglob('*') if f.is_file() and f.name not in omitted and f.name not in active and '__pycache__' not in f.parts]
    dest('SHA256SUMS.txt').write_text(hashes(inputs)+ch+'  COMPLETE.json\n')
    selection=[f for f in inputs if ((f.parent==P and f.suffix in ('.csv','.json','.md','.py')) or f.relative_to(P).parts[0] in ('QUESTION','BOOTSTRAP','FIGURES','EVIDENCE','AMENDMENTS') or (f.relative_to(P).parts[0]=='NATIVE' and f.suffix=='.csv') or (f.parent==P and f.name in ('verify_ext.py.log','PORTABLE_FIX.log','RUN71.log','independent71.py.log','evaluate71.py.log')))]
    selection.append(P/'SHA256SUMS.txt');dest('PORTABLE_SHA256SUMS.txt').write_text(hashes(selection)+ch+'  COMPLETE.json\n')
    tmp=P/'_portable_build.zip'
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=7) as z:
        for f in selection+[P/'PORTABLE_SHA256SUMS.txt']:z.write(f,f.relative_to(P).as_posix())
        z.writestr('COMPLETE.json',cm)
    with zipfile.ZipFile(tmp) as z:
        check(z.testzip() is None,'zip crc')
        for row in z.read('PORTABLE_SHA256SUMS.txt').decode().splitlines():
            h,n=row.split('  ',1);check(hashlib.sha256(z.read(n)).hexdigest()==h,'portable checksum '+n)
        count=len(z.namelist())
    check(nbytes()+len(cm)+4096<2**30,'final quota')
    tmp.replace(P/'P4_EXT_01_RESULTS.zip');dest('COMPLETE.json').write_bytes(cm)
    for line in (P/'SHA256SUMS.txt').read_text().splitlines():
        h,n=line.split('  ',1);check(digest(P/n)==h,'final server checksum '+n)
    rc=dict(time=now(),status='PASS',zip_sha256=digest(P/'P4_EXT_01_RESULTS.zip'),zip_bytes=(P/'P4_EXT_01_RESULTS.zip').stat().st_size,portable_files=count,server_checksums=len((P/'SHA256SUMS.txt').read_text().splitlines()),server_directory_bytes_before_delivery_receipt=nbytes(),report_sha256=digest(P/'EXTERNAL_BENCHMARK_REPORT.md'))
    save('DELIVERY_RECEIPT.json',rc);log('COMPLETE',rc)
if __name__=='__main__':main()
