from base85 import *
import subprocess,zipfile,stat,shutil,tempfile
def listed(files):return ''.join(sha(p)+'  '+p.relative_to(R).as_posix()+'\n' for p in files)
def main():
    ck(not (R/'COMPLETE.json').exists(),'already sealed');required=['NATIVE_MAIN_A','NATIVE_RM_A','NATIVE_BUDGETS_A_B','FIXED16','MATH_FIXED8','EXTERNAL_BUDGET_EFFECTS','COVERAGE','QM15_FSA_MAIN','QM15_READABILITY','QM15_BRIDGE','PRIMARY_A3','PRIMARY_B6','PRIMARY_C5','PER_SOURCE','TRANSITIONS','TRAIN_EVAL_K_MATRIX_QM7','TRAIN_DEV_DIAGNOSTICS','ASSETS_LINEAGE','PARAMETERS_AND_COSTS','MISSING_ASSETS']
    for n in required:ck((R/(n+'.csv')).stat().st_size>80,n)
    ck(len(list((R/'FIGURES').glob('*')))==28,'figures');eq(J(R/'INDEPENDENT.json')['status'],'PASS','independent');eq(J(R/'SUPPLEMENTAL_VERIFY.json')['status'],'PASS','supplement');ck(all((R/n).stat().st_size>500 for n in ('G0_REPORT.md','P4_SCALE_01_REPORT.md','PAPER_TABLES.md','REPRODUCE.md')),'reports')
    fits=J(R/'FITS_DONE.json')['fits'];res=J(R/'RESOURCE_LEDGER.json');T=R/'P4_SCALE_01_RESULTS.zip'
    def excluded(p):return p.name in ('SHA256SUMS','PORTABLE_SHA256SUMS','COMPLETE.json','DELIVERY.json',T.name) or '__pycache__' in p.parts or p.suffix=='.log'
    allfiles=sorted(p for p in R.rglob('*') if p.is_file() and not excluded(p));payload=sum(p.stat().st_size for p in R.rglob('*') if p.is_file());ck(payload<2*1024**3-100*1024**2,'package headroom');server=dest('SHA256SUMS');server.write_text(listed(allfiles))
    stage=Path(tempfile.mkdtemp(prefix='g4-verify-',dir=R));signed=save(stage.relative_to(R)/'COMPLETE.json',dict(status='COMPLETE_AND_STOP',time=ts(),version=93,server=str(R),pass_gates=['G0','G1-A','G1-B','G2','G3','independent','G4'],formal_fits=len(fits),gpu_calls=0,LLM_forwards=0,new_candidates=0,raw_single_pass_bytes=res['one_pass_raw_bytes'],paper_main_tables=6,primary_intervals=14,selected_heads=36,official_target_score_streams=72,official_H0_streams=18,external_source_replays=J(R/'INDEPENDENT.json')['external_source_streams'],server_files_hashed=len(allfiles),server_manifest_sha256=sha(server),payload_bytes_before_package=payload,disk_limit_bytes=2*1024**3,resource=ref(R/'RESOURCE_LEDGER.json'),independent=ref(R/'INDEPENDENT.json'),report=ref(R/'P4_SCALE_01_REPORT.md'),next='负责人科学审查，一次正式运行已结束'))
    items={p.name:p for p in R.glob('*') if p.is_file() and p.suffix in ('.py','.md','.csv','.json') and p.name!='DELIVERY.json'}
    items.update({p.relative_to(R).as_posix():p for p in (R/'FIGURES').glob('*')});items['SHA256SUMS']=server;items['COMPLETE.json']=signed
    pf=stage/'PORTABLE_SHA256SUMS';pf.write_text(''.join(sha(p)+'  '+n+'\n' for n,p in sorted(items.items())))
    for n,p in items.items():
        if n.startswith('FIGURES/') or n=='COMPLETE.json':continue
        (stage/n).symlink_to(p)
    (stage/'FIGURES').symlink_to(R/'FIGURES',target_is_directory=True)
    subprocess.run([sys.executable,'-B',str(R/'bundle_check93.py'),str(stage)],cwd=R,check=True)
    tmp=stage/T.name
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=7) as zipout:
        for n,p in sorted({**items,'PORTABLE_SHA256SUMS':pf}.items()):zipout.write(p,n)
    with zipfile.ZipFile(tmp) as z:
        ck(z.testzip() is None,'zip integrity')
        for line in z.read('PORTABLE_SHA256SUMS').decode().splitlines():
            h,n=line.split('  ',1);eq(hashlib.sha256(z.read(n)).hexdigest(),h,'portable '+n)
    tmp.replace(T);pf.replace(R/'PORTABLE_SHA256SUMS');signed.replace(R/'COMPLETE.json');signed=R/'COMPLETE.json';shutil.rmtree(stage)
    disk=sum(p.stat().st_size for p in R.rglob('*') if p.is_file());ck(disk+2*T.stat().st_size<2*1024**3,'disk incl transfer');save('DELIVERY.json',dict(time=ts(),zip_bytes=T.stat().st_size,zip_sha=sha(T),portable_files=len(items)+1,report_sha=sha(R/'P4_SCALE_01_REPORT.md'),paper_tables_sha=sha(R/'PAPER_TABLES.md'),server_data_bytes=disk,server_manifest_sha=sha(server),complete_sha=sha(signed)))
if __name__=='__main__':main()
