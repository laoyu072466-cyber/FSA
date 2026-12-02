from common import *
import zipfile
def main():
    check(not (ROOT/'COMPLETE.json').exists(),'already archived');j=js(ROOT/'INDEPENDENT.json');audit=js(ROOT/'G2_RESULTS.json');check(j['status']=='PASS' and audit['formal']==6 and audit['auxiliary']==1350,'complete audit gate')
    for v in ('TRAIN_CODE_LOCK.json','EVAL_CODE_WEIGHTS_LOCK.json'):verify_lock(v)
    files=[p for p in sorted(ROOT.rglob('*')) if p.is_file() and p.name not in ('RELEASE.log','SHA256SUMS.txt','SHA256SUMS_PORTABLE.txt','P4_FSA_01_RESULTS.zip','COMPLETE.json') and '__pycache__' not in p.parts and '.partial' not in p.name]
    check(len(list((ROOT/'FIT').glob('*/*/e*.json')))==300 and len(list((ROOT/'SELECTED').glob('*.npz')))==15,'coverage')
    for p in ['P4_FSA_01_REPORT.md','P4_FSA_01_HANDOVER.md','FIGURES/budget_all.png','FIGURES/budget_n16.png','FIGURES/rank_weights.png','VERIFY_SIX.log']:
        check((ROOT/p).stat().st_size>0,'artifact '+p)
    check('PASS: 6/6' in (ROOT/'VERIFY_SIX.log').read_text(),'portable independent audit')
    sums={str(p.relative_to(ROOT)):sha(p) for p in files}
    (ROOT/'SHA256SUMS.txt').write_text(''.join(f'{v}  {k}\n' for k,v in sums.items()))
    portable=[p for p in files if len(p.relative_to(ROOT).parts)==1 or p.relative_to(ROOT).parts[0] in ('RAW','SELECTED','REVIEW_INPUT','NORMS','FIGURES','TRAIN_SOURCE')]
    portable.append(ROOT/'SHA256SUMS.txt');text=''.join(f'{sha(p)}  {p.relative_to(ROOT)}\n' for p in portable);(ROOT/'SHA256SUMS_PORTABLE.txt').write_text(text);portable.append(ROOT/'SHA256SUMS_PORTABLE.txt')
    with zipfile.ZipFile(ROOT/'P4_FSA_01_RESULTS.zip','w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as f:
        for p in portable:f.write(p,str(p.relative_to(ROOT)))
    with zipfile.ZipFile(ROOT/'P4_FSA_01_RESULTS.zip') as z:check(z.testzip() is None and len(z.namelist())==len(portable),'portable zip')
    fullbytes=sum(p.stat().st_size for p in files);release=ref(ROOT/'P4_FSA_01_RESULTS.zip')
    check(fullbytes+release['bytes']<1024**3,'increment disk')
    save('COMPLETE.json',dict(status='COMPLETE_AND_STOP',completed=clock(),task_version='v62',cpu_only=True,selected_heads=15,epochs=300,updates=63900,raw_score_streams=30,primary=6,auxiliary=1350,independent='PASS',decision=audit['decision'],source_files_hashed=len(files),source_bytes=fullbytes,increment_with_package_MiB=sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file())/2**20,sha256_manifest=ref(ROOT/'SHA256SUMS.txt'),portable_release=release,portable_members=len(portable),report=ref(ROOT/'P4_FSA_01_REPORT.md'),handover=ref(ROOT/'P4_FSA_01_HANDOVER.md')))
    log('COMPLETE_AND_STOP',len(files),release['bytes'])
if __name__=='__main__':main()
