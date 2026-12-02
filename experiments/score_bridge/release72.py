from core72 import *
import shutil,zipfile,subprocess
def nbytes():return sum(f.stat().st_size for f in R.rglob('*') if f.is_file())
def hashes(fs):return ''.join(sha(f)+'  '+f.relative_to(R).as_posix()+'\n' for f in sorted(fs))
def main():
    assert not (R/'COMPLETE.json').exists();num=J(R/'NUMERIC_DONE.json');aux=J(R/'AUX_RECEIPT.json');ind=J(R/'INDEPENDENT.json');assert num['status']==aux['status']==ind['status']=='PASS'
    for x in J(R/'PRELOCK.json')['files']:pin(x)
    for x in J(R/'H0_SEAL.json')['files']:pin(x)
    for n,h in J(R/'CODE_LOCK.json')['files'].items():eq(sha(R/n),h,'code')
    for p in POOLS:
        inp=npz(R/f'SCORES/{p}.npz');fields=['questions','question','candidate_id','label','n','groups']+[f'{s}/{h}/{x}' for s in SEEDS for h in HEADS for x in ('F','H0')]
        pack(f'PORTABLE_INPUT/{p}.npz',**{k:inp[k] for k in fields})
    for k in ('gsm8k_train','math_train'):
        for s in SEEDS:
            for sub,n in [('NORMS',f'{s}.npz')]+[('SELECTED',f'{s}_{h}.npz') for h in HEADS]:
                f=par(k)/sub/n;out=dest(f'PORTABLE_INPUT/{dom(k)}/{sub}/{n}');shutil.copyfile(f,out);eq(sha(f),sha(out),'copied original')
    t=time.perf_counter()
    with dest('PORTABLE_VERIFY.log').open('w') as f:subprocess.run([sys.executable,'-B',str(R/'verify_scores72.py')],stdout=f,stderr=subprocess.STDOUT,check=True)
    vs=J(R/'PORTABLE_VERIFY.log');verify_time=time.perf_counter()-t;save('PORTABLE_CHECK.json',vs)
    t=time.perf_counter()
    with dest('REPORT_RENDER.log').open('w') as f:subprocess.run([sys.executable,'-B',str(R/'report72.py')],stdout=f,stderr=subprocess.STDOUT,check=True)
    render=time.perf_counter()-t
    devst=sum(s['elapsed_s'] for s in num['stages']);numeric=devst+aux['elapsed_s']+verify_time
    from pathlib import Path
    cpu=next(l.split(':',1)[1].strip() for l in Path('/proc/cpuinfo').read_text().splitlines() if l.startswith('model name'))
    import torch
    led=dict(status='PASS',cpu=cpu,python=platform.python_version(),numpy=np.__version__,torch=torch.__version__,numeric_elapsed_s=numeric,limit_s=1800,auxiliary_sealed_scores_computation_s=aux['elapsed_s'],portable_from_scores_s=verify_time,report_plot_wall_s=render,stages=num['stages'],main_stage_observed_peak_RSS_KiB=num['max_rss_kib'],peak_scope='已抽样的顺序风险/评分/统计/独立/便携阶段，非全服务器峰值',readout_official_H0_scores=216240,readout_F_replayed_scores=216240,independent_scores_each=216240,new_fits=0,optimizer_updates=0,LLM_forwards=0,frontend_forwards=0,GPU_jobs=0,new_candidates=0,raw_hidden_bytes_read=0,additional_bytes_prepack=nbytes(),limit_bytes=2**30,thread_env={k:os.environ.get(k) for k in ('CUDA_VISIBLE_DEVICES','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS')})
    ck(numeric+render<1800 and nbytes()<2**30,'within resources');save('RESOURCE_LEDGER.json',led)
    fail='''# G0 读取修订

首次 G0 在检查 GSM TRAIN 的来源字段时停止。GSM 的父 ASSETS 记录候选/题目身份哈希，MATH 另列 offset_sha。修订后按各域实际字段名取证，并以 P08 已封存的历史绑定逐行核对两个域的 offsets、原题、候选 ID 和标签。没有读取原始隐藏状态。修订发生在 PRELOCK、风险名单和正式 H0 之前。首次代码在 AMENDMENTS，错误见 G0_FIRST.log，复核见 G0_BOUND.log。

正式 G1、G2 和独立复算均正常完成。额外按同一个封存家族补齐 Pair/AUROC 辅助差值及 P68 比例的逐项区间，并报告切点同分敏感性。这些补表只读已封存的候选分数、题级变化和名单。
'''
    dest('FAILURE_LOG.md').write_text(fail)
    names=['P4_BRIDGE_01_REPORT.md','PRIMARY_SIM5.csv','P68_3.csv','AUX_CONTRASTS.csv','AUX_PAIR_AUROC_CONTRASTS.csv','P68_TIE_SENSITIVITY.csv','ABSOLUTE_METRICS.csv','BUDGET_ABSOLUTES.csv','BUDGET_EFFECTS.csv','PATH_STATISTICS.csv','TRANSITIONS.csv','INTERVAL_BOX_U.csv','ASSETS.json','PRELOCK.json','LINEAGE.csv','REPRODUCE.md','RESOURCE_LEDGER.json']
    for n in names:ck((R/n).stat().st_size>50,n)
    cc=dict(status='COMPLETE_AND_STOP',task='P4-BRIDGE-01 v72',time=ts(),verified_comparisons=5,approved_family_alpha=.025,prediction_cells=6,scoring_streams_each=18,scored_candidates_each=216240,independent=ind['status'],portable=vs['status'],trained_models=0,original_hidden_state_reads=0,numeric_elapsed_s=numeric)
    cb=(json.dumps(cc,ensure_ascii=False,indent=2)+'\n').encode();ch=hashlib.sha256(cb).hexdigest()
    skip={'SHA256SUMS.txt','PORTABLE_SHA256SUMS.txt','COMPLETE.json','DELIVERY_RECEIPT.json','P4_BRIDGE_01_RESULTS.zip','_out.zip','RELEASE.log','RELEASE_RETRY.log'}
    files=[f for f in R.rglob('*') if f.is_file() and f.name not in skip and '__pycache__' not in f.parts]
    dest('SHA256SUMS.txt').write_text(hashes(files)+ch+'  COMPLETE.json\n')
    subset=[f for f in files if f.parent==R or f.relative_to(R).parts[0] in ['BOOT','QUESTION','LISTS','PORTABLE_INPUT','AMENDMENTS','FIGURES']]
    subset.append(R/'SHA256SUMS.txt');dest('PORTABLE_SHA256SUMS.txt').write_text(hashes(subset)+ch+'  COMPLETE.json\n')
    tmp=R/'_out.zip'
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=7) as z:
        for f in subset+[R/'PORTABLE_SHA256SUMS.txt']:z.write(f,f.relative_to(R).as_posix())
        z.writestr('COMPLETE.json',cb)
    with zipfile.ZipFile(tmp) as z:
        ck(z.testzip() is None,'archive crc');count=len(z.namelist())
        for line in z.read('PORTABLE_SHA256SUMS.txt').decode().splitlines():
            h,n=line.split('  ',1);eq(hashlib.sha256(z.read(n)).hexdigest(),h,n)
    ck(nbytes()+5000<=2**30,'disk');target=R/'P4_BRIDGE_01_RESULTS.zip';tmp.replace(target);dest('COMPLETE.json').write_bytes(cb)
    for l in (R/'SHA256SUMS.txt').read_text().splitlines():
        h,n=l.split('  ',1);eq(sha(R/n),h,'final '+n)
    rc=dict(status='PASS',time=ts(),zip_bytes=target.stat().st_size,zip_sha256=sha(target),report_sha256=sha(R/'P4_BRIDGE_01_REPORT.md'),portable_files=count,server_hashes=len((R/'SHA256SUMS.txt').read_text().splitlines()),actual_dir_bytes_before_delivery_receipt=nbytes())
    save('DELIVERY_RECEIPT.json',rc);log('COMPLETE',rc)
if __name__=='__main__':main()
