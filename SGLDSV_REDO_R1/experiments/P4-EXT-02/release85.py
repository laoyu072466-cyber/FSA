from base85 import *
import subprocess,shutil,zipfile
def size():return sum(f.stat().st_size for f in R.rglob('*') if f.is_file())
def checks(files):return ''.join(sha(f)+'  '+f.relative_to(R).as_posix()+'\n' for f in sorted(files))
def main():
    ck(not (R/'COMPLETE.json').exists(),'already complete');ext=(R/'FAMILY_LOCK.json').is_file();task='P4_EXT_02' if ext else 'P4_ABL_01';ind=J(R/'INDEPENDENT_REPLAY.json');ev=J(R/'EVALUATION_DONE.json');ck(ind['status']==ev['status']=='PASS','gates')
    seal=J(R/'SELECTED_SEAL.json')
    for a in (seal['files'] if ext else list(seal['files'].values())+list(seal['selected'].values())):pin(a)
    if ext:
        art=J(R/'ASSET_STAGE.json');gg=J(R/'G0_G1.json');stages=dict(assets=art['elapsed_s'],G0_G1=gg['elapsed_s'])
    else:
        stages=dict(G0_G1=J(R/'FITS_DONE.json')['elapsed_G0_G1_s']);proof=J(R/'G0.json');eq(proof['status'],'PASS','G0')
    stages.update(evaluation=ev['elapsed_s'],independent=ind['elapsed_s']);tic=time.perf_counter()
    with dest('PORTABLE_CHECK.log').open('w') as f:subprocess.run([sys.executable,'-B',str(R/'verify_results85.py')],stdout=f,stderr=subprocess.STDOUT,check=True)
    stages['portable']=time.perf_counter()-tic;start=time.perf_counter()
    with dest('REPORT_RENDER.log').open('w') as f:subprocess.run([sys.executable,'-B',str(R/'report85.py')],stdout=f,stderr=subprocess.STDOUT,check=True)
    render=time.perf_counter()-start;rep=R/(task+'_REPORT.md');ck(rep.stat().st_size>3000,'report')
    for f in (R/'FIGURES').glob('*.pdf'):ck(f.read_bytes().startswith(b'%PDF'),'PDF')
    if ext:
        failure='首轮只读绑定核查发现 Task52 的候选 ID 以十进制字符串存储。统一读为整数后逐行验证题、ID、标签与随机槽位。在 DEV 选系数和新的 TEST 融合前完成修复。失败日志 ASSETS.log、修订前脚本 AMENDMENTS 与重新核验日志 ASSETS_IDS.log 均保存。主分析及独立复算通过。'
        note='项目从 v71 冻结标量、规范答案键、原始 R9 及源域 DEV 恢复结果。服务器 P4-EXT-02/DEV 和 WINNERS 保存逐候选 DEV 和各预算所有赢家位图。便携包含全部来源的题级向量、原组与答案键。完整独立复算使用 ind85.py 和原 AutoDL 目录树。'
    else:
        failure='训练、评分与独立进程均通过。每轮优化器和参数及分数保留于服务器，无补训。'
        note='服务器 FIT 目录含全部新权重和优化器、批次梯度与损失；父档案保留 P、K8、MC。便携包包含六臂题向量、新的选中权重和主分析表。完整独立复算使用 ind85.py 和原 AutoDL 目录树。'
    dest('TECHNICAL_LOG.md').write_text('# 技术记录\n\n'+failure+'\n');dest('REPRODUCE.md').write_text('# 复现\n\n'+note+'\n\n解压后在包根目录运行以下命令。仅需 NumPy 的便携核验从题向量重建全部预锁主区间。\n\n```sh\nsha256sum -c PORTABLE_SHA256SUMS.txt\nOPENBLAS_NUM_THREADS=1 python -B verify_results85.py\n```\n')
    cpu=next(v.split(':',1)[1].strip() for v in Path('/proc/cpuinfo').read_text().splitlines() if v.startswith('model name'));rss=[J(v)['rss_kib'] for v in (R/'WORKERS').glob('*.json')]
    numeric=sum(stages.values());ck(numeric+render<1800 and size()<2**30,'numerical or storage limit')
    ledger=dict(status='PASS',cpu=cpu,CPU_quota_cores=25,RAM_quota_GiB=90,CPU_only=True,CUDA_visible=os.environ.get('CUDA_VISIBLE_DEVICES'),training_workers=0 if ext else 3,BLAS_threads=os.environ.get('OPENBLAS_NUM_THREADS'),individual_training_worker_peak_RSS_KiB=max(rss) if rss else None,stages_wall_s=stages,render_s=render,numeric_s=numeric,numeric_limit_s=1800,bytes_prepack=size(),byte_limit=2**30,counts=dict(fits=0 if ext else 18,epochs=0 if ext else 360,updates=0 if ext else 70380,LLM_forwards=0,reward_model_forwards=0,GPU_tasks=0,new_candidates=0,position_state_reads=0));save('RESOURCE_LEDGER.json',ledger)
    done=dict(status='COMPLETE_AND_STOP',task=task,time=ts(),independent='PASS',primary_intervals=30 if ext else 9,numeric_s=numeric,fits=ledger['counts']['fits'],per_family=[9,21] if ext else [9])
    cb=(json.dumps(done,ensure_ascii=False,indent=2)+'\n').encode();ch=hashlib.sha256(cb).hexdigest();archive=R/(task+'_RESULTS.zip');tmp=R/'release_partial.zip';skip={archive.name,tmp.name,'COMPLETE.json','DELIVERY_RECEIPT.json','SHA256SUMS.txt','PORTABLE_SHA256SUMS.txt'}
    files=[f for f in R.rglob('*') if f.is_file() and f.name not in skip and f.suffix!='.log' and '__pycache__' not in f.parts];dest('SHA256SUMS.txt').write_text(checks(files)+ch+'  COMPLETE.json\n')
    portable={ 'FIGURES','QUESTION','BOOT','AMENDMENTS','SELECTED','GROUPS','DEV' }
    subset=[f for f in files if f.parent==R or f.relative_to(R).parts[0] in portable]+[R/'SHA256SUMS.txt'];dest('PORTABLE_SHA256SUMS.txt').write_text(checks(subset)+ch+'  COMPLETE.json\n')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=7) as z:
        for f in subset+[R/'PORTABLE_SHA256SUMS.txt']:z.write(f,str(f.relative_to(R)))
        z.writestr('COMPLETE.json',cb)
    with zipfile.ZipFile(tmp) as z:
        ck(z.testzip() is None,'CRC');count=len(z.namelist())
        for line in z.read('PORTABLE_SHA256SUMS.txt').decode().splitlines():
            h,n=line.split('  ',1);eq(hashlib.sha256(z.read(n)).hexdigest(),h,n)
    ck(size()+6000<=(2**30),'volume');tmp.replace(archive);dest('COMPLETE.json').write_bytes(cb)
    for line in (R/'SHA256SUMS.txt').read_text().splitlines():
        h,n=line.split('  ',1);eq(sha(R/n),h,'server '+n)
    save('DELIVERY_RECEIPT.json',dict(status='PASS',time=ts(),report_sha=sha(rep),zip_sha=sha(archive),zip_bytes=archive.stat().st_size,project_bytes_excluding_receipt=size(),portable_files=count,server_files_hashed=len(files)+1));log('complete',done)
if __name__=='__main__':main()
