"""Publish the verified WO06 provenance note as an appendix to v85 and retain the prior issue."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import csv,hashlib,json,shutil,zipfile
R=Path(__file__).resolve().parent;D=R/'LEGACY/SWIFT_WO06';H=R/'PUBLICATION_HISTORY/v2'
report='P4_EXT_02_REPORT.md';bundle='P4_EXT_02_RESULTS.zip'
def j(p):return json.loads(p.read_text())
def js(v):return (json.dumps(v,ensure_ascii=False,indent=2)+'\n').encode()
def h(v):return hashlib.sha256(v).hexdigest()
def sh(f):return h(f.read_bytes())
def now():return datetime.now(ZoneInfo('Asia/Taipei')).isoformat(timespec='seconds')
def remap(old,files):
    idx={n:a for a,n in (l.split('  ',1) for l in old.decode().splitlines())};idx.update({n:h(v) for n,v in files.items()})
    return ''.join(a+'  '+n+'\n' for n,a in sorted(idx.items())).encode()
def put(p,v):
    p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.swiftpartial');tmp.write_bytes(v);tmp.replace(p)
def publish():
    if j(R/'DELIVERY_RECEIPT.json').get('publication_revision')==3:return
    check=j(D/'REPLAY.json');assert check['status']=='PASS' and check['source_metric_checks']==72 and check['historical_source_averaged_question_vectors']==24
    retained=[report,bundle,'report85.py','REPRODUCE.md','PUBLICATION_REVISION.json','SHA256SUMS.txt','PORTABLE_SHA256SUMS.txt','DELIVERY_RECEIPT.json','COMPLETE.json']
    H.mkdir(parents=True,exist_ok=True)
    for n in retained:
        if not (H/n).exists():shutil.copy2(R/n,H/n)
    previous=j(H/'DELIVERY_RECEIPT.json');assert previous['publication_revision']==2 and sh(H/bundle)==previous['zip_sha'] and sh(H/report)==previous['report_sha']
    with (D/'SWIFT_BEST8.csv').open() as f:rows=list(csv.DictReader(f))
    with (D/'GROUP_IDENTITY.csv').open() as f:scope=list(csv.DictReader(f))
    assert len(rows)==3 and all((r['all_groups_and_order_match']=='True')==(r['k']=='8') for r in scope)
    section=['### SWIFT L21 已归档的固定系数融合','早期 WO06 在三个数据池均用固定 α=0.5 计算了 SWIFT L21+SC。每个组内分别对验证分和规范答案票数占比做 min–max 归一化，然后各取一半，最高分并列按候选正确比例计分。v85 的统一融合在源域 DEV 网格上选系数。两版 SWIFT 的完整 DEV 逐候选分数尚未找到，其 v85 统一融合栏保留 NA。','| 数据池 | L21 原生 | L28 原生 | L21+SC，WO06 固定系数 | 相对 L21 原生增益（百分点） | FSA+SC，v85 源域选系数 |','| --- | ---: | ---: | ---: | ---: | ---: |']
    ds={'GSM8K_FIXED':'GSM8K','SVAMP_OOD':'SVAMP OOD','MATH_FIXED':'MATH'}
    for v in rows:
        nums=[float(v[k]) for k in ['SWIFT_L21_native_Best8','SWIFT_L28_native_Best8','SWIFT_L21_WO06_fixed_alpha0_5_Best8','WO06_gain_over_SWIFT_L21_native_pp','FSA96_v85_DEV_alpha_Best8']]
        section.append('| '+ds[v['pool']]+' | '+' | '.join([f'{a:+.3f}' if i==3 else f'{a:.3f}' for i,a in enumerate(nums)])+' |')
    section+=['','在 SVAMP，历史 L21+SC 的 78.803% 比 v85 FSA+SC 的 77.447% 高 1.356 个百分点。两者在相同的官方请求 8 成员上评价，系数选择方式不同。这一差值仅作描述，未纳入 v85 的 21 项统一融合家族。L28 在本轮核查的归档中只有原生结果。','','WO06 的原始三个来源为 42、123、456。已从原分数复放 72 个逐来源指标及 24 条来源平均题向量。同一请求 8 的 118,250 个组及槽位与 v85 全部相同。预算 2、4 的旧独立抽样与 v85 嵌套前缀不同，旧预算结果单列于 LEGACY/SWIFT_WO06。']
    section='\n\n'.join(section[:2])+'\n\n'+'\n'.join(section[2:])+'\n'
    marker='## 多预算与资源';before=(H/report).read_text();assert before.count(marker)==1
    def inject(pr):return pr.replace(marker,section+'\n'+marker,1)
    previouscode=(H/'report85.py').read_text();needle="    dest('P4_EXT_02_REPORT.md').write_text(";assert previouscode.count(needle)==1
    newcode=previouscode.replace(needle,"    note=R/'LEGACY/SWIFT_WO06/REPORT_SECTION.md'\n    if note.is_file():text.insert(text.index('## 多预算与资源'),note.read_text().strip())\n"+needle)
    note='补录旧 WO06 的 SWIFT L21 固定 α=0.5 融合，含原始资产 SHA、逐题复放与预算对应关系。v85 原系数选择、两个统计家族与表格原值沿用原封存版本。'
    additions={str(f.relative_to(R)):f.read_bytes() for f in D.iterdir() if f.is_file()}
    additions['LEGACY/SWIFT_WO06/REPORT_SECTION.md']=section.encode();additions[report]=inject(before).encode();additions['report85.py']=newcode.encode();additions['swift_wo06_replay.py']=(R/'swift_wo06_replay.py').read_bytes();additions['swift_wo06_publish.py']=Path(__file__).read_bytes()
    additions['PUBLICATION_REVISION.json']=js(dict(publication_revision=3,time=now(),note=note,previous_zip_sha256=previous['zip_sha'],previous_report_sha256=previous['report_sha'],previous_release=str(H),historical_replay='LEGACY/SWIFT_WO06/REPLAY.json',formal_v85_family_sizes=[9,21]))
    additions['REPRODUCE.md']=( (H/'REPRODUCE.md').read_text().rstrip()+'\n\nWO06 固定系数的 SWIFT 旧结果可在原 AutoDL 目录树中运行 python -B swift_wo06_replay.py 核对。LEGACY/SWIFT_WO06 保存逐来源预算、题向量、原始文件收据和口径差异。\n').encode()
    additions['SHA256SUMS.txt']=remap((H/'SHA256SUMS.txt').read_bytes(),additions);additions['PORTABLE_SHA256SUMS.txt']=remap((H/'PORTABLE_SHA256SUMS.txt').read_bytes(),additions)
    tmp=R/'swift_revision_tmp.zip'
    with zipfile.ZipFile(H/bundle) as a,zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=7) as b:
        for n in a.namelist():
            if n not in additions:b.writestr(n,a.read(n))
        for n,v in additions.items():b.writestr(n,v)
    with zipfile.ZipFile(tmp) as z:
        assert not z.testzip()
        for l in z.read('PORTABLE_SHA256SUMS.txt').decode().splitlines():
            d,n=l.split('  ',1);assert h(z.read(n))==d
        count=len(z.namelist())
    for n,v in additions.items():
        file=R/n
        if not file.exists() or file.read_bytes()!=v:put(file,v)
    tmp.replace(R/bundle)
    for l in (R/'SHA256SUMS.txt').read_text().splitlines():
        d,n=l.split('  ',1);assert sh(R/n)==d,n
    size=sum(f.stat().st_size for f in R.rglob('*') if f.is_file());assert size<2**30
    info=dict(status='PASS',publication_revision=3,time=now(),report_sha=sh(R/report),zip_sha=sh(R/bundle),zip_bytes=(R/bundle).stat().st_size,project_bytes_excluding_receipt=size-(R/'DELIVERY_RECEIPT.json').stat().st_size,portable_files=count,server_files_hashed=len((R/'SHA256SUMS.txt').read_text().splitlines()))
    put(R/'DELIVERY_RECEIPT.json',js(info));print(json.dumps(info))
if __name__=='__main__':publish()
