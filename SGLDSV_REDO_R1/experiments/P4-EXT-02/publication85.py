"""Apply a report-only clarification, retaining the signed first issue and all scientific results."""
from base85 import *
import shutil,zipfile
def publish():
    prior=J(R/'DELIVERY_RECEIPT.json');name='P4_EXT_02_REPORT.md';zipname='P4_EXT_02_RESULTS.zip';oldcap=J(R/'COMPLETE.json');assert oldcap['status']=='COMPLETE_AND_STOP'
    if (R/'PUBLICATION_REVISION.json').is_file() and J(R/'DELIVERY_RECEIPT.json').get('publication_revision')==2:return
    hist=R/'PUBLICATION_HISTORY/v1';hist.mkdir(parents=True,exist_ok=True);current=[name,'report85.py','COMPLETE.json','SHA256SUMS.txt','PORTABLE_SHA256SUMS.txt','DELIVERY_RECEIPT.json',zipname]
    for n in current:
        q=hist/n
        if not q.exists():shutil.copy2(R/n,q)
    prev=J(hist/'DELIVERY_RECEIPT.json');ck(sha(hist/zipname)==prev['zip_sha'],'first signed issue')
    stage=R/'PUBLICATION_STAGE';stage.mkdir(exist_ok=True);basefiles={}
    old='GSM/MATH 间仅传递已明确冻结的模型和系数。';new='GSM 头及其系数用于 GSM8K 和 SVAMP。MATH 使用本域独立选定的头和系数。'
    for n in (name,'report85.py'):
        txt=(hist/n).read_text();eq(txt.count(old),1,'specific wording');basefiles[n]=txt.replace(old,new).encode()
    for fam in ['hsrm','clue']:
        path=R.parent.parent/'analysis'/(fam+'_sc_supplement')/'alpha_grid.csv';basefiles[f'LEGACY/{fam.upper()}_DEV_GRID.csv']=path.read_bytes()
    words='本次只修正正文末句对源域迁移方向的表述，并附原 HSRM、WO03/06 CLUE 的历史 DEV 网格。GSM 的系数用于 SVAMP，MATH 使用自身系数。所有正式数值、候选、区间、预锁和方法资格保持原封存哈希。'
    rev=dict(publication_revision=2,time=ts(),note=words,previous_zip_sha256=prev['zip_sha'],previous_report_sha256=prev['report_sha'],original_history=str(hist),legacy_files=[ref(R.parent.parent/'analysis'/(fam+'_sc_supplement')/'alpha_grid.csv') for fam in ['hsrm','clue']])
    basefiles['PUBLICATION_REVISION.json']=(json.dumps(rev,ensure_ascii=False,indent=2)+'\n').encode()
    def digest(v):return hashlib.sha256(v).hexdigest()
    def rebuild(text,extras):
        mm={n:h for h,n in [line.split('  ',1) for line in text.splitlines()]};mm.update(extras);return ''.join(h+'  '+n+'\n' for n,h in sorted(mm.items())).encode()
    d={n:digest(v) for n,v in basefiles.items()};d['publication85.py']=sha(R/'publication85.py')
    basefiles['SHA256SUMS.txt']=rebuild((hist/'SHA256SUMS.txt').read_text(),d);d['SHA256SUMS.txt']=digest(basefiles['SHA256SUMS.txt'])
    basefiles['PORTABLE_SHA256SUMS.txt']=rebuild((hist/'PORTABLE_SHA256SUMS.txt').read_text(),d);basefiles['publication85.py']=(R/'publication85.py').read_bytes()
    with zipfile.ZipFile(hist/zipname) as oldzip,zipfile.ZipFile(stage/zipname,'w',zipfile.ZIP_DEFLATED,compresslevel=7) as newzip:
        for orig in oldzip.namelist():
            if orig not in basefiles:newzip.writestr(orig,oldzip.read(orig))
        for n,v in sorted(basefiles.items()):newzip.writestr(n,v)
    with zipfile.ZipFile(stage/zipname) as z:
        assert z.testzip() is None;count=len(z.namelist())
        for line in z.read('PORTABLE_SHA256SUMS.txt').decode().splitlines():
            h,n=line.split('  ',1);eq(digest(z.read(n)),h,n)
    for n,v in basefiles.items():
        if n=='publication85.py':continue
        f=stage/n;f.parent.mkdir(parents=True,exist_ok=True);f.write_bytes(v);dest(n);f.replace(R/n)
    (stage/zipname).replace(R/zipname);sha.cache_clear()
    for line in (R/'SHA256SUMS.txt').read_text().splitlines():
        h,n=line.split('  ',1);eq(sha(R/n),h,n)
    bytes_=sum(f.stat().st_size for f in R.rglob('*') if f.is_file());ck(bytes_<2**30,'disk with first issue')
    save('DELIVERY_RECEIPT.json',dict(status='PASS',time=ts(),publication_revision=2,report_sha=sha(R/name),zip_sha=sha(R/zipname),zip_bytes=(R/zipname).stat().st_size,project_bytes_excluding_receipt=bytes_-(R/'DELIVERY_RECEIPT.json').stat().st_size,portable_files=count,server_files_hashed=len((R/'SHA256SUMS.txt').read_text().splitlines())));log('report clarification verified')
if __name__=='__main__':publish()
