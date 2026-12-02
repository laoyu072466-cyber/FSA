"""Portable integrity and consistency checks, using only the Python standard library."""
from pathlib import Path
import csv,hashlib,json,sys
P=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else Path(__file__).resolve().parent
def csvrows(n):
    with (P/n).open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))
def sha(f):
    with f.open('rb') as v:return hashlib.file_digest(v,'sha256').hexdigest()
for line in (P/'PORTABLE_SHA256SUMS').read_text().splitlines():
    h,n=line.split('  ',1);assert sha(P/n)==h,n
co=json.loads((P/'COMPLETE.json').read_text());assert co['status']=='COMPLETE_AND_STOP'
a=csvrows('NATIVE_MAIN_A.csv');r=csvrows('NATIVE_RM_A.csv');full=csvrows('NATIVE_BUDGETS_A_B.csv');fixed=csvrows('FIXED16.csv');m=csvrows('MATH_FIXED8.csv');reports=[(P/x).read_text() for x in ('P4_SCALE_01_REPORT.md','PAPER_TABLES.md')]
assert len(a)==78 and len(r)==9
for bb in ['QM7','QM1.5']:
    for p,n in [('GSM8K_FIXED',916),('SVAMP_OOD',744),('MATH_FIXED',16)]:
        ar=[t for t in a+r if t['backbone']==bb and t['pool']==p]
        assert all(f'### {bb} · {p}' in doc for doc in reports)
        assert len({round(float(t['Best1']),12) for t in ar if t['Best1']!='NA'})==1
        assert {t['k'] for t in fixed if t['pool']==p and t['backbone']==bb}=={'1','2','4','8','16','All'}
        assert all(int(t['questions'])==n for t in fixed if t['pool']==p and t['backbone']==bb)
assert len([t for t in a if t['Best8']=='NA'])==6
assert all(int(t['questions'])==330 for t in m) and {t['k'] for t in m}=={'1','2','4','8'}
idx={(t['pool'],t['backbone'],t['method_id'],t['form'],t['k'],t['scope']):t for t in full}
for t in a+r:
    for k in ('1','2','4','8','All'):
        z=idx[t['pool'],t['backbone'],t['method_id'],'A',k,'all']
        assert z['Best']==t['Best'+k],(t['method'],k)
    if t['BestAll']!='NA' and t['method_id']!='Majority':
        u=idx[t['pool'],t['backbone'],t['method_id'],'B','All','all'];assert abs(float(u['Best'])-float(t['BestAll']))<1.e-10
for fam,m_ in [('A',3),('B',6),('C',5)]:
    rr=csvrows(f'PRIMARY_{fam}{m_}.csv');assert len(rr)==m_ and all(int(t['m'])==m_ and int(t['reps'])==10000 and float(t['lo'])<=float(t['point'])<=float(t['hi']) for t in rr)
assert len(csvrows('QM7_SIX_ARMS.csv'))==18
for kind,magic in [('pdf',b'%PDF'),('png',b'\x89PNG')]:
    files=list((P/'FIGURES').glob('*.'+kind));assert len(files)==14 and all(x.read_bytes().startswith(magic) for x in files)
print('PASS 6 native main tables, 9 RM rows, 14 primary intervals, 28 complete figures, all portable SHA-256 entries')
