"""Paired eight-comparison family using unrounded per-original-question outcomes."""
from cap_model import *
from metrics import all_members
import resource
SEED_BOOT={'GSM8K_FIXED':102025,'SVAMP_OOD':202025}
class Intervals:
    def __init__(self,W):
        self.W=W;self.series={};self.requests=[]
    def add(self,v,row,field,main=False):
        a=np.array(v,dtype='d');ok=np.isfinite(a);a[~ok]=np.nan
        if not np.any(ok):
            row[field]=row[field+'_lo']=row[field+'_hi']=None;return
        key=a.tobytes();self.series.setdefault(key,a)
        self.requests.append((key,row,field,main))
    def finish(self):
        keys=list(self.series);stats={}
        for i in range(0,len(keys),32):
            kk=keys[i:i+32];arr=np.stack([self.series[k] for k in kk],1);ok=np.isfinite(arr)
            den=self.W@ok.astype('d');num=self.W@np.nan_to_num(arr)
            reps=np.divide(num,den,out=np.full_like(num,np.nan),where=den>0)
            q=np.nanquantile(reps,[.025,.975,.003125,.996875],axis=0);point=np.nanmean(arr,axis=0)
            for j,k in enumerate(kk):stats[k]=(point[j],*q[:,j])
        for k,r,f,main in self.requests:
            mean,lo,hi,l8,h8=stats[k];r[f]=mean;r[f+'_lo']=l8 if main else lo;r[f+'_hi']=h8 if main else hi
def boot(pool,n):
    src=PARENT/f'BOOTSTRAP/{pool}.npz';p=path(f'BOOTSTRAP/{pool}.npz');shutil.copyfile(src,p)
    stored=readz(p,'question_indices')['question_indices'];gen=np.random.Generator(np.random.PCG64(SEED_BOOT[pool]))
    W=np.empty((10000,n),dtype='d')
    for i in range(0,10000,100):
        idx=gen.integers(0,n,(100,n),dtype=np.int64)
        check(np.array_equal(idx,stored[i:i+100]),'original bootstrap indices')
        W[i:i+100]=np.stack([np.bincount(z,minlength=n) for z in idx])
    return W
def pool_results(pool,absolute,official,aux,main,baseline):
    d=Data(pool,True);check(d.n.min()>=8 and d.n.max()<=16,'target coverage')
    data=readz(ROOT/f'RAW/{pool}.npz');g=readz(PARENT/f'GROUPS/{pool}.npz');old=readz(PARENT/f'QUESTION/{pool}.npz')
    qv={};narrow_error=0.;perseed={}
    for src,c in [(str(s),a) for s in SEEDS for a in CONDS]+[('shared','Majority')]:
        maj=c=='Majority';z=None if maj else data[f'{src}/{c}'];arr={}
        if not maj:
            arr.update({('B',k):v for k,v in outcomes(z,d).items()})
        for k in ('1','2','4','8'):
            v,frac=official_fixed(z,d.y,g['K'+k],data['vote'+k] if maj else None);arr['A',k]=v
            if k=='8':
                if not maj:
                    check(np.array_equal(frac,common_best(z,d.y,d.g)/840),'official grouping')
                    pair,auc=pair_auc(z,d);qv[f'Pair/{src}/{c}']=pair
                    pair_value=float(np.nanmean(pair)*100);auc_value=auc*100
                else:pair_value=None;auc_value=None
                r=dict(pool=pool,source=src,condition=c,questions=len(d.n),candidates=len(d.cid),groups=50*len(d.n),Best=float(100*v[:,0].mean()),Pair=pair_value,AUROC=auc_value);official.append(r);perseed[src,c]=r
        allv=all_members(z,d,data['voteAll'] if maj else None);arr['A','All']=allv;arr['A','16']=np.where((d.n==16)[:,None],allv,np.nan)
        for key,v in arr.items():
            form,k=key;qv[f'{form}/{src}/{c}/{k}']=v
            if not maj and width(c)==96:
                oldv=old[f'{form}/{src}/{parent_arm(c)}/{k}'];ok=np.isfinite(v)
                check(np.array_equal(ok,np.isfinite(oldv)),'archived availability')
                delta=float(np.max(abs(v[ok]-oldv[ok]))) if np.any(ok) else 0.
                narrow_error=max(narrow_error,delta);check(delta<=1e-12,'narrow original question array')
            if not maj and form=='B' and k=='1':
                check(np.array_equal(v[:,0],np.array([d.y[ix].mean() for ix in d.rows])) and np.all(v[:,2]==0),'exact K1')
            if not maj and form=='B' and k=='All':np.testing.assert_allclose(allv,v,atol=1e-12,rtol=0,equal_nan=True)
    one=qv['A/shared/Majority/1']
    for key,v in qv.items():
        if key.startswith('A/') and key.endswith('/1'):np.testing.assert_array_equal(v,one)
    for c in CONDS:
        group=[perseed[str(s),c] for s in SEEDS];official.append(dict(pool=pool,source='equal',condition=c,questions=len(d.n),candidates=len(d.cid),groups=50*len(d.n),**{k:np.mean([z[k] for z in group]) for k in ('Best','Pair','AUROC')}))
    pack(f'QUESTION/{pool}.npz',questions=d.names,n=d.n,**qv)
    # Raw answer codes come from the archived SCCR evaluation identity. No answer text is needed in the review pack.
    codes={};encoded=[]
    with Path(assets()['splits'][pool]['canonical']['path']).open() as f:
        for i,line in enumerate(f):
            v=json.loads(line);key=v.get('answer_key');tag=('answer',str(key)) if key is not None and str(key).strip() else ('unparsed',d.q[i],int(d.cid[i]))
            if tag not in codes:codes[tag]=len(codes)
            encoded.append(codes[tag])
    pack(f'REVIEW_INPUT/{pool}.npz',labels=d.y,answer_code=np.asarray(encoded,'i4'))
    reducer=Intervals(boot(pool,len(d.n)));sources=list(map(str,SEEDS))
    for form,arms in [('A',(*CONDS,'Majority')),('B',CONDS)]:
        for k in KSET:
            mats={}
            for c in arms:
                keys=['shared'] if c=='Majority' else sources;mt={s:qv[f'{form}/{s}/{c}/{k}'] for s in keys}
                mt['equal']=np.stack(list(mt.values())).mean(0);mats[c]=mt
            for scope,mask in [('all',np.ones(len(d.n),bool)),('n16',d.n==16)]:
                if scope=='all' and k=='16':continue
                for c in arms:
                    for s,v in mats[c].items():
                        if c=='Majority' and s=='equal':continue
                        incl=mask&np.isfinite(v[:,0]);row=dict(pool=pool,form=form,k=k,scope=scope,source=s,condition=c,q=int(incl.sum()),candidates=int(d.n[incl].sum()))
                        for j,field in enumerate(FIELDS):
                            column=np.where(mask,v[:,j]*100,np.nan)
                            if j<3:reducer.add(column,row,field)
                            else:row[field]=float(np.nanmean(column)) if np.isfinite(column).any() else None
                        absolute.append(row)
                for s in [*sources,'equal']:
                    for j,field in enumerate(FIELDS[:3]):
                        mat={c:mats[c][s][:,j] for c in CONDS}
                        for name,delta in effects(mat).items():
                            val=np.where(mask,delta*100,np.nan);row=dict(pool=pool,form=form,k=k,scope=scope,source=s,field=field,effect=name,q=int(np.isfinite(val).sum()))
                            reducer.add(val,row,'pp');aux.append(row)
                            if s=='equal' and field=='Best' and form=='A' and k=='8' and scope=='all':
                                r=dict(pool=pool,effect=name,q=len(d.n),family=8,reps=10000,seed=SEED_BOOT[pool]);reducer.add(val,r,'pp',True);main.append(r)
                    if form=='A' and scope=='all' and k=='8':
                        ref96=(mats['F96'][s][:,0]-mats['P96'][s][:,0])*100
                        baseline.append(dict(pool=pool,source=s,effect='Delta_96',pp=ref96.mean(),q=len(d.n)))
    reducer.finish()
    return dict(narrow_question_array_max=narrow_error,raw_questions=len(d.n),n16=int((d.n==16).sum()),n_ge8=int((d.n>=8).sum()))
def judge(rr):
    result={}
    for pool in POOLS:
        b={}
        for r in [x for x in rr if x['pool']==pool]:
            lo=float(r['pp_lo']);hi=float(r['pp_hi'])
            b[r['effect']]=dict(positive=lo>0,negative=hi<0,practical_positive=lo>1,practical_negative=hi< -1,equivalent=lo>=-1 and hi<=1,retained=lo> -1)
        b['strong_capacity_competition']=b['G_P']['practical_positive'] and b['J']['negative']
        b['practical_gap_contraction']=b['J']['practical_negative']
        b['wide_FSA_practical_advantage']=b['Delta_384']['practical_positive']
        result[pool]=b
    return result
def main():
    setup();verify_lock('CODE_LOCK.json');seal=js(ROOT/'PREDICTIONS_SEALED.json')
    for r in seal['raw']+js(ROOT/'TARGET_SEAL.json')['locked']:pin(r)
    a=[];off=[];aux=[];primary=[];base=[];coverage={};tic=time.perf_counter()
    for p in POOLS:coverage[p]=pool_results(p,a,off,aux,primary,base);log('BUDGET_PASS',p)
    check(len(primary)==8,'new family m=8');historical=readrows(PARENT/'PRIMARY_SIM6.csv')
    for q in [r for r in base if r['source']=='equal']:
        old=next(r for r in historical if r['pool']==q['pool'] and r['contrast']=='FSA-P');check(abs(q['pp']-float(old['delta_pp']))<1e-10,'original unrounded Delta96')
    for n,rr in [('OFFICIAL_ABSOLUTES.csv',off),('BUDGET_ABSOLUTES.csv',a),('AUX_EFFECTS.csv',aux),('PRIMARY_SIM8.csv',primary),('DELTA96_REFERENCE.csv',base)]:table(n,rr)
    save('G2_RESULTS.json',dict(status='EVALUATED',family=8,decision=judge(primary),coverage=coverage,aux_rows=len(aux),absolute_rows=len(a),elapsed_s=time.perf_counter()-tic,end=clock()));log('G2_PASS')
if __name__=='__main__':main()
