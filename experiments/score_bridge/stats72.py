from core72 import *
from diagnose72 import r9box,masked_mean,compare_groups
def weights_boot(n,seed,parent=None):
    gen=np.random.Generator(np.random.PCG64(seed));out=np.empty((10000,n),dtype='f8');hs=hashlib.sha256()
    for st in range(0,10000,100):
        ii=gen.integers(n,size=(100,n),dtype=np.int64)
        if parent is not None:eq(ii,parent[st:st+100],'parent bootstrap indices');hs.update(ii.astype('uint16').tobytes())
        bins=np.bincount((ii+np.arange(100)[:,None]*n).ravel(),minlength=100*n);out[st:st+100]=bins.reshape(100,n)
    return out,hs.hexdigest()
class Stats:
    def __init__(self,p,d):
        self.pool=p;self.n=len(d['n']);self.d=d;self.pending=defaultdict(list);self.output=defaultdict(list);self.w={};self.vects={}
        seed=BOOT[p];parz=npz(par(p)/f'BOOTSTRAP/{p}.npz','question_indices')['question_indices'];self.w['all'],h=weights_boot(self.n,seed,parz)
        eq(h,ah(parz),'parent byte SHA');save('BOOT/'+p+'.json',dict(seed=seed,reps=10000,N=self.n,dtype=parz.dtype.str,index_bytes_sha256=h,source=ref(par(p)/f'BOOTSTRAP/{p}.npz')))
    def add(self,file,key,vec,scope='all',mask=None,scale=100):
        vec=np.asarray(vec,dtype='d');pick=mask if mask is not None else np.ones(self.n,bool);v=vec[pick];row=dict(pool=self.pool,scope=scope,questions=int(pick.sum()),**key)
        self.output[file].append(row)
        if not np.isfinite(v).any():row.update(point='NA',lo95='NA',hi95='NA',questions_with_values=0);return
        row['questions_with_values']=int(np.isfinite(v).sum());self.pending[scope].append((row,v*scale))
    def flush(self):
        for scope,items in self.pending.items():
            n=len(items[0][1])
            if scope not in self.w:self.w[scope],_=weights_boot(n,BOOT[self.pool])
            w=self.w[scope];cache={}
            for i in range(0,len(items),64):
                batch=items[i:i+64];cols=[];ident=[]
                for row,v in batch:
                    h=ah(v);ident.append(h)
                    if h not in cache and not any(a==h for a,_ in cols):cols.append((h,v))
                if cols:
                    X=np.column_stack([v for h,v in cols]);finite=np.isfinite(X);b=w@np.nan_to_num(X)
                    denom=np.float64(n) if finite.all() else w@finite.astype('d');b=np.divide(b,denom,out=np.full_like(b,np.nan),where=denom>0)
                    cis=np.nanquantile(b,[.025,.975,.0025,.9975],axis=0);pts=np.nanmean(X,axis=0)
                    for j,(h,v) in enumerate(cols):cache[h]=(pts[j],*cis[:,j])
                for (r,v),h in zip(batch,ident):
                    pt,lo,hi,sl,su=cache[h];r.update(point=pt,lo95=lo,hi95=hi)
                    if 'Z' in r:
                        r.update(sim_lo=sl,sim_hi=su);id=r['Z'];r['pass']=bool(sl> (-1 if id in ('Z1','Z2','Z3') else 1)) if id!='Z5' else bool(sl>=-1 and su<=1);r['loss_upper_lt_minus1']=bool(su< -1) if id in ('Z1','Z2','Z3') else 'NA'
def weighted_auc(z,y,owner,W):
    pos=z[y];negpos=np.flatnonzero(~y);sort=negpos[np.argsort(z[negpos],kind='stable')];neg=z[sort];le=np.searchsorted(neg,pos,'left');ri=np.searchsorted(neg,pos,'right');out=[]
    for st in range(0,len(W),40):
        w=W[st:st+40];pn=w[:,owner[y]];nn=w[:,owner[sort]];cum=np.pad(np.cumsum(nn,axis=1),((0,0),(1,0)));out.append((pn*(cum[:,le]+cum[:,ri])).sum(1)/(2*pn.sum(1)*nn.sum(1)))
    return np.concatenate(out)
def accumulate(p):
    d=data(p);y=d['y'];g=d['groups'];N=len(d['n']);ar=npz(R/f'SCORES/{p}.npz');pr=npz(R/f'PRERISK/{p}.npz');qr=npz(R/f'LISTS/{p}.npz');grad=npz(R/f'GRADIENT/{p}.npz');st=Stats(p,d);qv={};bag=defaultdict(list);aucboot=defaultdict(list);absp=[];budgetBest={};pred=[];owner=np.empty(len(y),'i4')
    for i,r in enumerate(d['rows']):owner[r]=i
    def record(file,rec,val,source,scope='all',mask=None,scale=100):
        st.add(file,dict(rec,source=str(source)),val,scope,mask,scale)
        key=file,tuple(rec.items()),scope,scale;bag[key].append((val,mask))
    def aucrow(rec,vals,pt):return dict(pool=p,scope='all',questions=N,questions_with_values=N,**rec,point=pt*100,lo95=float(np.quantile(vals,.025)*100),hi95=float(np.quantile(vals,.975)*100))
    for s in SEEDS:
        q=pr[f'{s}/q_rounded']
        for hd in HEADS:
            kk=f'{s}/{hd}/';a=ar[kk+'F'];b=ar[kk+'H0'];cen=pr[kk+'F_ideal'];e=pr[kk+'radius'];low,high=sides(cen,e,y);hideal=ar[kk+'H_ideal'];gdelta=ar[kk+'H_roundref']-pr[kk+'F_roundref']
            filedata,metrics,pe=compare_groups(a,b,gdelta,q,grad[kk+'g_rounded'],y,g,d['cid']);filedata.update(question_ids=d['names'])
            for m,v in metrics.items():
                is_score=m.startswith(('path_','cauchy_','relative','common','abs_winner','abs_opposite','original_cross','max_positive'))
                record('PATH_STATISTICS' if is_score else 'TRANSITIONS',dict(head=hd,metric=m),v,s,scale=1 if is_score else 100)
            qv[kk+'c']=metrics['abs_change']
            for inpname,z in [('F',a),('H0',b)]:
                br=groupscore(z,y,g)[0].mean(1);pv=pairvec(z,y,d['rows']);qv[kk+inpname]=br
                for m,v in [('Best',br),('Pair',pv)]:record('ABSOLUTE_METRICS',dict(head=hd,input=inpname,metric=m),v,s)
                aa=area(z,y);rep=weighted_auc(z,y,owner,st.w['all']);aucboot[hd,inpname].append((aa,rep));absp.append(aucrow(dict(head=hd,input=inpname,metric='AUROC',source=str(s)),rep,aa))
            for k in KS:
                gg=choices(k,d);A={};B={}
                for name,z in [('F',a),('H0',b),('F_ideal',cen),('H0_ideal',hideal),('low',low),('high',high),('Oracle',y.astype('d'))]:
                    A[name]=groupscore(z,y,gg)[0];B[name]=all_uniform(z,y,d,k)
                bl,bu,bf,ul,uu,supported=r9box(cen,e,y,gg)
                if k=='8':
                    filedata.update(box_low=bl,box_high=bu,U_low=ul,U_high=uu,U_common_support=supported,orig_ideal_best=bf)
                dn,upp,supB=exact_U(cen,e,y,d,k)
                for form,v in [('A',{n:j.mean(1) for n,j in A.items()}),('B',B)]:
                    near(np.maximum(v['low']-v['H0_ideal'],0),0,'ideal lower');near(np.maximum(v['H0_ideal']-v['high'],0),0,'ideal upper')
                    if k=='1':near(v['F'],v['H0'],'K1 equality');near(v['F'],v['Oracle'],'K1 oracle')
                    if k in ('All','16'):near(v['Oracle'],1,'mixed All Oracle')
                    for inpname in ('F','H0'):budgetBest[s,hd,inpname,form,k]=v[inpname]
                    for scope,mask in spans(p,d,k):
                        basekey=dict(head=hd,form=form,k=k)
                        for inpname in ('F','H0'):
                            val=v[inpname]
                            for m,tv in [('Best',val),('Oracle',v['Oracle']),('Loss',v['Oracle']-val)]:record('BUDGET_ABSOLUTES',dict(basekey,input=inpname,metric=m),tv,s,scope,mask)
                        record('BUDGET_EFFECTS',dict(basekey,contrast='H0-F'),v['H0']-v['F'],s,scope,mask)
                        bx={'lower':v['low'],'upper':v['high'],'width':v['high']-v['low'],'lower_minus_FP32_F':v['low']-v['F'],'upper_minus_FP32_F':v['high']-v['F'],'lower_minus_ideal_F':v['low']-v['F_ideal'],'upper_minus_ideal_F':v['high']-v['F_ideal'],'H0_minus_F_actual':v['H0']-v['F'],'H0_ideal_minus_lower':v['H0_ideal']-v['low'],'upper_minus_H0_ideal':v['high']-v['H0_ideal'],'actual_minus_lower':v['H0']-v['low'],'upper_minus_actual':v['high']-v['H0'],'question_zero_width':v['high']==v['low']}
                        if form=='A':
                            bx.update(group_zero_width=(bu==bl).mean(1),common_support=supported.mean(1),U_width_conservative=(uu-ul).mean(1),U_common_width=masked_mean(uu-ul,supported),box_common_width=masked_mean(bu-bl,supported),U_minus_box_common=masked_mean(uu-ul-(bu-bl),supported),U_lower=ul.mean(1),U_upper=uu.mean(1),empirical_group_outside=((A['H0']<bl-1e-12)|(A['H0']>bu+1e-12)).mean(1))
                        else:
                            wi=dn+upp;bw=v['high']-v['low'];ck(np.all(wi[supB]+1e-10>=bw[supB]),'strict uniform U');bx.update(common_support=supB,U_common_width=np.where(supB,wi,np.nan),box_common_width=np.where(supB,bw,np.nan),U_minus_box_common=np.where(supB,wi-bw,np.nan),U_lower=np.where(supB,v['F_ideal']-dn,np.nan),U_upper=np.where(supB,v['F_ideal']+upp,np.nan))
                        for m,vv in bx.items():record('INTERVAL_BOX_U',dict(basekey,metric=m),vv,s,scope,mask)
            pack(f'GROUP_DIAG/{p}/{s}_{hd}.npz',**filedata)
    for ss in SEEDS:
        for form in ('A','B'):
            for k in KS:
                f=budgetBest[ss,'FSA','F',form,k]-budgetBest[ss,'P','F',form,k]
                h=budgetBest[ss,'FSA','H0',form,k]-budgetBest[ss,'P','H0',form,k]
                for scope,mask in spans(p,d,k):
                    for label,v in [('Delta_F',f),('Delta_H0',h),('J0',h-f)]:
                        record('BUDGET_EFFECTS',dict(head='FSA and P',form=form,k=k,contrast=label),v,ss,scope,mask)
    for key,items in bag.items():
        file,rec,scope,scale=key;v=np.stack([a for a,_ in items]);valid=np.isfinite(v);av=np.divide(np.nansum(v,0),valid.sum(0),out=np.full(v.shape[1],np.nan),where=valid.sum(0)>0);st.add(file,dict(dict(rec),source='equal'),av,scope,items[0][1],scale)
    for (hd,name),vv in aucboot.items():
        a,bb=zip(*vv);absp.append(aucrow(dict(head=hd,input=name,metric='AUROC',source='equal'),np.mean(bb,axis=0),np.mean(a)))
    for hd in HEADS:
        for nm in ('F','H0','c'):qv[hd+'/'+nm]=np.mean([qv[f'{s}/{hd}/{nm}'] for s in SEEDS],axis=0)
    def diffs(src):
        pre='' if src=='equal' else str(src)+'/';g=lambda h,n:qv[pre+h+'/'+n]
        v={'H_FSA-F_FSA':g('FSA','H0')-g('FSA','F'),'H_P-F_P':g('P','H0')-g('P','F'),'Delta_F':g('FSA','F')-g('P','F'),'Delta_H0':g('FSA','H0')-g('P','H0')};v['J0']=v['Delta_H0']-v['Delta_F'];return v
    for src in (*SEEDS,'equal'):
        for k,v in diffs(src).items():st.add('AUX_CONTRASTS',dict(contrast=k,source=str(src)),v)
    primary={'Z'+str(POOLS.index(p)+1):'H_FSA-F_FSA'}
    if p==POOLS[1]:primary.update(Z4='Delta_H0',Z5='J0')
    for z,k in primary.items():st.add('PRIMARY_SIM5',dict(Z=z,contrast=k),diffs('equal')[k]);qv[z]=diffs('equal')[k]
    for hd in HEADS:
        c=qv[hd+'/c'];r=qr[hd+'/R_mask'];di=qr[hd+'/D_mask'];row=dict(pool=p,head=hd,N=N,n_selected=r.sum(),total_mean=c.mean(),R_captured_allq_mean=np.mean(c*r),D_captured_allq_mean=np.mean(c*di),R_selected_mean=c[r].mean(),D_selected_mean=c[di].mean(),list_overlap=(r&di).sum())
        row.update(R_capture=np.mean(c*r)/c.mean() if c.mean()>0 else 'NA',D_capture=np.mean(c*di)/c.mean() if c.mean()>0 else 'NA',abs_movement_sum=c.sum())
        for m,v in [('total',c),('R_captured',c*r),('D_captured',c*di),('R_minus_D_captured',c*(r.astype('d')-di))]:st.add('P68_AUX_CI',dict(head=hd,metric=m),v)
        pred.append(row)
    st.flush();st.output['ABSOLUTE_METRICS'].extend(absp);pack('QUESTION/'+p+'.npz',questions=d['names'],**qv)
    for name,values in st.output.items():table('PARTS/'+p+'/'+name+'.csv',values)
    table('PARTS/'+p+'/P68_3.csv',pred);log('G2_POOL',p)
def main():
    tic=time.perf_counter();ck(J(R/'H0_SEAL.json')['status']=='ALL_TARGETS_SEALED','seal')
    for p in POOLS:accumulate(p)
    for f in sorted((R/'PARTS'/POOLS[0]).glob('*.csv')):
        rows=sum([readcsv(R/'PARTS'/p/f.name) for p in POOLS],[])
        if f.name=='P68_3.csv':
            den=sum(float(r['total_mean']) for r in rows);aa=sum(float(r['R_captured_allq_mean']) for r in rows);bb=sum(float(r['D_captured_allq_mean']) for r in rows)
            rows.append(dict(pool='ALL_SIX',head='P+FSA',total_mean=den,R_captured_allq_mean=aa,D_captured_allq_mean=bb,R_capture=aa/den if den else 'NA',D_capture=bb/den if den else 'NA',direction=aa>bb if den else '不可识别'))
        table(f.name,rows)
    save('STATISTICS.json',dict(status='PASS',elapsed_s=time.perf_counter()-tic,end=ts()))
if __name__=='__main__':main()
