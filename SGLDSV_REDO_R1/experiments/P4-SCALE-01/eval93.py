from metrics93 import *
from train93 import ARMS,transform,features,calibration
import shutil,resource,itertools
sys.path.append(str(BR))
from diagnose72 import compare_groups
def row_method(p,k,pt,lo,hi):
    if k=='H0/FSA−F/FSA':
        return ('非劣' if lo>-1 else '实用损失' if hi< -1 else '非劣未决')
    if k=='J0':return '±1 pp 等效' if lo>-1 and hi<1 else '正向交互' if lo>0 else '负向交互' if hi<0 else '等效未决'
    if k=='FSA−P' and p!=POOLS[1]:return '非劣' if lo>-1 else '实用损失' if hi< -1 else '非劣未决'
    return '实用优势' if lo>1 else '正向' if lo>0 else '实用损失' if hi< -1 else '负向' if hi<0 else '未决'
def priors():
    q={}
    for p in POOLS:
        nm='PRIMARY_SIM5.csv' if dom(p)=='math' else 'PRIMARY_SIM6.csv'
        for x in readcsv(par(p)/nm):
            if x['pool']==p and x['contrast']=='FSA-P' and x['field']=='Best' and x['form']=='A' and x['k']=='8' and x['scope']=='all' and x.get('source','equal') in ('equal','equal_seed',''):
                q[p,'FSA−P']=(x['delta_pp'],x['lo_pp'],x['hi_pp'],nm+' m='+x['family'])
    for nm in ('K1_EFFECTS.csv','K2_EFFECTS.csv'):
        for v in readcsv(P08/nm):
            if v['seed']=='equal_seed' and v['metric']=='strict Pair-Macro' and v['comparison'] in ('M:LEARNED-INIT','S:LEARNED-INIT') and v['simultaneous_low']:
                q[v['pool'],v['comparison'][0]+' LEARNED−INIT']=(v['estimate'],v['simultaneous_low'],v['simultaneous_high'],'P08 '+v['family']+' m='+v['family_size'])
    for v in readcsv(BR/'PRIMARY_SIM5.csv'):
        name={'Z1':'H0/FSA−F/FSA','Z2':'H0/FSA−F/FSA','Z3':'H0/FSA−F/FSA','Z4':'H0/FSA−H0/P','Z5':'J0'}[v['Z']]
        q[v['pool'],name]=v['point'],v['sim_lo'],v['sim_hi'],'BRIDGE V72 同时97.5% m=5'
    return q
def main():
    torchenv();tic=time.monotonic();ck((R/'FITS_DONE.json').exists() and (R/'EXTERNAL_DONE.json').exists(),'first stages')
    prior=priors();native=readcsv(R/'STAGE/EXTERNAL_ROWS.csv');bud=readcsv(R/'STAGE/EXTERNAL_BUD.csv');costs=readcsv(R/'STAGE/EXTERNAL_COSTS.csv');per=readcsv(R/'STAGE/EXTERNAL_SOURCE.csv');line=readcsv(R/'ASSETS_LINEAGE.csv')
    if not any(v['role'].startswith('EXT archived') for v in line):line+=readcsv(R/'STAGE/EXTERNAL_LINEAGE.csv')
    primary={'A':[],'B':[],'C':[]};internal=[];bint=[];cross=[];trans=[];effects=[];act=[];traces=[];rs=J(R/'FITS_DONE.json')['fits']
    for z in rs:
        files=sorted((R/f"FIT/{z['domain']}/{z['source']}/{z['arm']}").glob('e*.json'))
        traces.extend(dict({k:v for k,v in J(f).items() if k not in ('weights','optimizer')},chosen=(J(f)['epoch']==z['selected_epoch']),weights_sha=J(f)['weights']['sha256'],optimizer_sha=J(f)['optimizer']['sha256']) for f in files)
    for split in SIZE:
        for s,st in itertools.product(SEEDS,('INIT','LEARNED')):
            q=npz(R/f'FEATURES/{split}/{s}_{st}.npz','M','S','p');state='INIT' if st=='INIT' else 'LEARNED';ca=[calibration(dom(split),s,state+'_'+op) for op in ('M','S')];act.append(dict(split=split,source=s,state=st,mean_activation_probability=q['p'].mean(),p_zero=np.mean(q['p']==0),p_one=np.mean(q['p']==1),all_zero_candidate=np.mean(np.all(q['M']==0,1)),mean_mu=q['M'].mean(),mean_Std=q['S'].mean(),active_train_mean_cols=sum(ca[0]['std']>=1e-6),active_train_std_cols=sum(ca[1]['std']>=1e-6)))
    for p in POOLS:
        ds=dom(p);d=data(p);o=orac(d);yy=d['y'];g=d['groups'];qout={};sout={};prof=defaultdict(list);pv=defaultdict(list);avs=defaultdict(list);tsrc=defaultdict(list);ext=npz(R/f'EXT_Q/{p}.npz');old=ext['FSA96/A/8']-ext['P96/A/8'];bootstrap_file=par(p)/f'BOOTSTRAP/{p}.npz';bs=npz(bootstrap_file,'question_indices')['question_indices']
        for s in SEEDS:
            for arm in ARMS:
                ww=npz(R/f'SELECTED/{ds}/{s}_{arm}.npz',*RHO);w=list(ww.values());xf=transform(p,s,arm);zf=score32(xf,w)
                for mode in (('F','H0') if arm in HEADS else ('probe',)):
                    method=mode+'/'+arm if arm in HEADS else arm;z=zf if mode!='H0' else score32(transform(p,s,arm,True),w);sout[method+'/'+str(s)]=z;v,pa,auc=profile(z,d);prof[method].append(v);pv[method].append(pa);avs[method].append(auc);qout[method+'/'+str(s)+'/pair']=pa
                    for (form,k),vals in v.items():qout[f'{method}/{s}/{form}/{k}']=vals
                    per.append(dict(backbone='QM1.5',pool=p,method_id=method,source=s,Best=100*v['A','8'].mean(),Pair=100*pa.mean(),AUROC=100*auc,score_array_sha256=ah(z),selected_epoch=next(ww['selected_epoch'] for ww in rs if ww['domain']==ds and ww['source']==s and ww['arm']==arm)))
                    if mode=='H0':
                        f=(features(p,s,arm)-calibration(ds,s,arm)['mean'])/calibration(ds,s,arm)['denom'];h=(features(p,s,arm,True)-calibration(ds,s,arm)['mean'])/calibration(ds,s,arm)['denom'];fr=npz(R/f'FEATURES/{p}/{s}_LEARNED.npz','p','v_plus','S','S0');q=(fr['S']-fr['S0'])/calibration(ds,s,arm)['denom'][32:];delta,gg,_=path64(f,h,q,w);dims,vec,er=compare_groups(zf,z,delta,q,gg,yy,g,d['cid'])
                        D=(fr['p']*fr['v_plus']).mean(1);shift=q.mean(1);l2=np.linalg.norm(q,axis=1);actual=z.astype('d')-zf;rawv={'D_p_vplus':D,'standardized_shift':shift,'shift_L2':l2,'actual_score_delta':actual,'abs_actual_score_delta':abs(actual)}
                        for key,ar in rawv.items():vec[key]=np.array([ar[ix].mean() for ix in d['rows']])
                        pack(f'GROUP_DETAIL/{p}/{s}_{arm}.npz',**dims,**{'question_'+k:vv for k,vv in vec.items()},**{'candidate_'+k:vv for k,vv in rawv.items()})
                        for key,ar in vec.items():
                            tsrc[arm,key].append(ar);trans.append(dict(pool=p,arm=arm,metric=key,source=s,questions_with_values=np.isfinite(ar).sum(),point=np.nanmean(ar),unit='fraction / model-score native units'))
        allv={k:means(v) for k,v in prof.items()};pm={k:np.mean(v,axis=0) for k,v in pv.items()}
        for (arm,key),ls in tsrc.items():
            u=np.nanmean(ls,axis=0);trans.append(dict(pool=p,arm=arm,metric=key,source='equal',questions_with_values=np.isfinite(u).sum(),point=np.nanmean(u),unit='fraction / model-score native units'))
        for method,val in allv.items():
            ss=rr_budget(p,'QM1.5',method,method,SEEDS,d,val,o);bint+=ss;info=whole(ss);me=100*pm[method].mean();auc=100*np.mean(avs[method]);row=dict(pool=p,method=method,**{'Best'+kk:info[kk] for kk in ('1','2','4','8','All')},Pair=me,AUROC=auc,sources='42/123/456',head_params=6337 if '/' in method else 6325,frontend_params=200992)
            internal.append(row);qout[method+'/equal/pair']=pm[method]
            for (tag,k),arr in val.items():qout[f'{method}/equal/{tag}/{k}']=arr
            if method=='F/FSA':
                mid_='QM15_FSA';nrow=dict(backbone='QM1.5',pool=p,method='FSA-K8',method_id=mid_,class_='native',**{'Best'+kk:info[kk] for kk in ('1','2','4','8','All')},Pair=me,AUROC=auc,parameters=207329,resource='前端+头，新增头 6337',layer='block 28 / hook 27, pre-RMSNorm',sources='42/123/456',source_count=3,questions=len(d['n']),candidates=len(d['q']),sha256='|'.join(ah(sout['F/FSA/'+str(s)]) for s in SEEDS),missing='');native.append(nrow);bud+=[dict(v,method='FSA-K8',method_id=mid_) for v in ss]
                for s in SEEDS:
                    rec=next(ww for ww in rs if ww['domain']==ds and ww['source']==s and ww['arm']=='FSA');costs.append(dict(backbone_comparison='QM1.5',pool=p,method_id=mid_,source=s,method='FSA-K8',added_training_parameters=6337,deployment_parameters=207329,hardware='CPU',historical_cost=rec['seconds'],cost_scope='本次单来源单头训练墙钟秒',checkpoint_or_source=rec['selected']['sha256'],parameter_scope='200992 冻结前端 + 6337 新尾部，冻结 QM1.5 另计'))
        f=allv['F/FSA']['A','8'];pf=allv['F/P']['A','8'];h=allv['H0/FSA']['A','8'];hp=allv['H0/P']['A','8'];families={'A':[('FSA−P',f-pf)],'B':[(op+' LEARNED−INIT',pm['LEARNED_'+op]-pm['INIT_'+op]) for op in ('M','S')],'C':[('H0/FSA−F/FSA',h-f)]+([('H0/FSA−H0/P',h-hp),('J0',(h-hp)-(f-pf))] if p==POOLS[1] else [])}
        for fam,entries in families.items():
            group,_=statsrows(p,[(dict(contrast=key),u) for key,u in entries],10000,dict(A=3,B=6,C=5)[fam],bs)
            for t in group:
                ident=(p,t['contrast']);ck(ident in prior,('QM7 original missing',ident));qm7=prior[ident];t.update(family=fam,decision=row_method(p,t['contrast'],t['point'],t['lo'],t['hi']),QM7_point=qm7[0],QM7_lo=qm7[1],QM7_hi=qm7[2],QM7_source=qm7[3]);primary[fam].append(t)
        dd,_=statsrows(p,[(dict(contrast='(FSA−P)QM1.5−(FSA−P)QM7'),(f-pf)-old)],10000,1,bs);cross+=dd
        ex=[]
        for bb in BBS:
            left=allv['F/FSA'] if bb=='QM1.5' else {(form,k):ext[f'FSA96/{form}/{k}'] for form in ('A','B') for k in KS}
            for row in [u for u in native if u['backbone']==bb and u['pool']==p and u['method_id'] not in ('FSA96','QM15_FSA') and not u['missing']]:
                id_=row['method_id']
                for form in ('A','B'):
                    for k in ('1','2','4','8','All'):
                        key=f'{id_}/{form}/{k}'
                        if key in ext:ex.append((dict(backbone=bb,external_id=id_,method=row['method'],form=form,k=k),left[form,k]-ext[key]))
        effects+=statsrows(p,ex,10000,1,bs)[0]
        pack(f'SCORES/{p}.npz',**sout);pack(f'QUESTION/{p}.npz',questions=d['names'],**qout);log('models and stats',p)
    table('NATIVE_MAIN_A.csv',[v for v in native if v['class_']=='native']);table('NATIVE_RM_A.csv',[v for v in native if v['class_']=='RM'])
    table('NATIVE_BUDGETS_A_B.csv',bud);table('FIXED16.csv',[r for r in bud if r['scope']=='n16']);table('MATH_FIXED8.csv',[r for r in bud if r['scope']=='n_ge8']);table('EXTERNAL_BUDGET_EFFECTS.csv',effects);table('INTERNAL_BUDGETS.csv',bint);table('CROSS_SCALE.csv',cross)
    table('QM15_FSA_MAIN.csv',[r for r in internal if r['method'] in ('F/FSA','F/P')]);table('QM15_READABILITY.csv',[r for r in internal if '/' not in r['method']]);table('QM15_BRIDGE.csv',[r for r in internal if '/' in r['method']])
    for fam,size in [('A',3),('B',6),('C',5)]:eq(len(primary[fam]),size,'family size');table(f'PRIMARY_{fam}{size}.csv',primary[fam])
    table('PER_SOURCE.csv',per);table('TRANSITIONS.csv',trans);table('TRAIN_DEV_DIAGNOSTICS.csv',traces);table('ACTIVATION.csv',act);table('PARAMETERS_AND_COSTS.csv',costs)
    for src,name in [(ABL/'TRAIN_EVAL_K_MATRIX.csv','TRAIN_EVAL_K_MATRIX_QM7.csv'),(ABL/'ABLATION_MAIN.csv','QM7_SIX_ARMS.csv'),(ABL/'BUDGET_ABSOLUTES.csv','QM7_ABL_BUDGETS.csv'),(BR/'BUDGET_ABSOLUTES.csv','QM7_BRIDGE_BUDGETS.csv'),(BR/'PRIMARY_SIM5.csv','QM7_BRIDGE_SIM5.csv')]:
        shutil.copyfile(src,dest(name));line.append(dict(split='QM7',role='sealed_parent_table',**ref(src)))
    table('ASSETS_LINEAGE.csv',line);save('EVAL_DONE.json',dict(time=ts(),status='PASS',new_candidate_streams=sum(len(np.load(f).files) for f in (R/'SCORES').glob('*.npz')),seconds=time.monotonic()-tic))
if __name__=='__main__':main()
