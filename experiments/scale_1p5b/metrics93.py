from common85 import *
E=EX/'P4-EXT-01'; ABL=EX/'P4-ABL-01'; BR=EX/'P4-BRIDGE-01'; NA='NA'
BBS=('QM7','QM1.5'); EXT={'E':'Endpoint','Majority':'SC（独立多数投票）','CL':'CLUE-last','CA':'CLUE-all','OC':'CLUE WO03/06（补充）','HS':'HSRM','SW21':'SWIFT/ELHSR L21','SW28':'SWIFT L28 Full','LiLaVe':'LiLaVe','SG28':'SG-LDSV 同层 L28','SG21':'SG-LDSV 原生 L21','FSA96':'FSA-K8','Oracle':'Oracle'}
RMS={'Eurus':'Eurus-RM-7B','Skywork':'Skywork-Reward-Llama-3.1-8B-v0.2','Intern':'InternLM2-1.8B-Reward'}
MISSING={'CA':'QM1.5 欠缺可核的全层原生分数','SG28':'QM1.5 欠缺同层 L28 原生分数'}
def mid(bb,k):
    if k in RMS or k in ('Majority','Oracle'):return k
    if k=='FSA96':return 'FSA96' if bb=='QM7' else 'QM15_FSA'
    return k+'__'+('QM' if bb=='QM7' else 'Q15')
def scopes(p,d,k):
    if k!='16':yield 'all',np.ones(len(d['n']),bool)
    yield 'n16',d['n']==16
    if p==POOLS[2] and k in ('1','2','4','8'):yield 'n_ge8',d['n']>=8
def profile(z,d):
    y=d['y'];out={};pv=pairvec(z,y,d['rows'])
    for k in KS:
        a=groupscore(z,y,choices(k,d))[0].mean(1);b=all_uniform(z,y,d,k)
        if k in ('All','16'):near(a,b,'A=B complete set');b=a.copy()
        out['A',k]=a;out['B',k]=b
    return out,pv,area(z,y)
def orac(d):return {(t,k):v for k in KS for t,v in zip(('A','B'),oracle(d,k)[:2])}
def rr_budget(p,bb,name,id_,sel,d,v,o,missing=''):
    ar=[];n=d['n']
    for form in ('A','B'):
        for k in KS:
            for scope,mask in scopes(p,d,k):
                z=v.get((form,k));oo=o[form,k][mask];bz=None if z is None else z[mask];loss=NA if bz is None else float(np.mean(oo-bz)*100)
                if bz is not None:
                    ck(np.all(bz>=-1e-12) and np.all(bz<=oo+1.e-12),'oracle bounds')
                    if k=='1':near(bz,oo,'K1 exact');loss=0.
                ar.append(dict(backbone=bb,pool=p,method=name,method_id=id_,form=form,k=k,scope=scope,questions=sum(mask),candidates=n[mask].sum(),sources='/'.join(map(str,sel)),Best=NA if bz is None else 100*bz.mean(),Oracle=100*oo.mean(),selection_loss=loss,availability=missing or ('独立 SC 无逐候选排序' if z is None else 'verified')))
    return ar
def whole(rows):
    return {v['k']:v['Best'] for v in rows if v['scope']=='all' and v['form']=='A'}
def means(arr):return {k:np.mean([v[k] for v in arr],axis=0) for k in arr[0]}
def scvec(meta,d,k):return d['y'][meta['vote'+('All' if k in ('All','16') else k)]].reshape(len(d['n']),-1).mean(1)
def native_main():
    inventory=readcsv(E/'INVENTORY.csv');costs=readcsv(E/'PARAMETERS_AND_COSTS.csv');refmain={(r['pool'],r['method_id']):r for r in readcsv(E/'BENCHMARK_MAIN.csv')};oldbud={(r['pool'],r['method_id'],r['form'],r['k'],r['scope']):r for r in readcsv(E/'BUDGET_ABSOLUTES.csv')};sealed=J(E/'FAMILY_LOCK.json')['locks'];params=[];bud=[];tables=[];sources=[];missing=[];anchors=[];assets=[];coverrows=[];layers=[];qn={};cost_map={'E__Q15':'207317','HS__Q15':'1973761','SG21__Q15':'617956','Intern':'1699581952'}
    for p in POOLS:
        d=data(p);gfile=E/f'BINDINGS/{p}.npz';sfile=E/f'FROZEN_SCORES/{p}.npz';met=npz(gfile);raw=np.load(sfile,allow_pickle=False);o=orac(d);qq={};cache={}
        for f in (gfile,sfile):
            eq(sha(f),sealed[str(f.relative_to(E))],'EXT frozen seal');assets.append(dict(split=p,role='EXT archived candidate binding or scores',**ref(f)))
        eq(d['q'],met['question'].astype(str),'qids');eq(d['cid'],met['candidate_id'],'candidate id');eq(d['y'],met['labels'],'labels');eq(d['groups'],met['groups'],'R9 slots');eq(d['names'],met['questions'].astype(str),'qname')
        qn[p]=len(d['n']);eq(int((d['n']==16).sum()),dict(zip(POOLS,[916,744,16]))[p],'fixed16 coverage')
        for k in KS:
            g=choices(k,d);valid=g>=0;yy=d['y'][g.clip(0)]&valid
            for scope,mask in scopes(p,d,k):
                n=valid[mask].sum(2);c=yy[mask].sum(2);coverrows.append(dict(pool=p,k=k,scope=scope,questions=sum(mask),candidates=d['n'][mask].sum(),groups=n.size,min_k=n.min(),max_k=n.max(),pure_correct=(n==c).sum(),pure_incorrect=(c==0).sum(),mixed=((c>0)&(c<n)).sum(),candidate_binding_sha=sha(gfile)))
        for bb in BBS:
            for k,name in dict(EXT,**({a:RMS[a] for a in (('Eurus','Skywork') if bb=='QM7' else ('Intern',))})).items():
                id_=mid(bb,k)
                if id_=='QM15_FSA':continue
                value={};pv=av=NA;why='';sel=[];inv=[v for v in inventory if v['pool']==p and v['method_id']==id_ and v['grade']=='A'];level=inv[0]['layer_or_input'] if inv else '';nparam=NA;cat='冻结表示上的原生读出';hw='详见成本表';pr='';cls='RM' if k in RMS else 'native'
                if bb=='QM1.5' and k in MISSING:
                    why=MISSING[k];level='all' if k=='CA' else 'L28';missing.append(dict(backbone=bb,pool=p,method_id=id_,method=name,reason=why,action='保留 NA'))
                elif k=='Oracle':
                    value=o;sel=['oracle'];nparam=0;cat='标签上限';level='候选组标签'
                elif k=='Majority':
                    value={('A',kk):scvec(met,d,kk) for kk in KS};sel=['det'];nparam=0;cat='组内答案投票';level='答案键'
                else:
                    sel=[v['source'] for v in inv if id_+'/'+v['source'] in raw.files];ck(len(sel) in (1,3),('source count',id_,p,sel));allv=[];pvals=[];avals=[]
                    for s in sel:
                        row=next(v for v in inv if v['source']==s);z=raw[id_+'/'+s];eq(ah(z),row['score_array_sha256'],'archived score array '+id_);v,pair,auc=profile(z,d);allv.append(v);pvals.append(pair);avals.append(auc);sources.append(dict(backbone=bb,pool=p,method_id=id_,source=s,Best=100*v['A','8'].mean(),Pair=100*pair.mean(),AUROC=100*auc,score_array_sha256=ah(z)))
                    value=means(allv);pv=100*np.mean(pvals);av=100*np.mean(avals);nparam=cost_map.get(id_,inv[0]['deployment_parameters']);pr='|'.join(v['score_array_sha256'] for v in inv);cat=('独立奖励模型' if k in RMS else '树模型' if k=='LiLaVe' else '中心统计' if k in ('CA','CL','OC') else '读出')
                    for v in [c for c in costs if c['pool']==p and c['method_id']==id_ and c['source'] in sel]:
                        ww=dict(v);ww['deployment_parameters']=cost_map.get(id_,ww['deployment_parameters']);ww['backbone_comparison']=bb;ww['layer']=level;ww['parameter_supplement']='Task33 TABLE_1P5B_EFFICIENCY / EXT-01 EVIDENCE 03' if id_ in cost_map else '';params.append(ww)
                if k=='FSA96':nparam=469473;cat='前端+头，新增头 6337'
                if k in ('Majority','Oracle'):params.append(dict(pool=p,method_id=id_,method=name,source=sel[0],backbone_comparison=bb,added_training_parameters=0,deployment_parameters=0,parameter_scope=cat))
                rb=rr_budget(p,bb,name,id_,sel,d,value,o,why);bud+=rb
                for row in rb:
                    old=oldbud.get((p,id_,row['form'],row['k'],row['scope']))
                    if old and row['Best']!=NA and old['availability']=='verified':near(float(old['Best']),row['Best'],'old budgets '+str((p,id_,row['form'],row['k'],row['scope'])),1e-9,1e-12)
                main=whole(rb)
                if not why:
                    for kk in KS:
                        if ('A',kk) in value:qq[id_+'/A/'+kk]=value['A',kk]
                        if ('B',kk) in value:qq[id_+'/B/'+kk]=value['B',kk]
                    if (p,id_) in refmain:
                        row=refmain[p,id_];near(main['8'],float(row['Best']),'EXT official source')
                        if pv!=NA:near(pv,float(row['Pair']),'EXT strict pair');near(av,float(row['AUROC']),'EXT AUROC')
                        anchors.append(dict(backbone=bb,pool=p,method=name,old_Best=row['Best'],replay_Best=main['8'],diff_pp=main['8']-float(row['Best'])))
                tables.append(dict(backbone=bb,pool=p,method=name,method_id=id_,class_=cls,**{'Best'+kk:main[kk] for kk in ('1','2','4','8','All')},Pair=pv,AUROC=av,parameters=nparam,resource=cat,layer=level,sources='/'.join(sel),source_count=len(sel),questions=len(d['n']),candidates=len(d['q']),sha256=pr or (sha(gfile) if not why else ''),missing=why))
        # The internal historical pair baseline is needed only for the paired cross-scale contrast.
        qq['P96/A/8']=np.mean([groupscore(raw['P96/'+str(s)],d['y'],d['groups'])[0].mean(1) for s in SEEDS],axis=0)
        pack(f'EXT_Q/{p}.npz',**qq);raw.close();log('archived external replay',p)
    for k,v in [('EXTERNAL_ROWS',tables),('EXTERNAL_BUD',bud),('EXTERNAL_SOURCE',sources),('EXTERNAL_COSTS',params),('EXTERNAL_LINEAGE',assets)]:table('STAGE/'+k+'.csv',v)
    for k,v in [('COVERAGE',coverrows),('MISSING_ASSETS',missing),('ARCHIVED_ANCHORS',anchors)]:table(k+'.csv',v)
    save('EXTERNAL_DONE.json',dict(time=ts(),anchors=len(anchors),source_rows=len(sources),archived_table_rows=len(tables),missing=len(missing)))
if __name__=='__main__':native_main()
