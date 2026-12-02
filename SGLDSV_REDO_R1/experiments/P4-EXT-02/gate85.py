from extcore85 import *
def tests():
    tests=0;zero_diff=False
    for n in [1,2,4,5,6,7,8,16]:
        for b in [np.arange(n)%3,np.zeros(n),np.arange(n)]:
            for z in [np.zeros(n),np.arange(n,dtype='d'),-(np.arange(n)%4).astype('d')]:
                for y in [np.zeros(n,bool),np.ones(n,bool),np.arange(n)%2==0]:
                    g=np.arange(n).reshape(1,1,-1);gc=np.pad(g,((0,0),(0,0),(0,2)),constant_values=-1);perm=np.random.default_rng(2718).permutation(n);ctx=context(gc,b);rev=context(perm[None,None,:],b);votes=np.array([sum(v==b)/n for v in b])
                    for a in [0.,.3,.8,1.]:
                        zz=np.asarray(z,dtype='d');mm=lambda v:(v-v.min())/(v.max()-v.min()) if np.ptp(v)>0 else np.zeros_like(v)
                        w=a*mm(zz)+(1-a)*mm(votes);expect=y[w==w.max()].mean();near(fused(zz,y,ctx,a),expect,'scalar reference');near(fused(zz,y,rev,a),expect,'permutation');tests+=1
                    near(fused(zz,y,ctx,1),y[zz==zz.max()].mean(),'native endpoint')
                    if n==1:eq(fused(zz,y,ctx,0)[0,0],y[0],'single')
    b=np.array([0,0,1,1]);y=np.array([1,1,0,0],bool);z=np.zeros(4);c=context(np.arange(4)[None,None,:],b);eq(fused(z,y,c,0)[0,0],.5,'tie alpha0');eq(majority(dict(cid=np.arange(4)),c)[0,0],0,'SC representative');return tests
def main():
    tic=time.perf_counter();assets=J(R/'ASSET_STAGE.json');checks=tests();rec=J(E/'SUPPLEMENT_RECEIPTS.json');slots=ref(R1/'manifests/r9_e8_validation_subsets_seed2024.json')
    sources=[R1/'r1code'/f for f in ['hsrm_sc_supplement.py','clue_sc_supplement.py','cl_ldsv_p1_test_eval.py']]+[O/'vfrm/sc_grouping.py']+[R1/'manifests'/(a+'_SC_SUPPLEMENT')/'alpha_selection_frozen.json' for a in ('HSRM','CLUE')]
    oldlock=J(sources[-2]);eq(oldlock['alpha_grid'],GRID,'old grid')
    legacy=[];groups={};nativ=readcsv(E/'BENCHMARK_MAIN.csv');inv=readcsv(E/'INVENTORY.csv');sel=[];grid=[];avail=[];missing=[];anc=[];cmap=[]
    names={f['method_id']:f['method'] for f in nativ};gdata={}
    for ds in ('gsm8k','svamp','math'):
        f=O/f'analysis/gen_stats_original/{ds}_gen_stats.json';v=J(f);eq(Path(v['model']).name,'Qwen2-7B' if ds=='math' else 'Qwen2-1.5B','generator');gdata[ds]=dict(generator=Path(v['model']).name,seed=v['seed'],attempts=v['n_samples'],sampling=v['sampling'],evidence=ref(f),representation='Qwen/Qwen2.5-Math-7B',representation_revision=REV)
    save('GENERATION_IDENTITY.json',gdata)
    for p in POOLS:
        d=data(p);ans,meta=canon(p,d);b=npz(E/f'BINDINGS/{p}.npz');eq(b['answer_code'],ans,'answer keys');eq(b['groups'],d['groups'],'group matrix');eq(d['groups'],regen(d['names'],d['rows']),'R9 original RNG');eq(d['cid'],b['candidate_id'],'IDs');ctx=context(d['groups'],ans);eq(majority(d,ctx),b['vote8'],'SC representative')
        raw=calibrated_parent(p);question=npz(E/f'QUESTION/{p}.npz');fz=npz(E/f'FUSIONS_Q/{p}.npz');ng=npz(E/f'NATIVE/{p}.npz');groups[p]=dict(**meta,ordered_R9=d['groups'].shape,valid_min=int(d['n'].min()),n16=int((d['n']==16).sum()),n_ge8=int((d['n']>=8).sum()))
        for x in rec:
            if x['pool']!=p:continue
            for name in ['base_score','summary','alpha_lock','rule','answer_rule','origin']:pin(x[name])
            key=x['method_id']+'/'+x['source'];v=fused(raw[x['upstream_key']],d['y'],ctx,x['alpha']).mean(1)
            err=near(v,fz[key],'old question vector');near(v.mean(),x['archived_best'],'old published');legacy.append(dict(pool=p,method=x['method_id'],source=x['source'],upstream=x['upstream_key'],alpha=x['alpha'],Best=v.mean()*100,q_error=err,original= x['summary']['path']))
        for m in ALL:
            temp=[(k.split('/')[1],z) for k,z in raw.items() if k.split('/')[0]==m];parent=next((v for v in nativ if v['method_id']==m and v['pool']==p),None)
            if temp:
                vv=[]
                for s,z in temp:
                    bq=groupscore(z,d['y'],d['groups'])[0].mean(1);near(bq,question[m+'/'+s],'native question anchor');vv.append([bq.mean(),pairvec(z,d['y'],d['rows']).mean(),area(z,d['y'])])
                trip=np.mean(vv,0)*100
                for j in range(3):near(trip[j],float(parent[('Best','Pair','AUROC')[j]]),'native unrounded')
            elif m in ('Majority','HMR','WRF'):
                v=d['y'][b['vote8']].mean(1) if m=='Majority' else ng[m+'/8'];near(v,question[m+'/equal'],'native group anchor');trip=[100*v.mean(),'NA','NA']
            else:trip=['NA']*3
            anc.append(dict(pool=p,method=m,Best=trip[0],Pair=trip[1],AUROC=trip[2],status='NA' if trip[0]=='NA' else 'PASS'))
        for s in SEEDS:near(raw[f'OH__QM/{s}'],raw[f'HS__QM/{s}'],'HSRM alias')
    lock=dict(time=ts(),formula='alpha*minmax(candidate_score)+(1-alpha)*minmax(candidate_answer_count/valid_group_size)',normalization='independent in each evaluated group; constant -> 0; all original scores higher is better',grid=GRID,selection='one shared alpha per method and source domain; official DEV R9 Best8; average real sources equally; within 1e-15 of maximum choose smaller alpha; GSM transfers unchanged to SVAMP',outcome='all highest-scoring candidates receive equal probability; labels used only for final correctness, never grouping',unparsed='unique keyed by original problem ID and candidate ID',SC_only='highest vote count; among modal candidates choose minimum candidate ID',alpha1='native candidate rule',alpha0='modal candidates tie-averaged; may differ from SC-only',sources=[ref(f) for f in sources],groups=slots,prior_clean=ref(E/'COMPLETE.json'),original_replay=len(legacy),synthetic_checks=checks,cpu='25 CPU quota, 90 GiB; one numerical thread; CPU only',budget=dict(time_s=1800,bytes=2**30,forecast_time_s=720,forecast_bytes=260*2**20))
    save('SC_RULE_LOCK.json',lock);save('TARGET_BINDINGS.json',groups);table('LEGACY_REPLAY.csv',legacy);table('NATIVE_REPLAY.csv',anc)
    dest('SC_RULE_LOCK.md').write_text('''# 冻结的 SC 选择规则
原 HSRM 和旧 CLUE 的算法对每个实际组重新计算。每个候选获得原验证分数，以及该候选规范答案在组中的票数除以有效组长。两列各自在本组做 min–max 归一化，常数列全置零。融合分为 α×验证分＋(1−α)×票数分，最高分并列者按正确比例计分。未解析答案逐候选成组。答案键不使用正确标签。独立 SC 在同票时取最小候选 ID 所属答案。
每个方法及训练域只用原 DEV R9 Best@8，在 0、0.1、…、1 中按真实来源等权选一次。距离最大值不超过 1e−15 时取最小 α。GSM 的 α 同时评 GSM8K 与 SVAMP，MATH 单独选择。α=1 复现原候选评分。α=0 对最高票的全部候选一起处理并列，可能与独立 SC 的代表选择不同。逐文件收据见同名 JSON。\n''')
    historical_grid=readcsv(R1/'analysis/hsrm_sc_supplement/alpha_grid.csv')
    for ds in ('gsm8k','math'):
        d=dd=data(ds+'_val');b=npz(R/f'DEV/{ds}_binding.npz');raw=npz(R/f'DEV/{ds}_scores.npz');ctx=context(d['groups'],b['answers']);scored={}
        for m in ALL:
            sources=sorted(k.split('/')[1] for k in raw if k.split('/')[0]==m);need=['det'] if m in RM or m in ('CL__QM','CA__QM','OC__QM') else ['123','42','456'];why=''
            if m in ('Majority','HMR','WRF'):why='原生组选择，缺少组无关单候选评分定义'
            elif sources!=need:
                why=assets['scope_limited_missing'].get(ds+'/'+m) or {'OC__QM':'原归档保留质心、表示、DEV 网格与系数，独立逐候选 DEV 原分数未落盘，保留原 K8', 'SW21__QM':'原 L21 best/last checkpoint 和 DEV Pair 摘要齐备，评分归档仅有目标 TEST', 'SW28__QM':'原 L28 各轮 DEV Pair 与入选参数齐备，SCORE_STREAMS 仅含目标 TEST', 'Skywork':'原归档仅有目标池预测，未找到覆盖完整源域的 DEV 标量', 'FsfairX':'原归档仅有目标池预测，未找到覆盖完整源域的 DEV 标量', 'Mistral':'正式 ORM 仅封存目标池，DEV 试算不能覆盖完整源域', 'DeepSeek':'正式 ORM 仅封存目标池，DEV 试算不能覆盖完整源域'}.get(m,'未恢复覆盖所有真实来源的逐候选原生 DEV 分数')
            if why:
                missing.append(dict(domain=ds,method=m,reason=why));continue
            vals=[]
            for a in GRID:
                vv=[]
                for s in sources:
                    v=fused(raw[m+'/'+s],d['y'],ctx,a).mean(1).mean();vv.append(v);grid.append(dict(domain=ds,method=m,source=s,alpha=a,DEV_Best=100*v))
                    if m=='HS__QM':
                        h=next(x for x in historical_grid if x['scale']=='7b' and x['dataset']==ds and x['seed']==s and float(x['alpha'])==a);near(v,float(h['val_fused_best_at_8']),'old HSRM validation grid')
                vals.append(np.mean(vv));grid.append(dict(domain=ds,method=m,source='equal',alpha=a,DEV_Best=100*vals[-1]))
            a=next(a for a,v in zip(GRID,vals) if abs(v-max(vals))<=1e-15);sel.append(dict(domain=ds,method=m,sources='/'.join(sources),alpha=a,DEV_Best=100*max(vals)));scored[m]=a
        for p in (POOLS[:2] if ds=='gsm8k' else POOLS[2:]):
            raw_native={r['method'] for r in anc if r['pool']==p and r['status']=='PASS'}
            for m in ALL:
                eligible=m in scored and m in raw_native;avail.append(dict(pool=p,domain=ds,method=m,name=names.get(m,m),native='yes' if m in raw_native else 'NA',fusion='yes' if eligible else 'NA',alpha=scored.get(m,'NA') if eligible else 'NA',reason='' if eligible else next((z['reason'] for z in missing if z['domain']==ds and z['method']==m),'目标池原生分数缺失')))
                if eligible and m in LIGHT:cmap.append(dict(pool=p,left='FSA96+SC',right=m+'+SC'))
    ck(len(cmap)>0 and len(sel)>=12,'minimum');table('SC_DEV_GRID.csv',grid);table('SC_SELECTED_ALPHA.csv',sel);table('INVENTORY.csv',avail);table('MISSING_ASSETS.csv',missing)
    save('FAMILY_LOCK.json',dict(time=ts(),primary=[dict(pool=p,left='FSA96+SC',right=m) for p in POOLS for m in ('FSA96','Majority','P96+SC')],external=cmap,m_ext=len(cmap),m_primary=9,reps=100000,aux_reps=10000,seeds=BOOT,alias='OH exact native equivalent to HS; historical CLUE=OC, distinct from CL and CA; no other replicates in qualified list',RM='separate pointwise family'))
    save('G0_G1.json',dict(status='PASS',time=ts(),elapsed_s=time.perf_counter()-tic,synthetics=checks,legacy=len(legacy),anchored=sum(a['status']=='PASS' for a in anc),m=len(cmap)));log('G0/G1 passed',len(cmap),len(sel))
if __name__=='__main__':main()
