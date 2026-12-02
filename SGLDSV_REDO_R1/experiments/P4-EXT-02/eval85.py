from extcore85 import *
def maskscore(z,d,c,a):
    ix,ok,v,cnt=c;score=a*norm(z[ix],ok)+(1-a)*v;score=np.where(ok,score,-np.inf);top=ok&(score==score.max(2,keepdims=True));mask=np.sum(top*(1<<np.arange(score.shape[-1],dtype='u4')),axis=2,dtype='u4').astype('u2')
    return mask,(d['y'][ix]&top).sum(2)/top.sum(2)
def main():
    tic=time.perf_counter();ck(J(R/'G0_G1.json')['status']=='PASS','G1');fl=J(R/'FAMILY_LOCK.json');input_files=['TASK_v85.md','assets85.py','base85.py','common85.py','extcore85.py','gate85.py','eval85.py','ind85.py','SC_DEV_GRID.csv','SC_SELECTED_ALPHA.csv','SC_RULE_LOCK.json','FAMILY_LOCK.json','INVENTORY.csv','DEV_LINEAGE.csv','ASSET_STAGE.json','G0_G1.json'];files=[ref(R/n) for n in input_files]+[ref(f) for f in (R/'DEV').glob('*')]+[ref(E/f'{directory}/{p}.npz') for p in POOLS for directory in ('BINDINGS','FROZEN_SCORES','NATIVE','FUSIONS_Q')]
    seal=dict(files=files,tests='new fusion after seal',family=fl)
    if (R/'SELECTED_SEAL.json').exists():eq(seal,J(R/'SELECTED_SEAL.json'),'original seal')
    else:save('SELECTED_SEAL.json',seal)
    reg=readcsv(R/'INVENTORY.csv');native=readcsv(R/'NATIVE_REPLAY.csv');ptab=readcsv(E/'BENCHMARK_MAIN.csv');hist=readcsv(E/'BUDGET_ABSOLUTES.csv');bag=defaultdict(list)
    for p in POOLS:
        d=data(p);y=d['y'];raw=calibrated_parent(p);bn=npz(E/f'BINDINGS/{p}.npz');ng=npz(E/f'NATIVE/{p}.npz');ans=bn['answer_code'];dby={a['method']:a for a in reg if a['pool']==p};oldabs={(u['method_id'],u['form'],u['k'],u['scope']):u for u in hist if u['pool']==p}
        qz=dict(questions=d['names']);masks={};bud={};au=defaultdict(list);cx=defaultdict(list);group_hashes=[];srcout=[];parentdraw=npz(par(p)/f'BOOTSTRAP/{p}.npz','question_indices')['question_indices'];sup=[m for m in ALL if dby[m]['fusion']=='yes'];tableids=list(ALL)+[m+'+SC' for m in ALL if m not in ('Majority','HMR','WRF')]
        for k in KS:
            g=choices(k,d);cc=context(g,ans);oa,ob,(n,pos)=oracle(d,k);ii=majority(d,cc);orig=bn['vote'+('All' if k=='16' else k)];eq(ii.reshape(orig.shape),orig,'same SC');sc=y[ii].astype('d');cur={('Majority','A'):sc.mean(1)};qz[f'Majority/group/A/{k}']=sc.mean(1)
            bag['GROUP_COVERAGE']+=cover(p,k,d,(n,pos))
            for m in ALL:
                keys=[key for key in raw if key.split('/')[0]==m];aa=[];bb=[];ff=[]
                for key in keys:
                    z=raw[key];s=key.split('/')[1];nat=groupscore(z,y,g)[0];qa=nat.mean(1);qb=all_uniform(z,y,d,'All' if k=='16' else k);aa.append(qa);bb.append(qb);qz[f'{m}/{s}/A/{k}']=qa;qz[f'{m}/{s}/B/{k}']=qb
                    if m in sup:
                        a=float(dby[m]['alpha']);bits,f=maskscore(z,d,cc,a);q=f.mean(1);qz[f'{m}+SC/{s}/A/{k}']=q;ff.append(q);masks[f'{m}/{s}/{k}']=bits;group_hashes.append(dict(method=m,source=s,k=k,pool=p,ordered_winners_uint16_sha=ah(bits),number_groups=bits.size))
                        if k=='1':near(f,nat,'fusion @1');near(sc,nat,'SC @1')
                        if k=='8':srcout.append(dict(pool=p,method=m,source=s,alpha=a,native=100*qa.mean(),fused=100*q.mean(),SC=100*sc.mean()))
                        for scope,mask in populations(p,d,k):
                            for refname,refg in [('native',nat),('SC',sc)]:
                                bef=refg[mask];aft=f[mask];delta=aft-bef
                                bag['GROUP_TRANSITIONS'].append(dict(pool=p,scope=scope,k=k,method=m,source=s,reference=refname,questions=int(mask.sum()),groups=bef.size,fully_wrong_to_fully_correct=int(((bef==0)&(aft==1)).sum()),fully_correct_to_fully_wrong=int(((bef==1)&(aft==0)).sum()),gain_mass_pp=100*np.maximum(delta,0).mean(),loss_mass_pp=100*np.maximum(-delta,0).mean(),net_pp=100*delta.mean(),fractional_before_or_after=int((((bef>0)&(bef<1))|((aft>0)&(aft<1))).sum())))
                if aa:cur[m,'A']=np.mean(aa,0);cur[m,'B']=np.mean(bb,0)
                if ff:cur[m+'+SC','A']=np.mean(ff,0)
                if m in ('HMR','WRF') and k in ('8','All','16'):
                    v=ng[m+'/'+('All' if k=='16' else k)];cur[m,'A']=v;qz[f'{m}/group/A/{k}']=v
            for (m,form),v in cur.items():bud[m,form,k]=v;qz[f'{m}/equal/{form}/{k}']=v
            for scope,mask in populations(p,d,k):
                for m in tableids:
                    for form,o in [('A',oa),('B',ob)]:
                        v=cur.get((m,form));row=dict(pool=p,scope=scope,k=k,form=form,method=m,questions=int(mask.sum()),Best='NA',Oracle=100*o[mask].mean(),selection_loss='NA',availability='NA')
                        if v is not None:
                            row.update(Best=100*v[mask].mean(),selection_loss=100*(o-v)[mask].mean(),availability='verified')
                            if m in ALL:
                                old=oldabs.get((m,form,k,scope))
                                if old and old['Best']!='NA':near(row['Best'],float(old['Best']),'original matching budget')
                            if k=='1':near(v,o,'unbiased single')
                        elif m.endswith('+SC'):row['availability']='组依赖，B 不适用' if form=='B' else dby[m[:-3]]['reason']
                        elif m in ('Majority','HMR','WRF'):row['availability']='组依赖，B 不适用' if form=='B' else '相同随机槽位的组输出未归档'
                        else:row['availability']=dby[m]['reason']
                        bag['FUSION_BUDGET_ABSOLUTES'].append(row)
                for m in sup:
                    for refm in [m,'Majority']:
                        au[scope].append((dict(scope=scope,k=k,left=m+'+SC',right=refm), (cur[m+'+SC','A']-cur[refm,'A'])[mask]))
                    if m in RM:au[scope].append((dict(scope=scope,k=k,left='FSA96+SC',right=m+'+SC'),(cur['FSA96+SC','A']-cur[m+'+SC','A'])[mask]))
        for scope,items in au.items():
            v,_=statsrows(p,items,10000,1,parentdraw if scope=='all' else None);bag['FUSION_AUX_EFFECTS']+=v
        # Paired movements across budget on the very same questions. All vs 16 use distinct populations.
        for scope,km in [('all',('1','2','4','8','All')),('n16',('1','2','4','8','16'))]+([('n_ge8',('1','2','4','8','All'))] if p==POOLS[2] else []):
            mask=dict(populations(p,d,'8'))[scope];items=[]
            for m in tableids:
                for low,high in zip(km,km[1:]):
                    if (m,'A',low) in bud and (m,'A',high) in bud:items.append((dict(scope=scope,method=m,from_k=low,to_k=high), (bud[m,'A',high]-bud[m,'A',low])[mask]))
            rr,_=statsrows(p,items,10000,1,parentdraw if scope=='all' else None);bag['CROSS_K_EFFECTS']+=rr
        for family,m,listing in [('FUSION_PRIMARY_SIM9',9,fl['primary']),('FUSED_EXTERNAL_CONTRASTS',fl['m_ext'],fl['external'])]:
            items=[(dict(left=v['left'],right=v['right']),bud[v['left'],'A','8']-bud[v['right'],'A','8']) for v in listing if v['pool']==p]
            out,h=statsrows(p,items,100000,m,parentdraw,True);bag[family]+=out;save('BOOT/'+p+'_'+family+'.json',dict(seed=BOOT[p],reps=100000,first10000=ref(par(p)/f'BOOTSTRAP/{p}.npz'),index_hash_uint16=h,n=len(d['n']),m=m,method='PCG64 int64 row-major draws, byte hash as <u2'))
        for m in ALL:
            rr=dby[m];v=next((v for v in ptab if (v['pool'],v['method_id'])==(p,m)),{});fv=bud.get((m+'+SC','A','8'));bag['FUSION_MAIN'].append(dict(pool=p,method=m,name=rr['name'],sources=v.get('sources','NA'),native_Best=v.get('Best','NA'),native_Pair=v.get('Pair','NA'),native_AUROC=v.get('AUROC','NA'),SC=100*bud['Majority','A','8'].mean(),fused_Best=100*fv.mean() if fv is not None else 'NA',fused_Pair='NA',fused_AUROC='NA',alpha=rr['alpha'],reason=rr['reason']))
        bag['FUSION_PER_SOURCE']+=srcout;bag['WINNER_HASHES']+=group_hashes;pack('QUESTION/'+p+'.npz',**qz);pack('WINNERS/'+p+'.npz',**masks);log('budget and paired intervals',p)
    appendtables(bag);save('EVALUATION_DONE.json',dict(status='PASS',time=ts(),elapsed_s=time.perf_counter()-tic));log('passed')
if __name__=='__main__':main()
