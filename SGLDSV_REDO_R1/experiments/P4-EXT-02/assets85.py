from extcore85 import *
def main():
    tic=time.perf_counter();ck(J(E/'COMPLETE.json')['status']=='COMPLETE_AND_STOP' and J(EX/'P4-BRIDGE-01/INDEPENDENT.json')['status']=='PASS','reviewed parent')
    dd={};acc={};references={};proof={};ids={};AN={};audit=[];reasons={};bounds={};TAR={'gsm8k':POOLS[0],'math':POOLS[2]}
    prior=J(R1/'manifests/r9_e8_validation_subsets_seed2024.json');fix={};maps={}
    for ds,tar in TAR.items():
        for split,p in [('dev',ds+'_val'),('test',tar)]:
            d=data(p);dd[ds,split]=d
            ids[ds,split]={(a,int(b)):i for i,(a,b) in enumerate(zip(d['q'],d['cid']))}
            eq(len(ids[ds,split]),len(d['q']),'composite ids');bind(T/f'replay/{ds}_{split}.npz',d);bind(BF/f'inputs/{ds}_{"val" if split=="dev" else "test"}_binding.npz',d)
            if split=='dev':
                ans,meta=canon(p,d);AN[ds]=ans;proof[ds]=meta;lookup={str(a['problem_id']):a for a in prior['datasets'][ds]['problems']}
                for nm,rr,g in zip(d['names'],d['rows'],d['groups']):
                    for i,slots in enumerate(lookup[nm]['subsets_8']):eq(g[i][g[i]>=0],rr[slots],'legacy DEV ordered group')
                pack(f'DEV/{ds}_binding.npz',q=d['q'],cid=d['cid'],y=d['y'],questions=d['names'],groups=d['groups'],answers=ans)
        fix[ds]=calibrated_parent(tar)
    def add(ds,k,s,v,src,**extra):
        v=np.asarray(v,dtype='d');ck(len(v)==len(dd[ds,'dev']['q']) and np.isfinite(v).all(),(ds,k,s));key=k+'/'+str(s);acc[ds,key]=v;references[ds,key]=dict(domain=ds,method=k,source=s,rows=len(v),sha=ah(v),origin=str(src),origin_sha=sha(src),**extra)
    master=T/'TASK52_ALL_CANDIDATE_SCORES.csv.gz';allscore={}
    def collect(f,force=None,scope=None):
        with gzip.open(f,'rt') as h:
            for row in csv.DictReader(h):
                ds,sp=row['dataset'],row['split'];k=force or M.get((row['model'],row['variant']))
                if not k or sp not in ('dev','test') or (scope and (ds,sp)!=scope):continue
                s=sv(row['seed']);gi=ds,sp,k,s;d=dd[ds,sp]
                if gi not in allscore:allscore[gi]=np.full(len(d['q']),np.nan)
                a=allscore[gi];j=ids[ds,sp][row['problem_id'],int(row['candidate_id'])];ck(np.isnan(a[j]) and bool(int(row['label']))==d['y'][j],'score id/label');a[j]=float(row['score'])
    collect(master)
    for ds in TAR:
        for k,path in [('Flux7','flux/scores_7b_'),('Flux15','flux/scores_1p5b_'),('Eurus','eurus/scores_'),('Intern','intern/scores_')]:
            for sp in ['dev','test']:collect(T/f'added/{path}{ds}_{sp}.csv.gz',k,(ds,sp))
        for (domain,split,k,s),v in allscore.items():
            if domain!=ds or split!='dev':continue
            key=f'{k}/{s}';z=allscore[ds,'test',k,s];actual=fix[ds][key];er=float(np.max(abs(z-actual)));audit.append(dict(domain=ds,method=k,source=s,target_max_abs_diff=er,archive='Task52'))
            if not np.allclose(z,actual,rtol=1e-12,atol=1e-12):reasons[ds,k]=f'Task52 对应 TEST 原流与 v71 SHA 所指流数值存在差异，最大 {er:.7g}';continue
            pref={'Flux7':'flux/scores_7b_','Flux15':'flux/scores_1p5b_','Eurus':'eurus/scores_','Intern':'intern/scores_'}.get(k)
            f=T/f'added/{pref}{ds}_dev.csv.gz' if pref else master
            add(ds,k,s,v,f,test_max_abs_diff=er,identity_binding=str(T/f'replay/{ds}_dev.npz'))
        for s in SEEDS:
            for k,pararm in [('FSA96','FSA'),('P96','P')]:
                folder=par(ds)/f'FIT/{s}/{pararm}';rec=J(folder/'RECEIPT.json');e=rec['selected_epoch'];f=pin(J(folder/f'e{e:02}.json')['artifact']);v=npz(f,'dev_scores')['dev_scores'];eq(int(units(v,dd[ds,'dev']['y'],dd[ds,'dev']['groups']).sum()),rec['dev_units'],'parent Dev');add(ds,k,s,v,f,selected=str(pin(rec['selected'])),epoch=e)
            li=BF/f'results/lilave/QM/{ds}';r=J(li/f'seed_{s}.json');f=pin(r['dev_score']);z=npz(f);eq(z['candidate_rows'],np.arange(len(dd[ds,'dev']['cid'])),'LiLaVe row ordering');add(ds,'LiLaVe__QM',s,z['score'],f,weights=str(pin(r['weights'])),identity_binding=str(BF/f'inputs/{ds}_val_binding.npz'))
        pack(f'DEV/{ds}_scores.npz',**{k:v for (ds0,k),v in acc.items() if ds0==ds})
    table('DEV_LINEAGE.csv',list(references.values()));table('CROSS_ARCHIVE_IDENTITY.csv',audit)
    save('ASSET_STAGE.json',dict(status='PASS',elapsed_s=time.perf_counter()-tic,splits=proof,scope_limited_missing={ds+'/'+k:v for (ds,k),v in reasons.items()},historic_manifest=ref(R1/'manifests/r9_e8_validation_subsets_seed2024.json'),test_parent=ref(E/'SHA256SUMS.txt'),available={ds:sorted(c for (d,c) in acc if d==ds) for ds in TAR}));log('DEV asset lock',[(ds,len([k for d,k in acc if d==ds])) for ds in TAR])
if __name__=='__main__':main()
