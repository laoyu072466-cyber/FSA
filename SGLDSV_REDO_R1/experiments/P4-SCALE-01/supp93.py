from metrics93 import *
from itertools import combinations,product
def main():
    ck(J(R/'INDEPENDENT.json')['status']=='PASS','independent gate');t=EX/'TPAMI3-SMALL-SCALE-AND-RM-01';eff=t/'TABLE_1P5B_EFFICIENCY.csv';rmpar=E/'EVIDENCE/03_ADDED_MODEL_PARAMETERS.csv';rmcost=E/'EVIDENCE/02_ADDED_POOL_COST_AND_ACCESS.csv';generation=EX/'P4-EXT-02/GENERATION_IDENTITY.json';fline=readcsv(R/'ASSETS_LINEAGE.csv')
    for f in (eff,rmpar,rmcost,generation,BR/'diagnose72.py',P08/'K1_EFFECTS.csv',P08/'K2_EFFECTS.csv',E/'INVENTORY.csv',E/'BENCHMARK_MAIN.csv',E/'BUDGET_ABSOLUTES.csv',E/'EVIDENCE/05_TABLE_LILAVE_1P5B_COST.csv'):
        if all(z['path']!=str(f) for z in fline):fline.append(dict(split='parent',role='published evidence',**ref(f)))
    table('ASSETS_LINEAGE.csv',fline)
    A=readcsv(R/'NATIVE_MAIN_A.csv');B=readcsv(R/'NATIVE_RM_A.csv');costs=readcsv(R/'PARAMETERS_AND_COSTS.csv');cl=[r for r in readcsv(eff) if r['method']=='CL' and r['record']=='native_training'];eq({r['stored_center_scalars'] for r in cl},{'3072'},'two stored CL centers');inv=readcsv(E/'INVENTORY.csv')
    for row in A:
        if row['method_id']=='CL__Q15':row.update(parameters='3072',resource='中心常驻标量，梯度参数 0')
        if row['method_id'].startswith('LiLaVe'):
            rec=next(r for r in costs if r['pool']==row['pool'] and r['method_id']==row['method_id']);row['resource']='树模型（见节点和模型字节）'
    table('NATIVE_MAIN_A.csv',A)
    for c in costs:
        if c['method_id']=='CL__Q15':c.update(added_training_parameters=0,deployment_parameters=3072,parameter_scope='两个1536维中心的常驻标量',hardware='CPU（历史中心统计）',historical_cost=next(r['wall_seconds'] for r in cl if r['train_domain']==dom(c['pool'])),cost_scope='原域中心拟合墙钟秒',parameter_supplement=str(eff))
        if c['method_id'] in RMS:
            mid=c['method_id'];mn={'Eurus':'Eurus-RM-7b','Intern':'internlm2-1_8b-reward','Skywork':'Skywork-Reward-Llama-3.1-8B-v0.2'}[mid];h=[r for r in readcsv(rmpar) if r['model'].lower()==mn.lower()];c['reward_readout']=h[0]['state_readout'] if h else '原生奖励头返回完整候选的最终标量';c['external_supervision']='冻结的外部偏好奖励模型，本任务拟合0'
            if h:eq(int(c['deployment_parameters']),int(h[0]['independent_reward_model_parameters']),'external params receipt')
            if mid!='Skywork' and c['pool']!=POOLS[1]:
                rec=next(r for r in readcsv(rmcost) if r['model'].lower()==mn.lower() and r['dataset']==dom(c['pool']) and r['split']=='test');c.update(historical_cost=rec['measured_historical_wall_seconds'],cost_scope=rec['scope_of_historical_time'],original_cost_record=rec['original_historical_cost_record'])
                f=Path(rec['original_historical_cost_record'])
                if f.exists():
                    j=J(f)
                    def gpu(obj):
                        if isinstance(obj,dict):
                            for k,v in obj.items():
                                if k.lower() in ('gpu_name','device_name','gpu_model') and isinstance(v,str) and len(v)>3:return v
                                w=gpu(v)
                                if w:return w
                    hw=gpu(j)
                    if hw:c['hardware']=hw
    table('PARAMETERS_AND_COSTS.csv',costs)
    exp={'E':('60.046/54.445/65.133','58.781/57.408/61.625'),'Majority':('68.508/75.271/67.265',)*2,'CL':('43.391/50.453/47.306','43.009/49.932/46.053'),'CA':('44.567/49.015/51.029',None),'OC':('45.424/41.644/53.629','46.412/43.678/51.971'),'HS':('72.269/67.983/65.088','69.811/69.454/64.982'),'SW21':('72.280/71.576/67.616','72.555/72.094/66.616'),'SW28':('63.425/66.082/62.147','65.215/66.148/67.475'),'LiLaVe':('62.642/67.987/58.145','52.840/58.457/55.165'),'SG28':('73.676/71.782/68.457',None),'SG21':('71.651/70.954/66.594','70.741/69.242/63.592'),'FSA96':('76.282/73.425/71.567',None)}
    anchors=[]
    for method,(one,two) in exp.items():
        for bb,val in zip(BBS,(one,two)):
            if val is None:continue
            for p,z in zip(POOLS,val.split('/')):
                row=next(v for v in A if v['backbone']==bb and v['pool']==p and v['method_id']==globals()['mid'](bb,method));err=near(float(row['Best8']),float(z),'v93 native rounded anchor',.000501,0);anchors.append(dict(pool=p,method=row['method'],backbone=bb,metric='Best8',v93_anchor=z,recomputed=row['Best8'],abs_pp=err))
    rmcheck={'Eurus':[(71.827,81.422,84.102),(74.894,80.479,84.636),(59.985,69.056,76.092)],'Skywork':[(77.438,87.469,87.769),(81.338,85.925,86.704),(64.100,72.277,72.801)],'Intern':[(70.575,80.469,80.841),(66.350,72.147,75.730),(54.756,63.103,65.043)]}
    for row in B:
        for k,v in zip(('Best8','Pair','AUROC'),rmcheck[row['method_id']][POOLS.index(row['pool'])]):
            e=near(float(row[k]),v,'RM published anchor',.000501,0);anchors.append(dict(pool=row['pool'],method=row['method'],backbone=row['backbone'],metric=k,v93_anchor=v,recomputed=row[k],abs_pp=e))
    sw=next(r for r in A if r['pool']==POOLS[2] and r['method_id']=='SW28__QM')
    for k,val in [('Pair',57.852),('AUROC',67.163)]:near(float(sw[k]),val,'QM7 MATH SWIFT',.000501,0)
    native_dev=readcsv(R/'NATIVE_DEV_REPLAY.csv')
    for ds,vs in [('gsm8k',(92.903,93.269,91.786)),('math',(85.709,82.730,83.258))]:
        vv=[r for r in native_dev if r['domain']==ds and r['method']=='cpu' and r['state']=='LEARNED'];near([np.mean([float(r[k]) for r in vv]) for k in ('official_R9','Pair','AUROC')],vs,'Task27 six printed DEV anchors',.00055,0)
    for p,expect in zip(POOLS,(43.604,52.655,46.141)):
        z=[r for r in A+B if r['pool']==p and r['Best1']!='NA'];near([float(v['Best1']) for v in z],expect,'all methods anchor A1',.000501,0)
    table('V93_DECLARED_ANCHORS.csv',anchors)
    profiles=[];formerr=0
    for ds in ('gsm8k','math'):
        d=data(ds+'_train');profiles_d=sorted(set((int(len(rr)),int(d['y'][rr].sum())) for rr in d['rows']))
        for n,m in profiles_d:
            k=min(8,n);D=math.comb(n,k)-math.comb(m,k)-math.comb(n-m,k);sw=sum(math.comb(n-i-j,k-2) for i in range(1,m+1) for j in range(1,n-m+1) if n-i-j>=k-2);eq(sw,D,'real support');profiles.append(dict(domain=ds,n=n,n_positive=m,n_negative=n-m,k=k,conditional_subsets=D))
    table('ACTUAL_TRAIN_LABEL_PROFILES.csv',profiles)
    for n in range(2,13):
        y=(np.arange(n)%3)==0;z=np.floor(np.arange(n)%5/2);rows=[np.arange(n)];d={'n':np.array([n]),'rows':rows,'full':np.arange(n).reshape(1,1,n),'y':y}
        for k in range(1,n+1):
            inds=np.array(list(combinations(range(n),k)));top=z[inds]==z[inds].max(1,keepdims=True);true=((top*y[inds]).sum(1)/top.sum(1)).mean();est=all_uniform(z,y,d,str(k))[0];formerr=max(formerr,near(true,est,'tie enumeration'))
    save('SUPPLEMENTAL_VERIFY.json',dict(time=ts(),rounded_anchors=len(anchors),max_rounded_difference=max(v['abs_pp'] for v in anchors),real_label_profiles=len(profiles),tied_subset_error=formerr,old_QM7_MATH_SWIFT_L28={'Best':'62.147','Pair':'57.852','AUROC':'67.163','asterisk':'旧符号含义未查明'},status='PASS'))
if __name__=='__main__':main()
