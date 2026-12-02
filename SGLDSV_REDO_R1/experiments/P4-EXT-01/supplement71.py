"""Replay the historical project's post-hoc SC supplement, restricted to its published K=8."""
from extcore import *
def normalized(x,g):
    hi=np.where(g,x,-np.inf).max(2,keepdims=True);lo=np.where(g,x,np.inf).min(2,keepdims=True)
    return np.divide(x-lo,hi-lo,out=np.zeros_like(x,dtype='d'),where=(hi>lo)&g)
def fusion(z,labels,g,ans,alpha):
    ok=g>=0;ix=g.clip(min=0);a=ans[ix];count=((a[:,:,:,None]==a[:,:,None,:])&ok[:,:,None,:]).sum(3)
    freq=count/ok.sum(2,keepdims=True);s=alpha*normalized(z[ix],ok)+(1-alpha)*normalized(freq,ok);s[~ok]=-np.inf
    top=s==s.max(2,keepdims=True);return ((labels[ix]&top).sum(2)/top.sum(2)).mean(1)
def supplement(rs,pt):
    registry=[];outputs=[];details=[];prior=J(P/'G0_ASSETS.json')
    for p in POOLS:
        raw=arr(P/f'FROZEN_SCORES/{p}.npz');b=arr(P/f'BINDINGS/{p}.npz');data={}
        for family,base in [('CLUE','OC'),('HSRM','OH')]:
            aid=R1/'analysis'/(family.lower()+'_sc_supplement');freeze=R1/'manifests'/(family+'_SC_SUPPLEMENT');summary=aid/'summary.csv'
            tab=csvrows(summary if family=='CLUE' else aid/'per_run_test.csv')
            for r in tab:
                if r['dataset']!=DATA[p]:continue
                bk={'7b':'QM','1p5b':'Q15'}[r['scale']];s=r.get('seed','det');key=base+'__'+bk;skey=key+'/'+s
                hist=next(rr for rr in rs if rr['pool']==p and rr['method_id']==key and rr['source']==s)
                alpha=float(r[family.lower()+'_alpha']);old=float(r[family.lower()+'_fused_best8'])
                f=aid/('summary.csv' if family=='CLUE' else 'per_run_test.csv');id='Fusion-'+family+'__'+bk
                v=fusion(raw[skey],b['labels'],b['groups'],b['answer_code'],alpha)
                check(abs(v.mean()-old)<1e-12,('original group fusion',p,id,s,v.mean(),old))
                row=hist.copy();row.pop('alias_of',None);row.pop('alias_max_score_difference',None)
                row.update(method_id=id,method=f'{family}+SC（历史项目融合） / {bk}',family='Fusion-'+family,category='项目历史融合',output='原生组选择；仅已发表官方 K8',source_key='source_method='+key,score_direction='组内融合最高分；并列正确比例',source_file=str(f),sha256=digest(f),checkpoint_or_source=hist['checkpoint_or_source'],score_array_sha256=hasharr(v),supervision_and_input='单候选原分数+组内答案频数；原始测试结果此前已访问',training_selection='源域 DEV 选 alpha='+str(alpha)+'；SVAMP 继承 GSM',paper_or_implementation='原项目事后补充融合（非独立外部论文方法）',missing='其余预算未留存正式前缀原生输出',parameter_scope='复用上游原读出；组规则无新增拟合权重',historical_cost='NA：旧资料未单列组选择耗时',cost_scope='原上游见独立登记',cost_and_parameter_evidence=str(freeze/'test_manifest.json'),warm_batch8_archived_ms='NA：融合未测',warm_scope='NA：融合未测',fusion_alpha=alpha,original_score_path=hist['source_file'])
                registry.append(row);data[id+'/'+s]=v
                orig=next(t for t in pt if t['pool']==p and t['method_id']==key and t['source']==s)
                outputs.append(dict(orig,method_id=id,score_context=row['output']))
                details.append(dict(pool=p,method_id=id,source=s,archived_best=old,alpha=alpha,upstream_key=skey,base_score=ref(Path(hist['source_file'])),summary=ref(f),alpha_lock=ref(freeze/'alpha_selection_frozen.json'),origin=ref(freeze/'test_manifest.json'),rule=ref(R1/'r1code/cl_ldsv_p1_test_eval.py'),answer_rule=ref(OLD/'vfrm/sc_grouping.py')))
        pack('FUSIONS_Q/'+p+'.npz',**data)
    save('SUPPLEMENT_RECEIPTS.json',details)
    rs.extend(registry);pt.extend(outputs)
