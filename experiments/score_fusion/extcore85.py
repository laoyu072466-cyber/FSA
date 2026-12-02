from common85 import *
import gzip
E=EX/'P4-EXT-01';R1=EX.parent;O=R1.parent/'SGLDSV_REDO';T=next(EX.glob('AIJ-Task52-Combined*'));BF=EX/'BASELINE-FINAL-01';SW=next(EX.glob('TAI-SWIFT-L28*'))
LIGHT=('E__QM','CL__QM','CA__QM','OC__QM','HS__QM','SW21__QM','SW28__QM','LiLaVe__QM','SG28__QM','SG21__QM')
RM=('QwenPRM','Flux7','Flux15','Eurus','Intern','DeepSeek','Mistral','Skywork','FsfairX')
ALL=('FSA96','P96','Majority',*LIGHT,*RM,'HMR','WRF')
GRID=tuple(round(i/10,1) for i in range(11))
M={('CLUE','lastlayer_response_span'):'CL__QM',('CLUE','all_layers_response_span'):'CA__QM',('HSRM','paper_reimplementation_reencoded_step_boundaries'):'HS__QM',('SG-LDSV','native_layer_21'):'SG21__QM',('SG-LDSV','matched_layer_28'):'SG28__QM',('QwenPRM','OFFICIAL_PRODUCT'):'QwenPRM',('Endpoint','historical'):'E__QM'}
def canon(p,d):
    f=pin(parents(p)['splits'][p]['canonical']);rows=[json.loads(l) for l in f.open()]
    eq([str(v['problem_id']) for v in rows],d['q'],'canonical questions');eq([v['candidate_index'] for v in rows],d['cid'],'canonical ids');eq([v['label'] for v in rows],d['y'],'canonical labels')
    lookup={};ans=[];conflict=0;dups=0
    for v in rows:
        a=v.get('answer_key');key=('answer',str(a)) if a is not None and str(a).strip() else ('unparsed',str(v['problem_id']),int(v['candidate_index']))
        lookup.setdefault(key,len(lookup));ans.append(lookup[key])
    ans=np.array(ans)
    for rr in d['rows']:
        lab=defaultdict(set)
        for j in rr:lab[ans[j]].add(bool(d['y'][j]))
        conflict+=sum(len(s)>1 for s in lab.values());dups+=len(rr)-len({rows[j]['solution_text'] for j in rr})
    return ans,dict(source=ref(f),conflicting_answer_groups=conflict,duplicate_texts=dups,unparsed=sum(k[0]=='unparsed' for k in lookup))
def bind(f,d):
    z=npz(f);eq(z['problem_id'].astype(str),d['q'],'source row ID');eq(z.get('candidate_id',z.get('candidate_index')).astype('i8'),d['cid'],'source candidate');eq(z['labels'].astype(bool),d['y'],'source labels')
    keys={str(x):i for i,x in enumerate(z['questions'])};eq(z['plan'][[keys[v] for v in d['names']]],d['groups'],'source slots')
def context(g,ans):
    ok=g>=0;ix=g.clip(min=0);a=ans[ix];cnt=((a[:,:,:,None]==a[:,:,None,:])&ok[:,:,None,:]).sum(3);frac=cnt/ok.sum(2,keepdims=True)
    return ix,ok,norm(frac,ok),cnt
def norm(v,ok):
    lo=np.where(ok,v,np.inf).min(2,keepdims=True);hi=np.where(ok,v,-np.inf).max(2,keepdims=True)
    return np.divide(v-lo,hi-lo,out=np.zeros_like(v,dtype='d'),where=ok&(hi>lo))
def fused(z,y,c,a):
    ix,ok,v,cnt=c;s=a*norm(z[ix],ok)+(1-a)*v;s=np.where(ok,s,-np.inf);top=ok&(s==s.max(2,keepdims=True));return (top&y[ix]).sum(2)/top.sum(2)
def majority(d,c):
    ix,ok,_,cnt=c;ids=d['cid'][ix];mod=ok&(cnt==np.where(ok,cnt,-1).max(2,keepdims=True));slot=np.where(mod,ids,np.iinfo(np.int64).max).argmin(2);return np.take_along_axis(ix,slot[:,:,None],2)[:,:,0]
def filename(ds,k,s):return f'{ds}/{k}/{s}'
def sv(z):return str(z) if str(z) in ('42','123','456') else 'det'
def calibrated_parent(p):
    return npz(E/f'FROZEN_SCORES/{p}.npz')
