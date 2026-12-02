from core72 import *
def r9box(s,e,y,g):
    low,up=sides(s,e,y);bl=groupscore(low,y,g)[0];bu=groupscore(up,y,g)[0];bf,top,nt=groupscore(s,y,g)
    ok=g>=0;ix=g.clip(min=0);lab=y[ix];pure=((lab&ok).sum(-1)==0)|((lab&ok).sum(-1)==ok.sum(-1))
    win=np.take_along_axis(ix,np.argmax(top,axis=2)[:,:,None],axis=2);danger=((lab!=y[win])&ok&(s[win]-s[ix]<=e[win]+e[ix])).any(2)
    unique=nt==1;sup=unique|pure;umin=np.where(sup,bf-((bf==1)&danger&unique),0.);umax=np.where(sup,bf+((bf==0)&danger&unique),1.)
    ck(np.all(umin<=bl+1e-12) and np.all(umax>=bu-1e-12),'conservative U encloses tight box')
    return bl,bu,bf,umin,umax,sup
def masked_mean(a,mask):
    v=np.where(mask,a,0).sum(1);n=mask.sum(1);return np.divide(v,n,out=np.full(len(v),np.nan),where=n>0)
def compare_groups(a,b,delta,q,gg,y,g,cid):
    vF,topF,ntF=groupscore(a,y,g);vH,topH,ntH=groupscore(b,y,g);ix=g.clip(min=0);ok=g>=0;lab=y[ix];mixed=((lab&ok).any(2)&((~lab)&ok).any(2))
    bits=(1<<np.arange(g.shape[2])).astype('u2');bitsF=(topF*bits).sum(2).astype('u1');bitsH=(topH*bits).sum(2).astype('u1')
    def representative(mask):
        return np.take_along_axis(ix,np.argmin(np.where(mask,cid[ix],np.iinfo('i4').max),axis=2)[:,:,None],axis=2)[:,:,0]
    winner=representative(topF);opp=ok&(lab!=y[winner][:,:,None]);opp_score=np.where(opp,a[ix],-np.inf);runner=representative(opp&(opp_score==opp_score.max(2,keepdims=True)))
    i=winner[mixed];j=runner[mixed];gi,gj=gg[i],gg[j];qi,qj=q[i],q[j];gmean=(gi+gj)/2;gdif=gi-gj;qmean=(qi+qj)/2;qdif=qi-qj
    one=-(gmean*qdif).sum(1);two=-(gdif*qmean).sum(1);bound1=np.linalg.norm(gmean,axis=1)*np.linalg.norm(qdif,axis=1);bound2=np.linalg.norm(gdif,axis=1)*np.linalg.norm(qmean,axis=1)
    err=near(one+two,delta[i]-delta[j],'winner contrast decomposition')
    ck(np.all(np.abs(one)<=bound1+1e-10) and np.all(np.abs(two)<=bound2+1e-10),'Cauchy')
    dims={};metrics={}
    for name,val in [('path_term_q',one),('path_term_g',two),('path_abs_q',abs(one)),('path_abs_g',abs(two)),('cauchy_q',bound1),('cauchy_g',bound2),('relative_ideal',delta[i]-delta[j]),('relative_actual',(b[i].astype('d')-a[i])-(b[j].astype('d')-a[j])),('relative_abs',abs(delta[i]-delta[j])),('common_signed',(delta[i]+delta[j])/2),('common_abs',abs((delta[i]+delta[j])/2)),('abs_winner',abs(delta[i])),('abs_opposite',abs(delta[j])),('original_cross_gap',a[i].astype('d')-a[j])]:
        out=np.full(mixed.shape,np.nan);out[mixed]=val;dims[name]=out;metrics[name]=masked_mean(out,mixed)
    for key,score in [('F',a),('H0',b)]:
        gap=np.full(mixed.shape,np.nan);im=ix[mixed];lm=lab[mixed];vm=ok[mixed]
        gap[mixed]=np.where(lm&vm,score[im],-np.inf).max(1).astype('d')-np.where((~lm)&vm,score[im],-np.inf).max(1)
        dims['max_positive_minus_negative_'+key]=gap;metrics['max_positive_minus_negative_'+key]=masked_mean(gap,mixed)
    unique=(ntF==1)&(ntH==1);sw=bitsF!=bitsH;diff=vH-vF;tie=~unique
    for key,m in [('net',diff),('abs_change',abs(diff)),('gain_mass',np.maximum(diff,0)),('loss_mass',np.maximum(-diff,0)),('wrong_to_correct',(vF==0)&(vH==1)),('correct_to_wrong',(vF==1)&(vH==0)),('same_label_new_unique',unique&sw&(diff==0)),('unique_both',unique),('set_change',sw),('tie_either',tie),('partial_mass_event',((vF>0)&(vF<1))|((vH>0)&(vH<1))),('tie_partial_abs_mass',np.where(tie,abs(diff),0)),('mixed_group_rate',mixed),('mixed_unchanged_label',mixed&(diff==0))]:metrics[key]=m.mean(1)
    dims.update(F_winners_slot_mask=bitsF,H0_winners_slot_mask=bitsH,F_correct_units_840=np.rint(840*vF).astype('u2'),H0_correct_units_840=np.rint(840*vH).astype('u2'),winner_row=winner.astype('i4'),opposite_row=np.where(mixed,runner,-1).astype('i4'),mixed=mixed)
    return dims,metrics,err
