"""Frozen empirical risks across epochs, with selected and last checkpoint panels."""
from cap_model import *
def main():
    setup();verify_lock('CODE_LOCK.json')
    train=Data(SPLITS[0],True);dev=Data(SPLITS[1],True);panels={d.split:RiskPanel(d) for d in (train,dev)}
    metrics=[];curve=[];fits=js(ROOT/'ALL_FITS.json')['conditions']
    for src in SEEDS:
        Xs={d.split:X(d.split,src) for d in (train,dev)}
        for cond in CONDS:
            rec=next(r for r in fits if r['source']==src and r['condition']==cond);selected=rec['selected_epoch']
            for e in range(1,21):
                w=fromfile(epoch_path(src,cond,e))
                meta=(js(PARENT/f'FIT/{src}/{parent_arm(cond)}/e{e:02}.json') if width(cond)==96 else js(ROOT/f'FITS/{src}/{cond}/e{e:02}.json'))
                curve_row=dict(source=src,condition=cond,epoch=e,selected=(e==selected),updates=meta['updates'],online_loss=meta['train_loss_question_mean'] if width(cond)==96 else meta['online_train_loss'],train_wall_s=meta['train_seconds'] if width(cond)==96 else meta['training_wall_s'])
                for split,d in [('TRAIN',train),('DEV',dev)]:
                    z=score(Xs[d.split],w);panel=panels[d.split];l2,l8=panel.both(z)
                    curve_row[f'{split}_fixed_L2']=float(l2.mean());curve_row[f'{split}_fixed_L8']=float(l8.mean())
                    if split=='DEV':
                        pp,auc=pair_auc(z,d);unit=int(common_best(z,d.y,d.g).sum());check(unit==meta['dev_units'],'DEV trajectory')
                        curve_row.update(DEV_Best_pct=unit/(840*9450)*100,DEV_Pair_pct=float(np.mean(pp)*100),DEV_AUROC_pct=auc*100)
                    tags=(['selected'] if e==selected else [])+(['last'] if e==20 else [])
                    if tags:
                        m=panel_metrics(d,z,panel)
                        for tag in tags:metrics.append(dict(split=split,source=src,condition=cond,point=tag,epoch=e,**m))
                curve.append(curve_row)
    table('TRAIN_DEV_DIAGNOSTICS.csv',metrics);table('EPOCH_CURVES.csv',curve)
    check(len(metrics)==48 and len(curve)==240,'complete diagnostics')
    save('TRAIN_DEV_DONE.json',dict(status='PASS',fixed_epoch_curves=240,selected_last_rows=len(metrics),end=clock()));log('DIAGNOSTICS_PASS')
if __name__=='__main__':main()
