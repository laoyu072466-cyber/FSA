"""Train only the two new compressed tails on TRAIN/DEV via the archived P08 fit loop."""
import inspect
import time

import numpy as np
import torch

from common_c import (OPS,ROOT,OLD,SEEDS,RHO,ah,arrays,check,check_lock,digest,load,original,out,pin,ref,save,table,verify_bits)
from p408_io import paired


def main():
    check_lock()
    gate=load(ROOT/"C0_GATE.json");check(gate["status"]=="PASS" and gate["dev_bitwise_pass"]==12,"C0 acceptance")
    ext,fit=original()
    check(fit.ROOT==OLD and fit.FITTING["params"]==6325 and fit.FITTING["batch_pairs"]==32,"original fit loop")
    # Route all original fit writes into the independent study; every numeric training function stays native.
    fit.ROOT=ROOT;fit.PROTOCOL=ROOT/"PRELOCK.json";fit.out=out;fit.save=save;fit.save_arrays=arrays
    assets=load(OLD/"ASSET_LOCK.json");acc=[]
    for d in ("gsm8k","math"):
        src=assets["pair_archives"][d]
        with np.load(pin(src),allow_pickle=False) as f:
            orders=[f[f"order_{i}"] for i in range(1,6)]
            val_pairs=f["val_pairs"]
        hashes=src["counts"]["orders_sha256"];check([ah(x) for x in orders]==hashes,"unchanged epoch-wise pair sequences")
        with np.load(pin(gate["derived"][d+"_train"]),allow_pickle=False) as tr,np.load(pin(gate["derived"][d+"_val"]),allow_pickle=False) as va:
            for seed in SEEDS:
                ini=assets["initial_rho"][f"{d}/{seed}"]
                for op in OPS:
                    key=f"LEARNED/{seed}/{op}"
                    dev={key:va[key],"pairs":val_pairs}
                    rec=fit.fit_cell("C1",d,seed,"LEARNED",op,tr,dev,orders,hashes,ini)
                    check(rec["init"]["sha256"]==ini["frozen"]["sha256"] and rec["params"]==6325 and
                          1<=rec["trained_epochs"]<=5 and rec["selected_epoch"]==max(rec["trace"][1:],key=lambda t:t["dev_pair_macro"])["epoch"],"selected epoch")
                    trace=rec["trace"]
                    check(all(t["train_grad_l2_max"]>0 and np.isfinite(t["train_loss"]) and t["train_updates"]>0
                          and t["pair_order_sha256"]==hashes[t["epoch"]-1] for t in trace[1:]),"optimizer checks")
                    with np.load(pin(rec["norm"]),allow_pickle=False) as fn: norm=dict(fn)
                    check(all(np.array_equal(ext.normalize(tr[key])[k],v) for k,v in norm.items()),"new TRAIN-only scale")
                    with np.load(pin(rec["dev_scores"]),allow_pickle=False) as preds:
                        w=torch.load(pin(rec["weights"]),map_location="cpu",weights_only=True)
                        verify_bits(fit.score(w,ext.transform(dev[key],norm)),preds["selected_dev"],"selected C1 DEV")
                        for t in trace:
                            m,mi,ti=paired(preds[f"epoch_{t['epoch']:02d}"],val_pairs)
                            check((m,mi,ti)==(t["dev_pair_macro"],t["dev_pair_micro"],t["dev_ties"]),"all archived DEV epochs")
                    acc.append(rec)
                    print("C1_SELECTED",d,seed,op,rec["selected_epoch"],flush=True)
    check(len(acc)==12 and len({(r["domain"],r["seed"],r["operator"]) for r in acc})==12,"12 unique fits")
    table("TRAINING_TRACE.csv",[dict(domain=r["domain"],seed=r["seed"],operator=r["operator"],selected_epoch=r["selected_epoch"],**t)
                               for r in acc for t in r["trace"]])
    table("SELECTION.csv",[dict(domain=r["domain"],seed=r["seed"],operator=r["operator"],selected_epoch=r["selected_epoch"],
          trained_epochs=r["trained_epochs"],dev_pair_pct=r["selected_dev_pair"]*100,effective_columns=r["effective_columns"],
          low_variance_columns=r["low_variance_columns"],zero_columns=r["zero_columns"],update_count=sum(t["train_updates"] for t in r["trace"]),
          norm_sha256=r["norm"]["sha256"],weight_sha256=r["weights"]["sha256"],init_sha256=r["init"]["sha256"]) for r in acc])
    save("C1_SELECTION_LOCK.json",dict(status="PASS",heads=12,source_lock=ref(ROOT/"CODE_LOCK.json"),protocol=ref(ROOT/"PRELOCK.json"),
                                      c0_gate=ref(ROOT/"C0_GATE.json"),runs=acc))
    print("C1_ALL_WEIGHTS_FROZEN",len(acc),flush=True)


if __name__=="__main__":
    main()
