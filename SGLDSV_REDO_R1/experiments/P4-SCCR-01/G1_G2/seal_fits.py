"""Bind all weights, fixed sources, group definitions and all evaluation code before scoring."""
from trial import *
def main():
    cfg=lock("CODE_LOCK.json");r=load(HERE/"TRAINING_COMPLETE.json");check(r["heads"]==24 and r["target_model_scores"]==0,"training done before target")
    groups,donors=g0refs();pin(r["source_code"]);pin(r["protocol"])
    for d in r["runs"]:
        rec=HERE/f"FITS/{d['domain']}/{d['seed']}/{d['arm']}/receipt.json"
        check(load(rec)==d,"per-head selection")
        for k in ["initial","norm","question_orders","training_group","weights","gradients"]:pin(d[k])
        if d["arm"] in ("MS","SetMLP"):
            for v in d["epochs"].values():pin(v)
        else:check(1<=d["objective_calls"]<=200,"strict full FG budget")
    for v in groups["records"].values():pin(v["group"])
    for v in donors["pools"]:pin(v["sha"])
    save("FIT_SEAL.json",dict(status="ALL_24_LOCKED_BEFORE_TARGET",training=ref(HERE/"TRAINING_COMPLETE.json"),heads=24,
          code=ref(HERE/"CODE_LOCK.json"),prelock=ref(HERE/"PRELOCK.json"),evaluation_contract=ref(HERE/"EVALUATION_LOCK.json"),
          G0_membership=ref(G0/"MEMBERSHIP_SEAL.json"),group_manifest=ref(G0/"GROUP_MANIFEST.json"),donor_manifest=ref(G0/"DONOR_MANIFEST.json"),
          sources=r["runs"],failed_technical=r["failed_technical"],time=clock()))
if __name__=="__main__":main()
