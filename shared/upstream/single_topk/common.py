import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn

import extract_summaries as assets
import train_correction as prior

HERE = Path(__file__).resolve().parent
ROOT, V2 = assets.ROOT, assets.V2
T08 = HERE.parent / "AIJ-Task08-Frozen-Correction-Pilot"
T09 = HERE.parent / "AIJ-Task09-Three-Seed-Replication"
T16 = HERE.parent / "AIJ-Task16-Residual-Position-Pilot"
COUNTS = {"train":26967,"val":2988}
SEED = 42
K_FRACTION = 0.2
SHARD = 256
DEVICE = torch.device("cuda:0")
check, read, sha = assets.check, assets.read, assets.sha
atomic_json, atomic_npz = assets.atomic_json, assets.atomic_npz
RTOL, ATOL = 1e-4, 1e-5


def single_head(device):
    from r1code.single_layer_state_set import StateSetHead, PROTOCOL
    manifest_path=ROOT/"manifests/SINGLE_LAYER_STATE_SET/selection_frozen.json"
    manifest=read(manifest_path)
    check((manifest["status"],manifest["method"],manifest["selection_metric"],manifest["tie_break"],manifest["test_accessed"]) ==
          ("FROZEN","single_layer_state_set","val_pair_macro","earliest_epoch",False),"Single selection identity differs")
    record,=[r for r in manifest["runs"] if (r["dataset"],r["scale"],r["seed"])==("gsm8k","7b",42)]
    path=Path(record["best_checkpoint"])
    run=read(path.parent/"run_result.json")
    checksum=sha(path)
    check(checksum==record["best_checkpoint_sha256"]==run["best_checkpoint_sha256"] and run["status"]=="PASS" and
          sha(PROTOCOL)==manifest["protocol_sha256"],"Single checksum differs")
    state=torch.load(path,map_location="cpu",weights_only=True)
    check((state["dataset"],state["scale"],state["seed"],state["depth"],state["hidden_size"],state["epoch"],
           state["test_accessed"],state["protocol_sha256"]) ==
          ("gsm8k","7b",42,28,3584,record["best_epoch"],False,manifest["protocol_sha256"]),"Single payload differs")
    head=StateSetHead(3584).eval().requires_grad_(False)
    head.load_state_dict(state["head_state_dict"],strict=True)
    head.to(device=device,dtype=torch.float32)
    proof={"path":str(path),"sha256":checksum,"epoch":state["epoch"],"selection_sha256":sha(manifest_path),
           "protocol_sha256":manifest["protocol_sha256"]}
    return head,proof


def load_inputs():
    manifest=read(T08/"summary_manifest.json")
    manifest["file_sha256"]=sha(T08/"summary_manifest.json")
    check(manifest["status"]=="PASS","Task08 summaries incomplete")
    config=read(T16/"frozen_configuration.json")
    position=read(T16/"position_features.json")
    check(position["status"]=="PASS" and position["configuration_sha256"]==sha(T16/"frozen_configuration.json") and
          config["artifacts"]["task08_manifest_sha256"]==manifest["file_sha256"],"Task16 position manifest differs")
    canonical=read(V2/"manifests/canonical_data_manifest.json")
    groups={}
    for split,n in COUNTS.items():
        path=V2/"data_canonical"/f"gsm8k_{split}.jsonl"
        ref,=[r for r in canonical["canonical_outputs"] if r["path"]==str(path)]
        check(sha(path)==ref["sha256"],"canonical input checksum differs")
        rows=assets.cde.load_canonical_rows(path,"gsm8k",split)
        keys=[assets.key(r) for r in rows]
        folder=ROOT/"caches/qwen25math_multidepth_7b/block_28"/f"gsm8k_{split}"
        cache=read(folder/"cache_manifest.json")
        layout=read(folder/"cache_layout.json")
        check((cache["status"],cache["kind"],cache["split"],cache["canonical_sha256"],cache["candidate_count"],
               cache["readout_block_one_based"],cache["hook_module_index_zero_based"],cache["dtype"]) ==
              ("PASS","response_hidden",split,sha(path),n,28,27,"float16") and
              (layout["truncation"],layout["model_context"],layout["shard_size_candidates"])==(False,4096,256),
              "historical last block identity differs")
        for name in ("offsets.npy","candidate_meta.jsonl"):
            check(sha(folder/name)==cache["files"][name]["sha256"],"offset/meta checksum differs")
        offsets=np.load(folder/"offsets.npy",allow_pickle=False)
        lengths=np.diff(offsets)
        check(offsets.shape==(n+1,) and offsets[0]==0 and np.all(lengths>0) and cache["shape"]==[int(offsets[-1]),3584],
              "historical response length invalid")
        with (folder/"candidate_meta.jsonl").open() as f:
            for i,(line,k,l) in enumerate(zip(f,keys,lengths,strict=True)):
                row=json.loads(line)
                check((row["row"],assets.key(row),row["response_tokens"])==(i,k,l),"canonical/cache candidate differs")
        summary,original_rows=prior.load_split(T08,manifest,"gsm8k",split)
        check([assets.key(r) for r in original_rows]==keys,"summary/canonical candidate identity differs")
        coords=[]
        cursor=0
        for record in position["shards"][split]:
            pp=T16/record["path"]
            check(sha(pp)==record["sha256"] and record["start"]==cursor,"Task16 position shard differs")
            with np.load(pp,allow_pickle=False) as f:
                end=record["stop"]
                check(list(zip(f["problem_id"],f["candidate_index"],f["label"],strict=True))==[k[2:] for k in keys[cursor:end]],
                      "Task16 answer span candidate identity differs")
                coords.append(f["positions"])
            cursor=end
        coords=np.concatenate(coords)
        check(cursor==n and np.array_equal(coords[:,3],lengths),"Task16 span and token counts differ")
        refs={int(x.name[4:12]):x for x in (folder/"validation").glob("row_*.npy")}
        eligible={int(r["row"]) for r in cache["random_reread_checks"] if r["bytewise_equal"] and r["max_abs_diff"]==0}
        check(set(refs)==eligible and len(refs)==3,"historical block28 sample set differs")
        groups[split]={"rows":rows,"keys":keys,"lengths":lengths,"offsets":offsets,"gS":summary["gS"].numpy(),
                       "s0":summary["s0"].numpy(),"positions":coords,"refs":refs,
                       "evidence":{"canonical_sha256":sha(path),"block28_manifest_sha256":sha(folder/"cache_manifest.json"),
                                   "token_offsets_sha256":sha(folder/"offsets.npy"),"positions_manifest_sha256":sha(T16/"position_features.json")}}
    r9_path=ROOT/"manifests/r9_e8_validation_subsets_seed2024.json"
    check(sha(r9_path)=="a925ff9311e28cf10407ccfb35a8c0bfd982a082a8a124330910707047b33946","R9 frozen subsets changed")
    r9=read(r9_path)
    check((r9["status"],r9["n"],r9["repeats"],r9["test_accessed"])==("FROZEN",8,50,False),"R9 scope differs")
    pairs=read(T09/"gsm8k_seed42_pairs.json")
    orders,stats=prior.original_pair_order(groups["train"]["rows"])
    val_pairs,vstats=assets.base.build_pairs(groups["val"]["rows"],42)
    order_sha=[hashlib.sha256(x.numpy().tobytes()).hexdigest() for x in orders]
    check(order_sha==pairs["epoch_order_sha256"] and [list(x) for x in val_pairs]==pairs["validation_identities"] and
          stats==pairs["train"] and vstats==pairs["validation"],"original pair schedule differs")
    return groups,orders,val_pairs,r9["datasets"]["gsm8k"],{"task08_manifest_sha256":manifest["file_sha256"],
             "r9_sha256":sha(r9_path),"pair_order_sha256":order_sha,"task16_configuration_sha256":sha(T16/"frozen_configuration.json")}


def moments(u,mask):
    w=mask.to(u.dtype)
    n=w.sum(1,keepdim=True).clamp_min(1.)
    mean=(u*w[:,:,None]).sum(1)/n
    var=((u-mean[:,None,:]).square()*w[:,:,None]).sum(1)/n
    return torch.cat((mean,torch.sqrt(var+1e-6)),dim=-1)


def stable_random_mask(keys,lengths,offsets):
    mask=np.zeros(int(offsets[-1]),dtype=np.bool_)
    for k,n,first in zip(keys,lengths,offsets[:-1],strict=True):
        # Length-prefixed JSON is stable across processes and contains no label or score.
        ident=json.dumps(["AIJ18",42,*k[:4]],ensure_ascii=False,separators=(",",":"))
        seed=int.from_bytes(hashlib.sha256(ident.encode()).digest()[:8],"big")
        chosen=np.random.default_rng(seed).choice(int(n),size=(int(n)+4)//5,replace=False)
        mask[int(first)+chosen]=True
    return mask


class TokenData:
    def __init__(self,group,token_features):
        self.tokens=torch.from_numpy(token_features).to(DEVICE)
        self.offsets=torch.from_numpy(group["offsets"][:-1].copy()).to(DEVICE)
        self.lengths=torch.from_numpy(group["lengths"].copy()).to(DEVICE)
        self.s0=torch.from_numpy(group["s0"].copy()).to(DEVICE)
        self.random=torch.from_numpy(stable_random_mask(group["keys"],group["lengths"],group["offsets"])).to(DEVICE)
        self.group=group

    def batch(self,index):
        ix=torch.as_tensor(index,dtype=torch.long,device=DEVICE)
        length=self.lengths[ix]
        maxlen=int(length.max().item())
        local=torch.arange(maxlen,device=DEVICE)
        valid=local[None,:]<length[:,None]
        token=self.offsets[ix,None]+local[None,:]
        token=torch.minimum(token,torch.tensor(len(self.tokens)-1,device=DEVICE))
        return self.tokens[token],valid,self.random[token]&valid,self.s0[ix]


class Readout(nn.Module):
    def __init__(self,mode):
        super().__init__()
        self.mode=mode
        self.w=nn.Parameter(torch.randn(32)/math.sqrt(32))
        self.f=nn.Sequential(nn.Linear(64,32),nn.ReLU(),nn.Linear(32,1))
        nn.init.zeros_(self.f[-1].weight)
        nn.init.zeros_(self.f[-1].bias)

    def forward(self,u,valid,random_support,s0,diagnose=False):
        a=u@self.w
        mean=(a*valid).sum(1,keepdim=True)/valid.sum(1,keepdim=True)
        r=(a-mean).abs()
        if self.mode=="G":
            support=valid
        elif self.mode=="R":
            support=random_support
        else:
            # Stable sort preserves increasing valid token position when r ties.
            sorted_pos=torch.argsort(r.masked_fill(~valid,-torch.inf),dim=1,descending=True,stable=True)
            k=(valid.sum(1)+4)//5
            sorted_support=torch.arange(u.shape[1],device=u.device)[None,:]<k[:,None]
            support=torch.zeros_like(valid).scatter(1,sorted_pos,sorted_support)&valid
        weights=torch.softmax(r.masked_fill(~support,-torch.inf),dim=1)
        mean_u=(weights[:,:,None]*u).sum(1)
        var=(weights[:,:,None]*(u-mean_u[:,None,:]).square()).sum(1)
        v=torch.cat((mean_u,torch.sqrt(var+1e-6)),dim=-1)
        scores=s0+self.f(v).squeeze(-1)
        if diagnose:
            return scores,support,weights,r
        return scores


def validation_metrics(scores,group,plan,pairs):
    labels=np.asarray([k[4] for k in group["keys"]],dtype=np.int8)
    values=scores[plan]
    wins=values==values.max(axis=-1,keepdims=True)
    credits=(wins*labels[plan]).sum(axis=-1)/wins.sum(axis=-1)
    macro,micro=assets.base.pair_metrics_selection(scores,pairs)
    return {"pair_macro":macro,"pair_micro":micro,"best8":float(credits.mean(axis=1).mean())},credits


def plan(group,spec):
    keyed=defaultdict(list)
    for i,k in enumerate(group["keys"]):keyed[k[2]].append(i)
    check(len(keyed)==189 and set(keyed)=={x["problem_key"] for x in spec["problems"]},"R9 question identity differs")
    result=[]
    for p in spec["problems"]:
        ix=sorted(keyed[p["problem_key"]],key=lambda i:group["keys"][i][3])
        n=len(ix);sub=p["subsets_8"]
        check(n==p["candidate_count"] and len(sub)==50 and all(len(x)==len(set(x))==8 and min(x)>=0 and max(x)<n for x in sub),
              "frozen subset membership differs")
        result.append(np.asarray(ix)[np.asarray(sub)])
    return np.stack(result)
