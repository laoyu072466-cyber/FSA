"""Publication QA: count exact question-level wins/ties/losses using integer metric numerators."""
import csv,hashlib,json,math,sys
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
G2=ROOT/"G1_G2"
SEEDS=("42","123","456")
POOLS=("GSM8K_FIXED","SVAMP_OOD","MATH_FIXED")
def read(path):
    return json.loads(path.read_text())
def sha(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def pin(rec):
    path=Path(rec["path"]);assert sha(path)==rec["sha256"],path;return path
def csvread(path):
    with path.open(newline="") as f:return list(csv.DictReader(f))

def denominators():
    groups=read(ROOT/"GROUP_MANIFEST.json")
    ss=read(G2/"STATISTICS_SEAL.json")
    allsets={}
    for pool in POOLS:
        rec=next(r for r in ss["pools"] if r["pool"]==pool)
        with np.load(pin(rec["MARGINS"])) as pair,np.load(pin(groups["records"][pool]["group"])) as rg,np.load(pin(groups["sources"][pool]["binding"])) as b:
            ids=rg["questions"];owner=rg["owner"];gold=b["labels"];cqs=rg["candidate_question"]
            allgroups=np.bincount(owner,minlength=len(ids));mixed=np.bincount(owner[np.unique(pair["group"])],minlength=len(ids))
            assert np.all(allgroups==50) and rg["members"].shape[1]<=8
            full=[]
            for q in ids:
                label=gold[cqs==q];assert 1<=len(label)<=16
                pos=int(label.sum());full.append(pos*(len(label)-pos))
            allsets[pool+"/Best"]=math.lcm(*range(1,9))*allgroups
            allsets[pool+"/mixed_R9_pair"]=math.lcm(*range(1,17))*mixed
            allsets[pool+"/full_pair"]=np.array(full,np.int64)
            allsets[pool+"/questions"]=ids.copy()
    return allsets

def calculate(den):
    original=csvread(G2/"QUESTION_DISTRIBUTIONS.csv");out=[];changes=[];largest=0.;point_error=0.
    for pool in POOLS:
        with np.load(G2/"QUESTION_RESULTS"/(pool+".npz")) as v:
            assert np.array_equal(v["questions"],den[pool+"/questions"])
            for old in (r for r in original if r["pool"]==pool):
                a,b=old["contrast"].split("-");s=old["source"];metric=old["metric"];bottom=den[pool+"/"+metric];valid=bottom>0
                selected=SEEDS if s=="mean" else [s]
                total=np.zeros(valid.sum(),np.int64)
                for src in selected:
                    for sign,method in [(1,a),(-1,b)]:
                        vec=v[f"{method}/{src}/{metric}"]
                        assert np.array_equal(np.isfinite(vec),valid)
                        x=vec[valid]*bottom[valid];numerator=np.rint(x)
                        error=np.max(abs(x-numerator),initial=0.)
                        assert error<1e-5,(pool,method,error)
                        largest=max(largest,float(error));total+=sign*numerator.astype(np.int64)
                val=total/(bottom[valid]*len(selected))
                oldq=v[f"delta/{a}-{b}/{s}/{metric}"][valid]
                err=float(np.max(np.abs(val-oldq),initial=0.))
                assert err<1e-12
                point_error=max(point_error,100*err)
                quant=np.quantile(val*100,[0,.25,.50,.75,1])
                nr=dict(old,negative=int(np.sum(total<0)),zero=int(np.sum(total==0)),positive=int(np.sum(total>0)),minimum=quant[0],p25=quant[1],median=quant[2],p75=quant[3],maximum=quant[4],mean=float(np.mean(val)*100))
                assert nr["negative"]+nr["zero"]+nr["positive"]==int(old["valid_questions"])
                changed=(np.sign(oldq)!=np.sign(total))
                assert np.all(total[changed]==0)
                if changed.any():
                    changes.append(dict(pool=pool,contrast=old["contrast"],source=s,metric=metric,reclassified_exact_zero=int(changed.sum())))
                out.append(nr)
    assert len(out)==132
    summary=dict(comparisons=132,source_question_instances_reclassified=int(sum(r["reclassified_exact_zero"] for r in changes)),primary_and_mechanism_mean_instances_reclassified=int(sum(r["reclassified_exact_zero"] for r in changes if r["source"]=="mean" and (r["metric"]=="Best" or r["contrast"] in ("T-Z","T-D")))),any_nonzero_effect_sign_changed=False,max_discrepancy_in_integer_units=largest,max_per_question_effect_difference_pp=point_error,rows_with_changed_exact_zero_counts=changes)
    return out,summary

def output_bytes(rs):
    import io
    f=io.StringIO(newline="");w=csv.DictWriter(f,fieldnames=rs[0].keys(),lineterminator="\n");w.writeheader();w.writerows(rs)
    return f.getvalue().encode()
def sha_list(d):
    return "".join(f"{sha(f)}  {f.name}\n" for f in sorted(d.iterdir()) if f.is_file() and f.name not in ("SHA256SUMS.txt","DELIVERED.json"))

def publish():
    target=read(G2/"COMPLETE.json");assert target["status"]=="SCCR_V51_G1_G2_COMPLETE_STOP" and target["independent"]=="PASS"
    assert not (HERE/"DELIVERED.json").exists()
    for k in ("report","handover","manifest"):pin(target[k])
    den=denominators();np.savez_compressed(HERE/"QUESTION_DENOMINATORS.npz",**den)
    tab,stat=calculate(den);(HERE/"QUESTION_DISTRIBUTIONS.csv").write_bytes(output_bytes(tab))
    stat["scientific_receipt_sha256"]=sha(G2/"COMPLETE.json")
    (HERE/"EXACT_QUESTION_COUNTS.json").write_text(json.dumps(stat,ensure_ascii=False,indent=2)+"\n")
    base=(G2/"P4_SCCR_01_REPORT.md").read_text()
    first="## 1　数据与构组审查"
    interpretation="在固定权重上，GSM8K 与 SVAMP 的真实同题上下文相对于置零和异题替换均有正向组内 Pair 差值。与 MS、SetMLP 比较时，两池的 Best 点差均为负。MATH 对 MS 的 Best 差为 −3.414 pp，同时 95% 区间为 [−5.673, −1.205]。因此，局部排序变化尚不足以支持采用 SCCR。"
    base=base.replace(first,interpretation+"\n\n"+first,1)
    before,rest=base.split("| 池 | 比较 | 有效题 | 负 / 零 / 正题数 |",1)
    table,after=rest.split("\n\n",1);lines=table.splitlines();assert len(lines)==17
    index={(r["pool"],r["contrast"],r["source"],r["metric"]):r for r in tab}
    for i in range(2,len(lines)):
        row=[v.strip() for v in lines[i].split("|")[1:-1]];p,k=row[:2];m="mixed_R9_pair" if k in ("T-Z","T-D") else "Best";a=index[p,k,"mean",m]
        row[3]=" / ".join(str(a[v]) for v in ("negative","zero","positive"));row[4]=" / ".join(f"{a[v]:+.3f}" for v in ("p25","median","p75"));lines[i]="| "+" | ".join(row)+" |"
    foot=("题级正、零、负按有理数分子精确计数。Best 的逐题分母可取 50×840，混合 R9 Pair 可取本题混合组数×720720，全题 Pair 用原题实际正负对数。三来源分别恢复整数分子再相加。浮点显示原本将 "+str(stat["primary_and_mechanism_mean_instances_reclassified"])+" 个“题×主要或机制比较”的精确零差记为极小的非零值。上表和交付版 QUESTION_DISTRIBUTIONS.csv 已校正这些计数。最高的逐题数值差为 "+format(stat["max_per_question_effect_difference_pp"],".3e")+" pp；全部 15 个预设点估计、区间与判定沿用已通过独立复算的封存原值。")
    doc=before+"| 池 | 比较 | 有效题 | 负 / 零 / 正题数 |"+"\n".join(lines)+"\n\n"+foot+"\n\n"+after
    doc+="\n## 9　交付版本\n\n正式计算在 G1_G2/COMPLETE.json 处结束。G1_G2_DELIVERY/ 保存本报告、中文交接、精确零差计数及校验收据。其余科学表格、权重、原分数和原比较家族均由 G1_G2 的 338 项文件散列绑定。审阅包中的 exact_question_counts.py --verify 可用题级向量与整数分母在本地复算 132 行描述性分布。"
    (HERE/"P4_SCCR_01_REPORT.md").write_text(doc+"\n")
    ho=(G2/"HANDOVER.md").read_text()+"\n交付复核按整数分子核对逐题胜、平、负，在预设的 15 项三来源比较中校正了 "+str(stat["primary_and_mechanism_mean_instances_reclassified"])+" 个题次的零差归类。正式点估计、区间、统一判定与 G2 原封存一致。签收版报告、交接、精确题级分布和 DELIVERED.json 位于同级 G1_G2_DELIVERY/。\n"
    (HERE/"HANDOVER.md").write_text(ho)
    (HERE/"SHA256SUMS.txt").write_text(sha_list(HERE)); rec=dict(status="SCCR_V51_DELIVERED_STOP",core_complete_sha256=sha(G2/"COMPLETE.json"),science_manifest_sha256=target["manifest"]["sha256"],report_sha256=sha(HERE/"P4_SCCR_01_REPORT.md"),handover_sha256=sha(HERE/"HANDOVER.md"),delivery_manifest_sha256=sha(HERE/"SHA256SUMS.txt"),new_fits=0,new_target_scores=0)
    (HERE/"DELIVERED.json").write_text(json.dumps(rec,indent=2)+"\n")
    print(json.dumps({k:v for k,v in stat.items() if k!="rows_with_changed_exact_zero_counts"}))
if __name__=="__main__":
    if sys.argv[1:]==["--verify"]:
        with np.load(HERE/"QUESTION_DENOMINATORS.npz") as den:
            tab,s=calculate(den);f=csvread(HERE/"QUESTION_DISTRIBUTIONS.csv")
            assert len(f)==len(tab)==132
            for a,b in zip(tab,f):
                assert all(int(a[k])==int(b[k]) for k in ("negative","zero","positive"))
                assert all(abs(float(a[k])-float(b[k]))<1e-11 for k in ("minimum","p25","median","p75","maximum","mean"))
            print("PASS: 132 exact question distributions, all signed counts and quantiles")
    elif sys.argv[1:]==["--publish"]:publish()
    else:raise SystemExit("specify --verify (read only)")
