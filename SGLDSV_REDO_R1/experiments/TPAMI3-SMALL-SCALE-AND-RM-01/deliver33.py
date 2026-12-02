"""Materialize the five v33 tables, consolidated report and checksummed delivery."""
from __future__ import annotations

import json
import zipfile
from collections import Counter

from archives33 import CLUE_SRC_URL, HS_SRC_URL, SG_SRC_URL
from bench33 import BENCH
from gpu33 import CACHES, PROBES, SCORE_RECEIPT, TRAINED
from small33 import *
from stats33 import ABS, ARCH, ARCHIVE, CMP, REM, RESULT, RM_MODELS, absolute_rows, best_label, comparison_rows, csv_text, flatten


REPORT = ROOT / "TPAMI3_SMALL_SCALE_AND_RM_01_REPORT.md"
FINAL = ROOT / "FINAL_MANIFEST.json"
SUMS = ROOT / "SHA256SUMS.txt"
BUNDLE = ROOT / "TPAMI3_SMALL_SCALE_AND_RM_01_DATA.zip"
REPLAY = ROOT / "CPU_REPLAY_RECEIPT.json"
TABLE_NAMES = (
    "TABLE_1P5B_C0_C1.csv",
    "TABLE_1P5B_NATIVE_ALGORITHMS.csv",
    "TABLE_1P5B_REWARD_MODELS.csv",
    "TABLE_7B_RM_SKYWORK_SVAMP_AUDIT.csv",
    "TABLE_1P5B_EFFICIENCY.csv",
)
METHOD_NAME = dict(ARCH) | {k:v[0] for k,v in RM_MODELS.items()}
GPU = "NVIDIA GeForce RTX 5090"


def identity(card):
    return {
        "questions":card["questions"], "candidates":card["candidates"],
        "canonical_sha256":card["canonical"]["sha256"], "binding_sha256":card["binding"]["sha256"],
        "candidate_order_sha256":card["candidate_order"],
        "label_sha256":card.get("label_sha256",card.get("labels_sha256")),
        "r9_group_sha256":card["group_sha256"],
    }


def trace_or_na(x, field):
    return x.get(field, {}).get("sha256", "NA")


def train_table(inp, train, stat, score):
    roster = []
    for name, cell in train["cells"].items():
        domain, arm, seed = name.split("/")
        d = inp["training"][domain]
        row = {"record":"head", "train_domain":domain,"method":arm,"seed":seed,"status":cell["status"],
               "detail":cell.get("detail",""),"model_revision":REVISION}
        if cell["status"] == "COMPLETE":
            chosen = cell["selected_dev"]
            row.update(new_params=cell["params"], selected_epoch=cell["selected_epoch"], epochs_trained=cell["epochs_trained"],
                       target_checkpoint_sha256=cell["checkpoint"]["sha256"],train_binding_sha256=d["binding"]["sha256"],
                       historical_epoch0_sha256=d["initial"][seed]["sha256"],
                       historical_train_cache_sha256=d["train_dev"]["train"]["values"]["sha256"],
                       historical_dev_cache_sha256=d["train_dev"]["val"]["values"]["sha256"],
                       selected_dev_head_pair_macro=chosen[VIEWS[0]]["pair_macro"],
                       selected_dev_tail_pair_macro=chosen[VIEWS[1]]["pair_macro"],
                       selection_dev_pair_macro=np.mean([chosen[v]["pair_macro"] for v in VIEWS]),
                       head_run_receipt=cell["receipt"]["path"],head_receipt_sha256=trace_or_na(cell,"receipt"))
        roster.append(row)
    for p, pool in PAPER_POOLS.items():
        card = inp["pools"][p]
        prefix = {"pool":pool,"train_domain":DOMAIN[p],**identity(card)}
        for row in absolute_rows(stat):
            if row["pool"] != pool or not row["method"].startswith(ARMS):
                continue
            arm, view = row["method"].split("/")
            z = {"record":"absolute",**prefix,**row,"arm":arm,"view":view,"score_npz_sha256":trace_or_na(score["pools"][p],"scores")}
            if row["seed"] != "mean":
                z["target_checkpoint_sha256"] = trace_or_na(train["cells"][f"{DOMAIN[p]}/{arm}/{row['seed']}"],"checkpoint")
            roster.append(z)
        for x in comparison_rows(stat):
            if x["pool"] == pool and x["family"] in ("primary","secondary"):
                roster.append({"record":"contrast",**prefix,"status":"COMPLETE",**x})
        for arm, x in stat["pools"][p]["gap"].items():
            for seed, value in [*x["by_seed"].items(),("mean",x["mean"])]:
                row = {"record":"absolute",**prefix,"status":"COMPLETE","method":arm,"arm":arm,"view":"H_T",
                       "seed":seed,"metric":"disagreement",**x["zeros"].get(seed,{})}
                flatten(row,"percent",value)
                roster.append(row)
    return roster


def native_info(p, method, inp, score, arc):
    new = score["pools"][p].get("methods",{}).get(method,{})
    hist = arc["pools"][p]["native"].get(method,{})
    rec = hist if method == "SG" else new or hist
    domain = inp["training"][DOMAIN[p]]
    if method in ("E","F"):
        ck = {str(s):trace_or_na(domain["heads"],f"{method}_{s}") for s in SEEDS}
    else:
        ck = {str(x["seed"]):x["checkpoint"]["sha256"] for x in hist.get("heads",[])}
    if method in ("HS","SG"):
        params = {str(x["seed"]):x["params"] for x in hist.get("heads",[])}
    elif method in ("E","F"):
        params = {str(s):PARAMS for s in SEEDS}
    else:
        params = {"optimized":0,"stored_center_scalars":2*WIDTH}
    definitions = {
        "E":"Task32 endpoint of each response",
        "F":"Task27 full-response single-view LogMeanExp head",
        "CL":"Task52 negative Euclidean distance to the success centroid of final-layer last-minus-first response span vectors",
        "SG":"Official author gate using endpoint and adjacent token transitions at block 21",
        "HS":"Task52 paper reimplementation, two-layer Transformer on actual reencoded delimiter boundaries and the last token",
    }
    status = rec.get("status","BLOCKED_IDENTITY")
    if (method == "SG" and not rec) or (method == "HS" and not new):
        status = "BLOCKED_NATIVE_IMPLEMENTATION"
    return {"status":status,"detail":rec.get("detail",""),"native_definition":definitions[method],
            "source_url":hist.get("source_url", CLUE_SRC_URL if method=="CL" else "NA"),
            "layer_one_based":rec.get("layer","NA"),"state_vectors_per_pool":rec.get("states","NA"),
            "fp16_read_bytes_per_pool":rec.get("fp16_bytes","NA"),"head_params_by_seed":json.dumps(params),
            "matched_head_sha256_by_seed":json.dumps(ck),"historical_score_sha256_by_seed":json.dumps({str(x["seed"]):x["score"]["sha256"] for x in hist.get("heads",[])}),
            "replay_max_abs_score_delta":json.dumps(new.get("max_abs_archive_error",{})),
            "train_pool_binding_sha256":domain["binding"]["sha256"],
            "code_or_boundary_sha256":trace_or_na(hist,"code" if method=="SG" else "boundary") if method in ("SG","HS") else (
              SOURCE_HASH[T52/"clue/clue52.py"] if method=="CL" else "NA"),
            "score_npz_sha256":trace_or_na(arc["pools"][p] if method=="SG" else score["pools"][p],"scores")}


def native_table(inp, stat, score, arc):
    rows = []
    absolutes = absolute_rows(stat)
    compares = comparison_rows(stat)
    opts = {"C1-E","C1-F"}
    for p, pool in PAPER_POOLS.items():
        anchor = {"pool":pool,"train_domain":DOMAIN[p],**identity(inp["pools"][p])}
        for m, display in ARCH:
            detail = native_info(p,m,inp,score,arc)
            subset = [x for x in absolutes if x["pool"] == pool and x["method"] == m]
            if not subset:
                rows.append({"record":"missing",**anchor,"method":m,"display_name":display,**detail})
            for x in subset:
                rows.append({"record":"absolute",**anchor,**x,"display_name":display,**detail})
        rows.append({"record":"not_comparable",**anchor,"method":"LiLaVe","status":"NOT_COMPARABLE",
                     "detail":"No pinned matching 1.5B multi-layer features and complete reproducible training/scoring interface; not part of m=18."})
        for x in compares:
            if x["pool"] == pool and (x["family"] == "external" or x["comparison"] in opts):
                rows.append({"record":"contrast",**anchor,"status":"COMPLETE",**x})
    return rows


def rm_details(k, entry, arc_pool):
    display, role, scorer, repo = RM_MODELS[k]
    mod = entry.get("model",{})
    return {"model":display,"method":k,"role":role,"official_interface":scorer,"official_model_card":f"https://huggingface.co/{repo}",
            "status":entry["status"],"detail":entry.get("detail",""),
            "weight_revision":entry.get("revision",mod.get("revision","NA: bound by archived shard SHA-256")),
            "model_parameters":entry.get("params",mod.get("parameters_on_disk")) or "NA",
            "model_config_sha256":mod.get("config_sha256","NA"),"shard_inventory":json.dumps(mod.get("safetensors",[]),sort_keys=True),
            "original_score_sha256":trace_or_na(entry,"score"),"archive_receipt_sha256":trace_or_na(entry,"historical_receipt"),
            "archived_stat_sha256":trace_or_na(entry,"statistics" if "statistics" in entry else "historical_metrics_csv"),
            "archived_score_path":entry.get("score",{}).get("path","NA"),"normalized_score_npz_sha256":trace_or_na(arc_pool,"scores"),
            "historical_scoring_seconds":entry.get("historical_scoring_seconds","NA"),"historical_batch":entry.get("historical_batch","NA"),
            "historical_gpu":entry.get("historical_gpu","NA"),"gpu_forwards_this_task":entry.get("forwards_this_task",0)}


def reward_tables(inp, stat, arc):
    small, large = [], []
    summaries = absolute_rows(stat)
    compares = comparison_rows(stat)
    for p, pool in PAPER_POOLS.items():
        anchor = {"pool":pool,"train_domain":DOMAIN[p],**identity(inp["pools"][p])}
        arp = arc["pools"][p]
        for k in RM_MODELS:
            detail = rm_details(k,arp["reward"][k],arp)
            out = small if k in REM else large
            selected = [x for x in summaries if x["pool"]==pool and x["method"]==k and x["seed"]=="mean"]
            for x in selected or [{"status":"BLOCKED_IDENTITY","metric":"NA"}]:
                out.append({"record":"absolute",**anchor,**x,**detail,
                       "evaluation_role":"small-model comparator" if k in REM else "7B–8B historical reference",
                       "stat_provenance":("sealed Skywork history" if k=="skywork" else "CPU replay on original archived scores")})
            if k in REM:
                for x in compares:
                    if x["pool"]==pool and x["comparison"]==f"C1-{k}":
                        out.append({"record":"exploratory_paired",**anchor,**detail,**x})
    return small, large


def archived_training_costs(inp, arc):
    sg_manifest = read_json(pin(arc["provenance"]["training_1p5b_manifest.json"]))
    hs_select = read_json(pin({**source(R1/"manifests/HSRM_MATCHED/selection_frozen.json"),
                              "sha256":SOURCE_HASH[R1/"manifests/HSRM_MATCHED/selection_frozen.json"]}))
    records = []
    for d in DOMAINS:
        p = "test" if d=="gsm8k" else "math"
        for m in ("E","F"):
            for s in SEEDS:
                ck = inp["training"][d]["heads"].get(f"{m}_{s}")
                if not ck:
                    continue
                trace = Path(ck["path"]).with_name("trace.json")
                if not trace.is_file():
                    continue
                items = read_json(trace)
                check(any(x["checkpoint_sha256"]==ck["sha256"] for x in items), "Native head historical training trace binding")
                records.append({"record":"historical_training","train_domain":d,"method":m,"seed":s,"status":"VERIFIED_HISTORICAL",
                    "optimized_params":PARAMS,"train_epochs":len(items)-1,"optimization_seconds":sum(x["train_seconds"] for x in items),
                    "peak_allocated_bytes":max(x.get("peak_gpu_bytes",0) for x in items),"receipt_sha256":sha(trace),
                    "scope":"Archived trace receipt; sum of training time and max recorded peak across epochs."})
        for n in arc["pools"][p]["native"]["SG"].get("heads",[]):
            path = Path(n["checkpoint"]["path"]).with_name("run_result.json")
            pointer = next((x for x in sg_manifest["run_results"] if x["path"]==str(path)),None)
            if not pointer:
                continue
            run = read_json(pin(source(path,pointer["sha256"])))
            check(run["best_checkpoint_sha256"]==n["checkpoint"]["sha256"],"SG-LDSV historical cost binds the selected head")
            records.append({"record":"historical_training","train_domain":d,"method":"SG","seed":n["seed"],"status":"VERIFIED_HISTORICAL",
                "optimized_params":n["params"],"train_epochs":run["epochs_completed"],"wall_seconds":run["wall_seconds"],
                "receipt_sha256":pointer["sha256"],"scope":"Historical author's SG-LDSV run result bound to selected checkpoint."})
        for n in arc["pools"][p]["native"]["HS"].get("heads",[]):
            path = R1/"logs/hsrm_matched"/f"1p5b_{d}_seed_{n['seed']}.jsonl"
            if not path.is_file():
                continue
            r = read_jsonl(path)[-1]
            good = next(x for x in hs_select["records"] if x["checkpoint_sha256"]==n["checkpoint"]["sha256"])
            check(r["gradient_step"]==good["final_step"] and r["val_pair_macro"]==good["val_pair_macro"] and r["dataset"]==d,
                  "HSRM historical train time trace and frozen checkpoint")
            records.append({"record":"historical_training","train_domain":d,"method":"HS","seed":n["seed"],"status":"VERIFIED_HISTORICAL",
                "optimized_params":n["params"],"batch":8,"batch_unit":"questions","training_steps":r["gradient_step"],
                "wall_seconds":r["wall_seconds"],"receipt_sha256":sha(path),"scope":"Fixed 1000-update archive wall clock including logged validation."})
    return records


def efficiency_table(inp, train, score, cache, arc, bench):
    rows = []
    for name, cell in train["cells"].items():
        d,a,s = name.split("/")
        count = cell.get("per_view_optimization_state_reads")
        rows.append({"record":"head_training","train_domain":d,"method":a,"seed":s,"status":cell["status"],
            "gpu":GPU,"batch":32,"batch_unit":"pairs","train_epochs":cell.get("epochs_trained","NA"),
            "state_vectors":2*count if count is not None else "NA","fp16_bytes":cell.get("optimization_fp16_bytes","NA"),
            "optimized_params":cell.get("params","NA"),"wall_seconds":cell.get("run_wall_seconds","NA"),
            "optimization_seconds":cell.get("training_seconds","NA"),"peak_allocated_bytes":cell.get("peak_allocated_bytes","NA"),
            "receipt_sha256":trace_or_na(cell,"receipt"),"scope":"Both views with optimization pair repetitions. Wall includes dev and train scoring and checkpoints."})
    for d,x in score["class_centers"].items():
        rows.append({"record":"native_training","train_domain":d,"method":"CL","status":"VERIFIED_NATIVE","device":"CPU",
            "layer_one_based":28,"state_vectors":x["train_states_logical"],"unique_state_vectors":x["train_unique_state_indices"],
            "fp16_bytes":x["train_states_logical"]*WIDTH*2,"wall_seconds":x["train_sec"],"optimized_params":0,
            "stored_center_scalars":2*WIDTH,"receipt_sha256":trace_or_na(x,"center"),"scope":"Fit from the frozen training labels and first/last response states."})
    for p,pool in PAPER_POOLS.items():
        at = {"pool":pool,"train_domain":DOMAIN[p]}
        ca = cache["pools"][p]
        rows.append({"record":"backbone_target_cache",**at,"method":"Qwen2.5-Math-1.5B","status":ca["status"],
            "layer_one_based":28,"gpu":GPU if ca.get("forward_batches",0) else "NA","batch":4 if ca.get("forward_batches",0) else 0,
            "batch_unit":"candidates","state_vectors":ca.get("shape",[0])[0],"fp16_bytes":ca.get("values",{}).get("bytes","NA"),
            "forward_candidates":ca.get("forward_candidates",0),"forward_batches":ca.get("forward_batches",0),
            "backbone_seconds":ca.get("forward_seconds","NA"),"wall_seconds":ca.get("extraction_total_seconds","NA"),
            "peak_allocated_bytes":ca.get("peak_allocated_bytes","NA"),"receipt_sha256":trace_or_na(ca,"receipt"),
            "scope":"Response-only storage, teacher-forced BF16 backbone when restored; audit wall when reused. Candidate generation excluded."})
        main_scores = score["pools"][p]
        for m,x in main_scores.get("methods",{}).items():
            params = PARAMS if m in (*VIEWS,"E","F") else 0 if m=="CL" else next(
                (y["params"] for y in arc["pools"][p]["native"]["HS"].get("heads",[])),"NA")
            rows.append({"record":"target_readout",**at,"method":m,"status":x.get("status","COMPLETE"),
                "layer_one_based":x.get("layer","NA"),"device":"cpu" if m=="CL" else "cuda","gpu":"NA" if m=="CL" else GPU,
                "batch":x.get("batch","NA"),"batch_unit":"candidates","state_vectors":x.get("states","NA"),
                "unique_state_vectors":x.get("unique_states",x.get("states","NA")),"fp16_bytes":x.get("fp16_bytes","NA"),
                "streams":x.get("streams",0),"optimized_params":params,"wall_seconds":x.get("seconds","NA"),
                "peak_allocated_bytes":x.get("peak","NA"),"receipt_sha256":trace_or_na(main_scores,"scores"),
                "scope":"Input footprint for a method/view across the pool. Wall measures all reported streams together."})
        sg = arc["pools"][p]["native"]["SG"]
        for rec in sg.get("heads",[]):
            rows.append({"record":"historical_target_readout",**at,"method":"SG","seed":rec["seed"],"status":sg["status"],
                "layer_one_based":21,"state_vectors":sg["states"],"fp16_bytes":sg["fp16_bytes"],"optimized_params":rec["params"],
                "wall_seconds":rec.get("historical_seconds") if rec.get("historical_seconds") is not None else "NA",
                "receipt_sha256":rec["score"]["sha256"],"scope":"Verified one historical target stream per seed. No new block-21 target forward."})
        for k,x in arc["pools"][p]["reward"].items():
            rows.append({"record":"historical_rm_score",**at,"method":k,"status":x["status"],"batch":x.get("historical_batch","NA"),
                "gpu":x.get("historical_gpu","NA"),"wall_seconds":x.get("historical_scoring_seconds","NA"),
                "peak_allocated_bytes":x.get("historical_peak_bytes","NA"),"forward_batches":0,
                "receipt_sha256":trace_or_na(x,"score"),"scope":"Own full-model archived wall clock. Zero reward model forwards in v33."})
    if bench:
        for k,y in bench["profile"].items():
            method, batch = k.rsplit("/batch",1)
            for phase in ("pure_head","hot_mmap_to_score","reencode_text_to_score"):
                x = y[phase]
                rows.append({"record":"latency_benchmark","pool":"historical_gsm8k_dev_32_candidates","method":method,
                    "status":bench["status"],"train_domain":"gsm8k","device":y["device"],"gpu":y["gpu"],"batch":int(batch),
                    "batch_unit":"candidates","phase":phase,"layer_one_based":y["layer"],"state_vectors":y["state_vectors_for_32"],
                    "fp16_bytes":y["state_vectors_for_32"]*WIDTH*2,"latency_p50_ms":x["p50_ms"],"latency_p95_ms":x["p95_ms"],
                    "peak_allocated_bytes":x["vram_peak_bytes"],"incremental_peak_allocated_bytes":x["vram_increase_bytes"],
                    "timed_trials":len(x["raw_ms"]),"scope":"Readout input geometry for the whole 32-candidate dev set. Latencies are per batch."})
    return rows + archived_training_costs(inp,arc)


def fmt(x):
    return "NA" if x is None else f"{x:.3f}"


def interval_text(x, signed=False):
    if not x:
        return "NA"
    val, (lo,hi) = x["value"],x["ci95"]
    return (f"{val:+.3f}" if signed else f"{val:.3f}") + f" [{lo:.3f}, {hi:.3f}]"


def table(lines, columns, rows):
    lines.extend(["", "| " + " | ".join(columns) + " |", "| " + " | ".join(["---"]*len(columns)) + " |"])
    lines.extend("| " + " | ".join(str(x).replace("|","/") for x in r) + " |" for r in rows)
    lines.append("")


def training_dataset_record(inp, d):
    x=inp["training"][d]
    z=x["train_dev"]
    return [d,z["train"].get("candidates",z["train"].get("rows","NA")),
            z["val"].get("candidates",z["val"].get("rows","NA")),x["pairs"],x["binding"]["sha256"]]


def report_text(inp, train, stat, score, cache, arc, bench, status, blockers, cpu):
    head_count = stat["head_count"]
    streams = stat["streams"]
    verified_external = sum("nominal" in x for q in stat["pools"].values() for x in q["external"])
    conclusions = [f"{PAPER_POOLS[p]} {interval_text(stat['pools'][p]['primary']['simultaneous'],True)}"
                   for p in POOLS if stat["pools"][p]["primary"]]
    prm = Counter(x["primary"]["direction"] for x in stat["pools"].values() if x["primary"])
    lines = ["# TPAMI3-SMALL-SCALE-AND-RM-01 v33 综合报告", "", f"**总状态 {status}**",
        "", f"Qwen2.5-Math-1.5B 共完成 **{head_count}/12 个新共享头**和 **{streams}/36 条固定池目标评分流**。"
            f"同骨干外部家族可检 **{verified_external}/18 项**。所有候选均来自封存历史题池。",
        "", f"C1−C0 主指标以百分点计，括号内为三项同时 95% CI。{'，'.join(conclusions)}。"
            f"同时区间支持正向 {prm['POSITIVE']} 项、负向 {prm['NEGATIVE']} 项、跨零 {prm['UNRESOLVED']} 项。",
        "", "## 1. 身份与目标缓存", "",
        "评分骨干为 `Qwen/Qwen2.5-Math-1.5B`，冻结权重并按已封存历史候选逐序列 teacher forcing。"
        f"仓库提交为 `{REVISION}`，模型分片 SHA-256 为 `{WEIGHT_SHA}`。原训练档案未记录权重 SHA。"
        "本次核对官方发布 LFS、配置、分词器和归档输入，并在两训练域的历史开发批次逐元素复放 FP16 状态。"
        "两个开发批次的 Endpoint 与 Full-LME 读出分数同时通过复放。"
        f" [模型提交](https://huggingface.co/{REPO}/tree/{REVISION})",
        "", "目标层为第 28 个 decoder block 的 final norm 前输出。两处缺失的 L28 缓存按历史 BF16、右补齐、batch 4 前向恢复。"
        "恢复与复用的全部缓存均按旧 SHA、偏移、候选顺序、有效回复 token 和已归档探针复核。"
        "缓存读出保持 FP16。首次提取前冻结存储底线 30 GiB，完整的缓存查找和释放空间记账见回执。"]
    if blockers:
        lines.extend(["", "### 阻塞与无法交付项", "", *[f"- {x}" for x in blockers]])
    cache_rows=[]
    for p in POOLS:
        card, ca = inp["pools"][p],cache["pools"][p]
        cache_rows.append([PAPER_POOLS[p],DOMAIN[p],card["questions"],card["candidates"],ca["status"],ca.get("forward_candidates",0),
            fmt(ca.get("forward_seconds")), f"`{trace_or_na(ca,'values')}`"])
    table(lines,["目标池","训练域","原题","候选","L28 缓存","本次前向候选","GPU 前向秒","原始状态 SHA-256"],cache_rows)
    lines.extend(["GSM8K_FIXED、MATH_FIXED 为历史固定池，SVAMP_OOD 为 GSM8K 训练头的历史外推池。三个池均已在以往研究中访问。"
                  "候选生成器沿用历史 Qwen Math7B，所有原始题候选、正确性、顺序和 R9 分组沿用已封存资产。",
                  "", "## 2. 正式 C0/C1 训练", "",
                  "两个训练域分别用原域训练标签和开发集。每个域完整保留 `42、123、456` 三个种子。"
                  "C0/C1 同域同种子的历史 Full-LME epoch 0 张量、逐题配对、每轮批序和初始读出分数均已核验。"
                  "各回复均匀切为 `ceil(T/4)` 个箱。H 按箱首取状态，T 按箱尾取状态。极短回复的重合索引保持历史定义。",
                  "", "共享头由无偏置 1536→128 投影、LayerNorm(128)、128→32 ReLU、温度为 1 的 LogMeanExp 和 32→186→1 MLP 组成。"
                  "每个头实测 207,317 个参数，两视图共用权重。C0 对两视图排序损失取等权均值。"
                  "C1 另在两视图正负分差上加 `0.1 × Huber(delta=1)`。"
                  "AdamW 学习率 0.001、权重衰减 0.0001、32 对每批、裁剪 1、最多 5 轮、patience 2。"
                  "CPU 独立复核两视图 strict Pair-Macro 等权均值并锁定最早最佳开发轮，随后开始目标评分。"])
    table(lines,["训练域","训练候选","开发候选","训练对","历史训练绑定 SHA-256"],
          [training_dataset_record(inp,d) for d in DOMAINS])
    table(lines,["训练域","方法","seed 42 选中轮","seed 123 选中轮","seed 456 选中轮"],
          [[d,a,*[train["cells"][f"{d}/{a}/{s}"].get("selected_epoch","NA") for s in SEEDS]] for d in DOMAINS for a in ARMS])
    lines.extend(["## 3. 主指标、次指标与视图分歧", "",
                  "10,000 次按原题整组配对重抽，每个样本保留本题全部 50 组 R9、三种子、两视图和全部方法。"
                  "PCG64 随机种子按 GSM8K、SVAMP、MATH 依次为 102025、202025、302025。"
                  "strict Pair-Macro 平均含正负候选的题，分数打平计为未胜。AUROC 按打平半胜。Best 按最高分并列分数取成功比例，"
                  "GSM8K/SVAMP 用 Best@8，MATH 保留原 R9 组大小并报告 Best@≤8。MATH 的 17,000 个 R9 组中，4/5/6/7/8 候选的组分别为 100/50/200/150/16,500。",
                  "", "主表差值单位为百分点。先对每种子按配对重抽计算差，再等权合并两视图和三个种子。"
                  "分歧以题内正负对的分差符号定义，两视图均为零计一致，只有一视图为零计分歧。"
                  "分歧下降取 C0−C1，正值表示分歧减少。"])
    results=[]
    aux=[]
    for p in POOLS:
        rec=stat["pools"][p]; pr=rec["primary"] or {}; seeds=pr.get("seed_pp",{})
        gap=next((x for x in rec["secondary"] if x["metric"]=="disagreement"),{})
        results.append([PAPER_POOLS[p],interval_text(pr.get("simultaneous"),True),
           " / ".join(fmt(seeds.get(str(s))) for s in SEEDS),
           interval_text(rec["gap"].get("C0",{}).get("mean")), interval_text(rec["gap"].get("C1",{}).get("mean")),
           interval_text(gap.get("simultaneous"),True)])
        aux.extend((p,x) for x in rec["secondary"])
    table(lines,["目标池","主 Δ 与同时 CI m=3","种子 Δ 42 / 123 / 456","C0 分歧率 %","C1 分歧率 %","分歧下降与同时 CI m=21"],results)
    table(lines,["目标池","视图","次指标","C1−C0 与同时 95% CI m=21","方向"],
          [[PAPER_POOLS[p],x["view"],best_label(p) if x["metric"]=="best" else x["metric"],interval_text(x["simultaneous"],True),x["direction"]]
           for p,x in aux if x["metric"]!="disagreement"])
    lines.extend(["绝对指标区间为逐项 95% CI。种子结果、两种区间、零差诊断及每个目标评分流对应的检查点 SHA 均见 `TABLE_1P5B_C0_C1.csv`。",
        "", "## 4. 同骨干外部算法与探针", "",
        "- Endpoint 使用 Task32 历史头读取每个候选末状态。Full-LME 使用 Task27 历史头读取全部回复状态。两个探针在三池从原状态复放，各保留三个原种子。",
        "- CLUE 按 Task52 取最后层回复末状态减首状态，训练正确性标签估计两类中心，按到成功类中心的负欧氏距离评分。"
        "历史候选的回复跨度替代论文显式思维跨度，仍保留成功类距离。无梯度训练，两个 1536 维中心都留档。"
        f" [CLUE 原文]({CLUE_SRC_URL})",
        "- SG-LDSV 核对并复用作者实现的门控与相邻转移，冻结提交 `6a1f99c6bed68c0252d8303e48d81e304afbff17`。"
        "读取第 21 层全部回复状态。三池沿用 1536 宽、同训练域和三个历史种子的评分。"
        f" [SG-LDSV 实现]({SG_SRC_URL})",
        "- HSRM 使用 Task52 论文复实现的两层 Transformer。训练固定 1,000 步，读取候选重编码后每个步骤分隔符前一状态和末状态。"
        "原作者归档仓库仅公开说明，本次使用完整归档的 Task52 实现、逐候选索引和 1536 宽检查点。"
        f" [HSRM 原文]({HS_SRC_URL})",
        "- LiLaVe 标为 `NOT_COMPARABLE`，存档中缺少匹配 1.5B 的封存多层特征及完整可核验训练评分接口。"
        "CLUE 全层与 SG-LDSV 末层适配属于条件附加项，本次只执行冻结的末层 CLUE 与原生层 SG-LDSV。",
        "", "外部算法按各自的训练、层位和访问预算评价。绝对值表各列按百分数报告，每个单元格依次为 Best、Pair-Macro、AUROC。"])
    mean = lambda p,k: stat["pools"][p]["absolute"].get(k,{}).get("mean",{})
    ways=[*[(f"{a}/{v}",f"{a} {v}") for a in ARMS for v in VIEWS],*ARCH]
    table(lines,["读出","GSM8K_FIXED @8","SVAMP_OOD @8","MATH_FIXED @≤8"],
          [[label,*[" / ".join(fmt(mean(p,k).get(m,{}).get("value")) for m in ("best","pair_macro","auroc")) for p in POOLS]] for k,label in ways])
    ext=[]
    for p in POOLS:
        ext.extend((p,x) for x in stat["pools"][p]["external"])
    count=Counter(x.get("direction",x.get("status","NA")) for p,x in ext)
    lines.extend([f"外部 18 项 Best 差同时 95% CI 支持正向 {count['POSITIVE']} 项、负向 {count['NEGATIVE']} 项、跨零 {count['UNRESOLVED']} 项，"
                  f"阻塞 {18-verified_external} 项。差值为 C1 对各外部算法的百分点差。"])
    table(lines,["目标池","C1 视图","外部对照","Best 差与同时 CI m=18","方向或阻塞"],
          [[PAPER_POOLS[p],x["view"],METHOD_NAME[x["comparison"].split("-")[1]],interval_text(x.get("simultaneous"),True),
            x.get("direction",x.get("status","NA"))] for p,x in ext])
    lines.extend(["`TABLE_1P5B_NATIVE_ALGORITHMS.csv` 保存逐种子绝对指标及区间、Endpoint 和旧 Full-LME 的探索性配对差、"
                  "原生步骤重放最大绝对误差、匹配模型哈希和每方法访问状态量。",
                  "", "## 5. 独立奖励模型", "",
                  "小模型组仅纳入通用奖励模型 InternLM2-1.8B-Reward 和数学专项过程奖励模型 ReasonFlux-PRM-1.5B。"
                  "两者的三池官方接口标量分数均按原模型证据、逐候选 ID/原文/顺序、标签和 R9 身份核验后复用。"
                  "归档记录以配置与分片 SHA 固定权重身份，ReasonFlux 部分分片存档已缺，仅保留当时的分片 SHA 和评分身份回执。"
                  "独立奖励模型成本包含自身完整模型前向，C0/C1 参数量只计新增读出头。"
                  "各小模型的探索性配对差与 95% CI 见 `TABLE_1P5B_REWARD_MODELS.csv`。"])
    table(lines,["模型","目标池","Best % 与 CI","Pair-Macro % 与 CI","AUROC % 与 CI"],
          [[METHOD_NAME[k],PAPER_POOLS[p],*[interval_text(mean(p,k).get(m)) for m in ("best","pair_macro","auroc")]] for k in REM for p in POOLS])
    small_deltas=[]
    for p in POOLS:
        for x in stat["pools"][p]["exploratory"]:
            key=x["comparison"].removeprefix("C1-")
            if x["metric"]=="best" and key in REM:
                small_deltas.append([PAPER_POOLS[p],x["view"],METHOD_NAME[key],interval_text(x["nominal"],True)])
    table(lines,["目标池","视图","独立模型","C1−RM 的 Best 点差与探索性 95% CI"],small_deltas)
    sk=arc["pools"]["svamp"]["reward"]["skywork"]
    lines.extend(["7B–8B 组只读引用推理向 Eurus-RM-7B 和通用 Skywork-Reward-Llama-3.1-8B-v0.2。"
                  "Eurus 使用历史分数做 CPU 报表复算，Skywork GSM8K/MATH 原统计表直接引用。"
                  "Skywork SVAMP 沿用 `TPAMI3-SKYWORK-SVAMP-01` 封存原始评分与统计区间，独立 RM 的新增前向合计 0。",
                  "", f"Skywork SVAMP 模型修订 `{sk.get('revision','NA')}`。原始评分 SHA-256 `{trace_or_na(sk,'score')}`，"
                  f"原统计 SHA-256 `{trace_or_na(sk,'statistics')}`。`TABLE_7B_RM_SKYWORK_SVAMP_AUDIT.csv` 保留逐指标引用与前向次数。"])
    table(lines,["Skywork SVAMP 归档指标","百分数与原 95% CI"],
          [[k,interval_text(mean("svamp","skywork").get(m))] for k,m in (("Best@8","best"),("Pair-Macro","pair_macro"),("AUROC","auroc"))])
    lines.extend(["## 6. 效率边界与成本", "",
        "状态数按相应读出实际索引位置记账，FP16 状态每个 3,072 字节。同视图的多个评分流共享输入时，表中状态字节是该输入的规模，"
        "时间按实际运行的评分流数记录。训练状态读取计入正负配对复用和 H/T 两视图。纯头计时以已驻留输入开始，热 mmap 计时包括切片、传输和读出，"
        "端到端验证从原题候选文本分词并运行完整冻结骨干，取指定层状态后运行对应读出。候选生成成本不含于本实验。"
        "状态读出比例只用于描述已产出缓存的访问量。",
        "", f"计时环境为 {GPU}。批大小 1 与 8，固定 32 条历史 GSM8K dev 候选，预热 3 次、计时 24 次，每次同步 CUDA。"
        "同一 GPU 驻留冻结骨干和基线头，附表并列保留峰值分配显存及相对每次调用开始时的增量。"
        "CLUE 的纯头及缓存评分读取走 CPU，重编码仍用 GPU。不同归档期的成本另列历史来源。"])
    timings=[]
    if bench:
        for k,r in bench["profile"].items():
            timings.append([k,*[f"{fmt(r[c]['p50_ms'])} / {fmt(r[c]['p95_ms'])}" for c in ("pure_head","hot_mmap_to_score","reencode_text_to_score")]])
    if timings:
        table(lines,["方法与批大小","纯头 p50/p95 ms","热 mmap p50/p95 ms","重编码到分数 p50/p95 ms"],timings)
    lines.extend(["`TABLE_1P5B_EFFICIENCY.csv` 同时给出所有池的实际读取量、缓存重提取时间、各头训练墙钟和显存、评分成本与历史独立 RM 运行时间。"
        "缺归档计量字段记为 NA。",
        "", "## 7. 复算与交付", "",
        f"两次独立 CPU 进程复算记录 `{cpu['count']}` 次成功，三件输出逐字节一致。"
        f"统计产物 SHA-256 `{sha(RESULT)}`，新评分回执 SHA-256 `{sha(SCORE_RECEIPT)}`。"
        "`FINAL_MANIFEST.json` 保存冻结锁、候选身份、每个目标评分数组 SHA、选中权重及完整档案引用。",
        "", f"AutoDL 目录 `{ROOT}`。`runs/` 保留各种子逐轮指标、开发与训练分数、训练权重、优化器和 RNG 状态。"
        "`scores/` 保存 36 条主评分流与同骨干复放原分数，`historical/` 保存逐候选对齐的原始基线分数。"
        "分池原始候选绑定与 R9 路径在 `INPUT_IDENTITY_LOCK.json`。完整归档和检查点仍在 AutoDL。",
        "", "```bash",f"cd '{ROOT}'",
        "sha256sum -c SHA256SUMS.txt",
        "OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 /root/autodl-tmp/sgldsv-env/bin/python stats33.py",
        "tail -f logs/gpu_pipeline.log logs/metrics_pipeline.log", "```", "",
        "交付数据包包含五张 CSV、逐候选原始分数、固定池候选绑定、完整统计区间、效率原始时延与 SHA 校验。"
        "论文数据母表沿用原归档版本。任务在规定实验和复算结束后停止。", ""])
    return "\n".join(lines)


def replay_receipt():
    logfile = ROOT/"logs/metrics_pipeline.log"
    lines = logfile.read_text().splitlines()
    matches = [line.split()[1:] for line in lines if line.startswith("V33_CPU_REPLAY_MATCH ")]
    hashes = [sha(k) for k in (RESULT, ABS, CMP)]
    check(len(matches)>=2 and all(x==hashes for x in matches), "Two separate CPU replays and three byte-identical outputs")
    receipt = {"status":"PASS","count":len(matches),"outputs":dict(zip([x.name for x in (RESULT,ABS,CMP)],hashes,strict=True)),
               "engine":source(ROOT/"stats33.py"),"log":source(logfile),"draws_per_pool":10000,"independent_processes":True}
    seal(REPLAY,receipt)
    return receipt


def completion(train, score, stat, arc, bench):
    notes=[]
    for k,v in train["cells"].items():
        if v["status"]!="COMPLETE":
            notes.append(f"{k} {v['status']} {v.get('detail','')}")
    for p in POOLS:
        rec=score["pools"][p]; sn=stat["pools"][p]; pool=PAPER_POOLS[p]
        if rec["status"]!="COMPLETE":
            notes.append(f"{pool} {rec['status']} {rec.get('detail','')}")
        for m,_ in ARCH:
            if m not in sn["absolute"]:
                x=(rec.get("methods",{}).get(m) or arc["pools"][p]["native"].get(m,{}))
                tag="BLOCKED_NATIVE_IMPLEMENTATION" if m in ("CL","SG","HS") else "BLOCKED_IDENTITY"
                notes.append(f"{pool} {METHOD_NAME[m]} {x.get('status',tag)} {x.get('detail','评分或复放条件不足')}")
        for k,y in arc["pools"][p]["reward"].items():
            if not y["status"].startswith("VERIFIED"):
                notes.append(f"{pool} {METHOD_NAME[k]} {y['status']} {y.get('detail','')}")
    if not bench or bench.get("status")!="COMPLETE":
        notes.append("效率计时分支 `BLOCKED_BENCHMARK`，见 `logs/metrics_pipeline.log`。")
    rosters = (train["complete"],stat["head_count"],score["streams"],stat["streams"])
    if rosters!=(12,12,36,36):
        notes.append(f"正式头与流未达到 12/36，实际为 {train['complete']}/12 与 {score['streams']}/36。")
    return ("COMPLETE" if not notes else "PARTIAL" if score["streams"] else "BLOCKED"),notes


def validate_deliverables(stat, score, arc, bench):
    for p in POOLS:
        v=stat["pools"][p]
        check(len(v["external"])==6 and all(x["m"]==18 for x in v["external"]),"Fixed external registry")
        if v["primary"]:
            check(v["primary"]["m"]==3 and len(v["secondary"])==7 and all(x["m"]==21 for x in v["secondary"]),
                  "Fixed primary and secondary registries")
        a=arc["pools"][p]
        h=arrays(pin(a["scores"]))
        check(set(h)==set(a["vector_sha256"]) and all(array_sha(y)==a["vector_sha256"][k] for k,y in h.items()),
              "Each historical vector retained")
        x=score["pools"][p]
        if x["status"]=="COMPLETE":
            z=arrays(pin(x["scores"]))
            check(set(z)==set(x["vector_sha256"]) and all(array_sha(y)==x["vector_sha256"][k] for k,y in z.items()),
                  "Each newly scored vector retained")
    check(arc["new_rm_forwards"]==score["new_rm_forwards"]==0,"Zero independent reward-model forwards")
    sk=arc["pools"]["svamp"]["reward"]["skywork"]
    if sk["status"]=="VERIFIED_HISTORICAL_ONLY":
        check(sha(pin(sk["score"]))=="5ae21071e9b52fe723105da799b6b4fddabfefe5a38f3c3863c41e0a4ccf48a8"
              and sha(pin(sk["statistics"]))=="9b52704ada3d039987e68f7535681e5aa14f361495b130dc09de4c39beeaefad",
              "Exact sealed Skywork no-rerun receipts")
    if bench and bench.get("status")=="COMPLETE":
        for v in bench["profile"].values():
            for method in ("pure_head","hot_mmap_to_score","reencode_text_to_score"):
                y=v[method]
                check(len(y["raw_ms"])==24 and 0<y["p50_ms"]<=y["p95_ms"],"Positive bench samples and percentiles")


def zip_delivery(paths, sums):
    temporary=BUNDLE.with_suffix(".tmp.zip")
    with zipfile.ZipFile(temporary,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for name, path in sorted(paths.items()):
            entry=zipfile.ZipInfo(name)
            entry.compress_type=zipfile.ZIP_DEFLATED
            z.writestr(entry,path.read_bytes())
        z.writestr("DATA_SHA256SUMS.txt",sums)
    with zipfile.ZipFile(temporary) as z:
        check(z.testzip() is None,"Delivery ZIP CRC verification")
    if BUNDLE.exists():
        check(sha(BUNDLE)==sha(temporary),"Delivery bundle is reproducible")
        temporary.unlink()
    else:
        temporary.rename(BUNDLE)


def deliver():
    inp=load_lock("inputs")
    train=read_json(TRAINED)
    stat=read_json(RESULT)
    score=read_json(SCORE_RECEIPT)
    cache=read_json(CACHES)
    arc=read_json(ARCHIVE)
    bench=read_json(BENCH) if BENCH.is_file() else None
    validate_deliverables(stat,score,arc,bench)
    cpu=replay_receipt()
    status, notes=completion(train,score,stat,arc,bench)

    rm, old=reward_tables(inp,stat,arc)
    tables = [train_table(inp,train,stat,score),native_table(inp,stat,score,arc),rm,old,efficiency_table(inp,train,score,cache,arc,bench)]
    check(sum(x["record"]=="head" for x in tables[0])==12,"Exact 12 roster rows")
    check(sum(x.get("family")=="external" for x in tables[1])==18,"All external family CSV rows")
    check(all(x["gpu_forwards_this_task"]==0 for x in tables[2]+tables[3]),"Only historical RM scores")
    for n,rows in zip(TABLE_NAMES,tables,strict=True):
        seal_text(ROOT/n,csv_text(rows))
    seal_text(REPORT,report_text(inp,train,stat,score,cache,arc,bench,status,notes,cpu))

    references={p:{"population":identity(inp["pools"][p]),"binding":inp["pools"][p]["binding"],
                    "frozen_references":inp["pools"][p].get("references",{}),"token_plan":inp["pools"][p]["tokens"],
                    "cache":cache["pools"][p],"score":score["pools"][p],"archived":arc["pools"][p]}
                for p in POOLS}
    external=[x for x in comparison_rows(stat) if x["family"]=="external" and "simultaneous_pp_point" not in x]
    filepaths=[REPORT,CACHES,PROBES,SCORE_RECEIPT,TRAINED,RESULT,ABS,CMP,ARCHIVE,REPLAY,
               *[ROOT/n for n in TABLE_NAMES],*LOCKS.values(),ROOT/"R0_CACHE_SEARCH.json",ROOT/"TASK_v33.md",
               ROOT/"logs/gpu_pipeline.log",ROOT/"logs/metrics_pipeline.log",ROOT/"logs/environment.txt",
               *[ROOT/n for n in ("small33.py","prepare33.py","archives33.py","gpu33.py","score33.py","stats33.py","bench33.py","deliver33.py")]]
    if bench:
        filepaths.append(BENCH)
    bundle_files={str(p.relative_to(ROOT)):p for p in filepaths}
    for p in POOLS:
        bundle_files[f"bindings/{PAPER_POOLS[p]}.npz"]=pin(inp["pools"][p]["binding"])
        des=arc["pools"][p]
        hist=pin(des["scores"])
        bundle_files[str(hist.relative_to(ROOT))]=hist
        if score["pools"][p]["status"]=="COMPLETE":
            pred=pin(score["pools"][p]["scores"])
            bundle_files[str(pred.relative_to(ROOT))]=pred
            rc=pred.with_name(pred.stem+"_RECEIPT.json")
            bundle_files[str(rc.relative_to(ROOT))]=rc
    sk=arc["pools"]["svamp"]["reward"]["skywork"]
    if sk["status"]=="VERIFIED_HISTORICAL_ONLY":
        bundle_files["skywork_history/SVAMP_scores.npz"]=pin(sk["score"])
        bundle_files["skywork_history/SVAMP_STATISTICS.json"]=pin(sk["statistics"])
    # Keep every original epoch, training/development vector and optimizer checkpoint on AutoDL.
    on_server={n:p for n,p in bundle_files.items() if p.is_relative_to(ROOT)}
    for p in [*ROOT.glob("CLUE_CENTER_*.npz"),*ROOT.glob("gpu_sessions/*.json"),
              *ROOT.glob("runs/**/*.pt"),*ROOT.glob("runs/**/*.npz"),*ROOT.glob("runs/**/*.json"),
              *[k.with_suffix(".sha256") for k in LOCKS.values()]]:
        on_server[str(p.relative_to(ROOT))]=p
    manifest={"task":"TPAMI3-SMALL-SCALE-AND-RM-01","revision":"v33","status":status,"blocking_reasons":notes,
        "official_model":inp["model"],"native_noncomparability":[{"method":"LiLaVe","status":"NOT_COMPARABLE"},*external],
        "new_heads":train["complete"],"new_main_target_streams":score["streams"],"new_rm_forwards":0,"new_candidates":0,
        "targets":references,"training_runs":train["cells"],"statistics_replays":cpu,"tables":{n:len(r) for n,r in zip(TABLE_NAMES,tables,strict=True)},
        "artifacts":{n:source(path) for n,path in sorted(on_server.items())}}
    seal(FINAL,manifest)
    on_server[FINAL.name]=FINAL
    bundle_files[FINAL.name]=FINAL
    sums="".join(f"{sha(path)}  {n}\n" for n,path in sorted(bundle_files.items()))
    zip_delivery(bundle_files,sums)
    on_server[BUNDLE.name]=BUNDLE
    seal_text(SUMS,"".join(f"{sha(path)}  {n}\n" for n,path in sorted(on_server.items())))
    print("V33_DELIVERED",status,"heads",train["complete"],"streams",score["streams"],"tables",manifest["tables"],flush=True)
    print("V33_DELIVERY_SHA",*(f"{sha(p)} {p.stat().st_size} {p.name}" for p in (REPORT,FINAL,SUMS,BUNDLE)),sep="\n",flush=True)


if __name__=="__main__":
    deliver()
