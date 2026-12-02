"""Seal 18 selected heads, all 27 scores, 9 target cells and descriptive contrasts."""
import csv
import io
import json
import os
import shutil
import zipfile
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
from preflight import MODELS, POOLS, ROOT, SEEDS, check, read, save, sha
from measures import METRICS, NAMES, Pool
from references import METHODS
from vfrm import evaluate, evaluate_7b
import batch_audit
from paper_pack import write_report


def csv_file(name, rows):
    path = ROOT / name
    with io.StringIO(newline="") as buf:
        writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        data = buf.getvalue().encode()
    path.write_bytes(data)


def order(stream, cols=METRICS):
    return np.array([stream[k] for k in cols], dtype=float)


def run():
    gate = read(ROOT / "PREFLIGHT.json")
    train = read(ROOT / "TRAINING_LOCK.json")
    refs = read(ROOT / "REFERENCE_AUDIT.json")
    check(sha(ROOT / "PROTOCOL.json") == gate["protocol_sha"] == train["protocol_sha"] and
          sha(gate["r9_path"]) == gate["r9_sha"], "input/protocol lock")
    check(refs["status"] == "PASS" and all(sha(p) == h for p, h in refs["source_sha256"].items()), "archived comparisons")
    ref = {(row["model"], row["pool"], row["method"]): row for row in refs["means"]}
    checkpoints = {(v["model"], v["domain"], v["seed"]): v for v in train["cells"]}
    expected_heads = {(m, d, s) for m in MODELS for d in ("gsm8k", "math") for s in SEEDS}
    check(set(checkpoints) == expected_heads and len(list((ROOT/"checkpoints").rglob("*.pt"))) == 18, "18 unique formal heads")
    selected = []
    for owner, rec in checkpoints.items():
        native = read(rec["native_result"])
        check(sha(ROOT / rec["file"]) == rec["sha256"] == native["best_checkpoint_sha256"] and
              sha(rec["history"]) == native["log_sha256"] and rec["parameters"] == 2*MODELS[rec["model"]]+2, "fit receipt")
        selected.append({k:rec[k] for k in ("model","domain","seed","epoch","dev_pair","epochs_trained","parameters","wall_seconds","file","sha256")})
    allseeds, summary, streams, comp, layers = [], [], [], [], []
    for m in MODELS:
        for ds in POOLS:
            name = NAMES[ds]
            domain = "math" if ds == "math" else "gsm8k"
            spec = gate["specs"][m + "/" + ds + "_test"]
            panel = Pool(spec)
            cell = []
            for s in SEEDS:
                ck = checkpoints[m,domain,s]
                path = ROOT / "scores" / m / ds / f"seed_{s}.jsonl"
                values, side, header = panel.raw(path, "swift_l28", s, ds)
                actual_meta = ROOT / "inputs" / m / (ds+"_test") / "candidate_meta.jsonl"
                check(header["protocol_frozen_sha256"] == side["protocol_sha256"] == gate["protocol_sha"] and
                      side["training_manifest_sha256"] == sha(ROOT/"TRAINING_LOCK.json") and
                      side["source_sha256"] == header["checkpoint_sha256"] == ck["sha256"] and
                      side["cache_data_sha256"] == spec["raw"]["sha256"] and
                      side["candidate_meta_sha256"] == sha(actual_meta) and side["family"] == domain and
                      side["zero_shot"] == (ds == "svamp") and side["nonfinite_count"] == 0, "score provenance")
                with actual_meta.open() as f:
                    for line, key, label in zip(f, panel.ids, panel.y, strict=True):
                        v = json.loads(line)
                        check((str(v["problem_id"]),int(v["candidate_index"])) == key and int(v["label"]) == label, "score labels")
                stats = panel.measure(values, native=evaluate if m == "QM1.5" else evaluate_7b)
                item = dict(model=m, pool=name, train_domain=domain, seed=s, selected_epoch=ck["epoch"],
                            **{k:stats[k] for k in METRICS},
                            **{k:v for k,v in stats.items() if k not in METRICS})
                allseeds.append(item)
                cell.append(order(item))
                streams.append(dict(model=m, pool=name, seed=s, candidate_rows=len(values), file=str(path.relative_to(ROOT)),
                                    sha256=side["score_file_sha256"], checkpoint_sha256=ck["sha256"],
                                    binding_sha256=spec["binding_sha"], metadata_sha256=side["candidate_meta_sha256"],
                                    scored_cache_sha256=side["cache_data_sha256"]))
            avg = np.mean(cell, axis=0)
            summary.append(dict(model=m, pool=name, train_domain=domain, seeds=3, view="Full", block=28, hook=27,
                                questions=panel.nq, mixed_questions=int(panel.mixed.sum()), candidates=len(panel.y),
                                r9_groups=panel.groups, **dict(zip(METRICS, avg.tolist(), strict=True))))
            for method in METHODS + (() if m == "LM3" else ("SWIFT-L21",)):
                rhs = order(ref[m,name,method])
                difference = avg - rhs
                dest = layers if method == "SWIFT-L21" else comp
                row = dict(model=m, pool=name, method=method)
                for i,k in enumerate(METRICS):
                    row["swift_l28_"+k] = float(avg[i])
                    row["comparator_"+k] = float(rhs[i])
                    row[k.replace("_pct","_delta_pp")] = float(difference[i])
                dest.append(row)
            print("AUDITED", m, ds, flush=True)
    check(len(list((ROOT/"scores").rglob("*.jsonl"))) == len(streams) == len(allseeds) == 27 and
          len(summary) == 9 and len(comp) == 27 and len(layers) == 6, "final task counts")
    wins = []
    for name, group in [(n, [x for x in comp if x["method"] == n]) for n in METHODS] + [("SWIFT-L21", layers)]:
        for k in METRICS:
            col = k.replace("_pct","_delta_pp")
            vals = np.array([r[col] for r in group])
            wins.append(dict(comparator=name, metric=k, scope_cells=len(vals), wins=int((vals>0).sum()),
                             ties=int((vals==0).sum()), losses=int((vals<0).sum())))
    batch_audit.verify(gate)
    combined = {}
    for k in METRICS:
        col = k.replace("_pct","_delta_pp")
        vals = [min(r[col] for r in comp if (r["model"],r["pool"]) == (t["model"],t["pool"])) for t in summary]
        combined[k] = {"strict_first":sum(x>0 for x in vals),"tied_first":sum(x==0 for x in vals),"below_some":sum(x<0 for x in vals)}
    csvs = {"SUMMARY.csv":summary, "PER_SEED.csv":allseeds, "COMPARISONS.csv":comp,
            "L21_COMPARISONS.csv":layers, "WIN_COUNTS.csv":wins, "CHECKPOINTS.csv":selected, "SCORE_STREAMS.csv":streams}
    for file, rows in csvs.items():
        csv_file(file, rows)
    save(ROOT/"STATISTICS_AUDIT.json", {"status":"PASS","calculation":"equal mean of independent seed metrics in percent",
        "model_cells":9,"ref_raw_cells_by_seed":len(refs["seed_rows"]),"native_best_pair_auc_check_streams":27,
        "strict_highest_vs_all_three":combined,"three_selected_seeds":[42,123,456],
        "opposite_label_tied_pairs_across_formal_streams":sum(r["opposite_label_tied_pairs"] for r in allseeds),
        "latency":"no benchmarking requested"})
    if not (ROOT/"SEALED_RUN.log").exists():
        shutil.copyfile(ROOT/"RUN.log", ROOT/"SEALED_RUN.log")
    files = [ROOT / f for f in list(csvs) + ["PREFLIGHT.json","PROTOCOL.json","RUNTIME_LOCK.json","TRAINING_LOCK.json",
                "SCORE_BATCH_LOCK.json","SCORE_BATCH_AUDIT.json","REFERENCE_AUDIT.json","STATISTICS_AUDIT.json","PREFLIGHT.log",
                "SEALED_RUN.log","REFERENCES.log","preflight.py","engine.py","pipeline.sh","measures.py","references.py",
                "batch_audit.py","finalize.py","paper_pack.py"]]
    for r in train["cells"]:
        files.extend([ROOT/r["file"], Path(r["history"]), Path(r["native_result"]), ROOT/"selected"/r["model"]/r["domain"]/(str(r["seed"])+".json")])
    for r in streams:
        path=ROOT/r["file"]
        files.extend([path, Path(str(path)+".manifest.json")])
    files.extend((ROOT/"packing").rglob("*.json"))
    write_report(gate,selected,allseeds,summary,comp,layers,wins,combined,streams,list(csvs))
    report = ROOT/"TAI_SWIFT_L28_PACK.md"
    files.append(report)
    relative = sorted({str(p.relative_to(ROOT)) for p in files})
    lines = {p:sha(ROOT/p) for p in relative}
    manifest = ROOT/"SHA256SUMS.txt"
    manifest.write_text("".join(f"{h}  {p}\n" for p,h in lines.items()))
    check(all(sha(ROOT/p) == h for p,h in lines.items()),"re-read full export")
    package = ROOT / "TAI_SWIFT_L28_ARTIFACTS.zip"
    temp = package.with_suffix(".tmp")
    with zipfile.ZipFile(temp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p in relative + ["SHA256SUMS.txt"]:
            z.write(ROOT/p,p)
    with zipfile.ZipFile(temp) as z:
        import hashlib
        check(z.testzip() is None and all(hashlib.sha256(z.read(p)).hexdigest()==h for p,h in lines.items()),"zip unpack and SHA")
    os.replace(temp,package)
    completed = {"status":"PASS","heads":18,"streams":27,"target_cells":9,"historical_r9_groups":118250,
                 "candidate_scores":sum(r["candidate_rows"] for r in streams),"reference_seed_cells":len(refs["seed_rows"]),
                 "manifest_sha256":sha(manifest),"report_sha256":sha(report),"export_entries":len(lines),
                 "archive_sha256":sha(package),"archive_bytes":package.stat().st_size,
                 "local_time":datetime.now(ZoneInfo("Asia/Taipei")).isoformat(timespec="seconds")}
    save(ROOT/"COMPLETE.json",completed)
    print("TAI_SWIFT_L28_COMPLETE", json.dumps(completed, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    run()
