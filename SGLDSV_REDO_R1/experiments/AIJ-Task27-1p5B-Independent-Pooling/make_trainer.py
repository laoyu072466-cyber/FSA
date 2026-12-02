from pathlib import Path

HERE=Path(__file__).resolve().parent
src=(HERE/"task24_train.py").read_text()
if src.count("3584") != 5:
    raise RuntimeError("unexpected Task24 input-width declarations")
src=src.replace("3584","1536")
patches=(
    ('    costs_file=loc/"costs.json"\n    head=Head(arm).to(DEVICE)',
     '    costs_file=loc/"costs.json"\n    torch.cuda.reset_peak_memory_stats()\n    head=Head(arm).to(DEVICE)'),
    ('                      "checkpoint_sha256":sha(f),"scores_sha256":sha(z)})',
     '                      "checkpoint_sha256":sha(f),"scores_sha256":sha(z),\n'
     '                      "peak_gpu_bytes":torch.cuda.max_memory_allocated()})'),
    ('"TASK24_HEAD_FIRST_STEP"','"TASK27_HEAD_FIRST_STEP"'),
    ('"TASK24_HEAD_EPOCH"','"TASK27_HEAD_EPOCH"'),
    ('"TASK24_HEAD_PASS"','"TASK27_HEAD_PASS"'),
)
for old,new in patches:
    if src.count(old)!=1:
        raise RuntimeError("unexpected trainer instrumentation location")
    src=src.replace(old,new,1)
out=HERE/"trainer_1p5b.py"
compile(src,str(out),"exec")
if out.exists():
    if out.read_text()!=src:
        raise RuntimeError("frozen 1.5B trainer differs from the generated source")
else:
    with out.open("x") as f:
        f.write(src)
