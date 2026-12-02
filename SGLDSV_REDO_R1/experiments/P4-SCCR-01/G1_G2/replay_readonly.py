"""Run the sealed independent audit with fresh outputs outside the scientific archive."""
import argparse
import os
from pathlib import Path
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS","OPENBLAS_NUM_THREADS"):os.environ[k]="1"
os.environ["CUDA_VISIBLE_DEVICES"]="-1"
import trial
import audit

def main():
    ap=argparse.ArgumentParser();ap.add_argument("output",type=Path,help="new directory, outside the experiment")
    out=ap.parse_args().output.resolve()
    if out.is_relative_to(trial.G0) or out.exists():ap.error("specify a new output directory outside the project")
    out.mkdir(parents=True)
    def external(n):
        f=(out/n).resolve()
        if not f.is_relative_to(out):raise ValueError("output path")
        f.parent.mkdir(parents=True,exist_ok=True);return f
    trial.path=external
    audit.run()
    print(out/"INDEPENDENT_REPLAY.json")
if __name__=="__main__":main()
