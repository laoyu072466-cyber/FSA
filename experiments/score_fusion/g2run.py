from base85 import *
import subprocess
for stage,mark in [('eval85.py','EVALUATION_DONE.json'),('ind85.py','INDEPENDENT_REPLAY.json')]:
    if not (R/mark).exists():subprocess.run([sys.executable,'-Bu',str(R/stage)],check=True)
