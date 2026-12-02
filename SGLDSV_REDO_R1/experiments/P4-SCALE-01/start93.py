from base85 import *
import subprocess
while not (R/'SCAN_DONE.json').exists():
    if any('Traceback' in f.read_text()[-1600:] for f in R.glob('scan-*.log')):raise RuntimeError('scan requires repair')
    time.sleep(4)
subprocess.run([sys.executable,'-Bu',str(R/'train93.py')],check=True)
