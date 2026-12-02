"""Re-run numerical audit, redirecting only output files; never changes the archive."""
import tempfile
from pathlib import Path
import audit_f
import common_f
from common_f import check

if __name__=="__main__":
    folder=Path(tempfile.mkdtemp(prefix="p4-fdr-audit-"))
    def out(name):
        f=(folder/name).resolve();check(f.is_relative_to(folder),"audit output")
        f.parent.mkdir(parents=True,exist_ok=True);return f
    common_f.out=out
    audit_f.main()
    print(folder)
