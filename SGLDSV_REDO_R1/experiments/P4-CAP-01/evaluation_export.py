"""Adapter for a metric array named 'n'; only the member-name collision is changed."""
import evaluate
from common import path,np
def named_arrays(destination,/,**arrays):
    out=path(destination);tmp=out.with_suffix('.partial.npz')
    np.savez_compressed(tmp,**arrays);tmp.replace(out);return out
if __name__=='__main__':
    evaluate.pack=named_arrays
    evaluate.main()
