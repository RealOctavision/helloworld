"""One-time repair of NumPy2.5 scalar repr in initial generated NPY headers.

Only removes np.int64(...) wrappers in the fixed-length ASCII header. Array
payloads are untouched. prepare.py now converts source nrows to Python int.
"""
from pathlib import Path
import re,struct
import numpy as np
for p in (Path(__file__).resolve().parent/'data').glob('*.npy'):
    with p.open('r+b') as f:
        magic=f.read(8);assert magic==b'\x93NUMPY\x01\x00'
        n=struct.unpack('<H',f.read(2))[0];raw=f.read(n)
        fixed=re.sub(rb'np\.int64\((\d+)\)',rb'\1',raw)
        if fixed!=raw:
            fixed=fixed.rstrip()+b' '*(n-len(fixed.rstrip())-1)+b'\n'
            assert len(fixed)==n;f.seek(10);f.write(fixed)
    a=np.load(p,mmap_mode='r');print(p.name,a.shape,flush=True)
