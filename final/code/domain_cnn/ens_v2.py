"""Mean-z ensemble cache over several score folders (score_v2.py outputs or the widehead caches).
usage: python ens_v2.py OUT DIR [DIR ...]   -> OUT/<set>/z.npy (+ y/ix/day/X/s symlinks from the first DIR) for the six reranker sets and fresh11k."""
import os, sys, numpy as np
from pathlib import Path
out = Path(sys.argv[1]); srcs = [Path(d).resolve() for d in sys.argv[2:]]
for n in ['valid', 'spare', 'blind', 'trainplus', 'train', 'test', 'fresh11k']:
    d = out / n; d.mkdir(parents=True, exist_ok=True)
    for f in os.listdir(srcs[0] / n):
        if f not in ('z.npy', 'done') and not (d / f).exists(): (d / f).symlink_to((srcs[0] / n / f).resolve())
    zs = [np.load(s / n / 'z.npy', mmap_mode='r') for s in srcs]; assert len({z.shape for z in zs}) == 1, n
    o = np.lib.format.open_memmap(d / 'z.npy', 'w+', 'f4', zs[0].shape)
    for lo in range(0, len(o), 200000): o[lo:lo + 200000] = (sum(np.asarray(z[lo:lo + 200000], 'f8') for z in zs) / len(zs)).astype('f4')
    o.flush(); (d / 'done').touch(); print(n, o.shape, flush=True)
