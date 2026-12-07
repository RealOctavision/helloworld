"""Build the 3-seed wide-head ensemble cache: z = mean of the three wide-head whole-flow scores (seeds 815/816/817).
python ens_build.py  -> seeds/ens3/cache/SET/{z.npy, done} plus symlinks to y/ix/day; then run_seed.sh ens3 - 2048 skips scoring."""
import os
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent
SRC = [H / 'cache', H / 'seeds/w816/cache', H / 'seeds/w817/cache']
OUT = H / 'seeds/ens3/cache'
for n in ['valid', 'spare', 'blind', 'trainplus', 'train', 'test']:
    d = OUT / n; d.mkdir(parents=True, exist_ok=True)
    for f in os.listdir(SRC[0] / n):
        if f != 'z.npy' and f != 'done' and not (d / f).exists(): (d / f).symlink_to((SRC[0] / n / f).resolve())
    zs = [np.load(s / n / 'z.npy', mmap_mode='r') for s in SRC]
    assert len({z.shape for z in zs}) == 1
    out = np.lib.format.open_memmap(d / 'z.npy', 'w+', 'f4', zs[0].shape)
    for lo in range(0, len(out), 200000):
        out[lo:lo + 200000] = (sum(np.asarray(z[lo:lo + 200000], 'f8') for z in zs) / 3).astype('f4')
    out.flush(); (d / 'done').touch(); print(n, out.shape, flush=True)
