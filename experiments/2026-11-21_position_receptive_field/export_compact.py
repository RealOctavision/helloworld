"""Export the exact training/evaluation slices used by train.py into one compressed file for Colab.
Time channel is zeroed (the model ignores it), values fit int16."""
import sys, numpy as np
from train import load_data
cap = int(sys.argv[1]); test = len(sys.argv) > 2
d = load_data(cap, test)
out = {}
for k, v in d.items():
    if k.endswith('_x'):
        v = v.copy(); v[:, 0] = 0; assert np.abs(v).max() <= 1500 and np.all(v == np.round(v)); out[k] = v.astype('i2')
    elif k.endswith('_y'): out[k] = v.astype('i2')
    elif k == 'train_id': out[k] = v.astype('i8')
    elif k == 'prior': out[k] = v
np.savez_compressed(f'compact/data_cap{cap}.npz', **out)
print({k: v.shape for k, v in out.items()})
