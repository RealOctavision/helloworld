import importlib.util
import json
from pathlib import Path
import numpy as np

root=Path('/content/capstone_cnn_label_curve_20261114/curve')
spec=importlib.util.spec_from_file_location('curve_diagnostic',root/'run.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
p=json.loads((root/'protocol.json').read_text())
for seed in [701,702]:
    for b in [200,1000,2000]:
        actual=m.schedule_audit(b,seed);expected=p['schedules'][f'{b}_s{seed}']
        print(json.dumps(dict(seed=seed,budget=b,differences={k:dict(actual=v,expected=expected[k]) for k,v in actual.items() if v!=expected[k]})),flush=True)
np.save('/content/label_curve_lr_multipliers.npy',np.array([m.factor(i) for i in range(15650)],dtype='<f8'))
print('No fit folders:',not any((root.parent/'results').glob('n*_s*')),flush=True)
