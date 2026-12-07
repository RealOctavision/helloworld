"""CPU diagnostic of the saved seed42 teachers at smaller SIZE shifts."""
import hashlib
import json
from pathlib import Path
import platform
import time
import numpy as np
import torch
import generalization_lab as g
from run_size_augmentation import scale_flows

root = Path(__file__).resolve().parent
report = root/'scaled_size_interpolation'
report.mkdir(exist_ok=True)
study = root/'current_runtime_results/scaled_size_mixture/seed42'
summary = json.loads((study/'summary.json').read_text())
assert summary['status'] == 'stage_complete'
with np.load(root/'data/validation.npz',allow_pickle=False) as archive:
    val = dict(archive)
torch.set_num_threads(2)
variants = {f'size{factor:g}':np.full(len(val['X']),factor,dtype=np.float32)
            for factor in [.95,.98,.99,1,1.01,1.02,1.05]}
variants['flow_jitter5_new_rng'] = np.random.default_rng(20261003).uniform(.95,1.05,len(val['X'])).astype(np.float32)
plan = dict(seed=42,device='cpu',torch_version=torch.__version__,platform=platform.platform(),
    variants=list(variants),jitter_seed=20261003,checkpoint_sha256={r['role']:r['checkpoint_sha256'] for r in summary['rows']},
    source_sha256={Path(p).name:g.runner.legacy.digest(p) for p in [__file__,g.__file__,__import__('run_size_augmentation').__file__]},
    validation_sha256=g.runner.legacy.digest(root/'data/validation.npz'),
    limit='Adaptive seed42 diagnostic on previously observed February validation; synthetic in-range SIZE shifts, not an independent deployment test.')
if (report/'plan.json').exists():
    assert json.loads((report/'plan.json').read_text()) == plan
g.runner.atomic_json(report/'plan.json',plan)
rows = []
for row in summary['rows']:
    role = row['role']; work = study/role; out = work/f'runs/seed42_n5000/Scaled_SIZE_{role}'
    model,config,record = g.load_run(work,out,'cpu')
    assert record['checkpoint_sha256'] == row['checkpoint_sha256']
    with np.load(out/'february_predictions.npz',allow_pickle=False) as archive:
        saved = dict(archive)
    assert np.array_equal(saved['id'],val['id']) and np.array_equal(saved['y'],val['y'])
    for variant,factors in variants.items():
        started = time.perf_counter()
        perturbed = scale_flows(val['X'],factors)
        predictions = g.scores(model,perturbed,config,'cpu').argmax(1).numpy()
        anchor = {'size1':'baseline','size0.95':'size0.95','size1.05':'size1.05'}.get(variant)
        if anchor:
            assert np.array_equal(predictions,saved[anchor]), f'CPU/GPU prediction mismatch: {role}/{variant}'
        result = dict(role=role,variant=variant,metrics=g.runner.metrics(val['y'],predictions),
            seconds=time.perf_counter()-started,factors_sha256=hashlib.sha256(factors.tobytes()).hexdigest(),
            exact_gpu_anchor=bool(anchor))
        rows.append(result)
        g.runner.atomic_json(report/'progress.json',dict(status='running',rows=rows))
        print(role,variant,result['metrics']['macro_f1'],flush=True)
    assert g.runner.legacy.digest(out/'best.pt') == row['checkpoint_sha256']
    del model
assert len(rows) == 16
gains = {v:100*(next(r['metrics']['macro_f1'] for r in rows if (r['role'],r['variant']) == ('mix25',v))-
               next(r['metrics']['macro_f1'] for r in rows if (r['role'],r['variant']) == ('clean',v))) for v in variants}
g.runner.atomic_json(report/'summary.json',dict(status='stage_complete',plan=plan,rows=rows,gain_pp=gains))
print('SIZE_INTERPOLATION_COMPLETE',json.dumps(gains),flush=True)
