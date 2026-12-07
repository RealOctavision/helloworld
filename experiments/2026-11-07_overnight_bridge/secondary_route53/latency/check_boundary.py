"""Explain any endpoint/cache routing differences on the measured development draws."""
from bench import HERE, SEEDS, read, select_inputs, top_margin, student_predictor, fusion
import csv
import json
import torch

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.backends.nnpack.set_flags(False)
ids, x, _, cache, _ = select_inputs()
rows = list(csv.DictReader((HERE/'paired_calls.csv').open()))
diff = [r for r in rows if r['routing_ref_match']=='0' or r['prediction_ref_match']=='0']
checks = []
cutoffs = read(HERE.parent/'cutoffs.json')['cutoffs']
for seed in SEEDS:
    relevant = [r for r in diff if r['seed']==str(seed)]
    if not relevant:
        continue
    student = student_predictor.make_predictor(seed, {'model':'student447'})
    teacher = fusion.make_predictor(seed)
    for r in relevant:
        idx = int(r['draw'])
        xx = {'X':x[idx:idx+1]}
        with torch.inference_mode():
            ss = student(xx)[0]
            tt = teacher(xx)[0]
        budget = r['arm'].removeprefix('route')
        threshold = cutoffs[str(seed)][budget]
        q0 = cache[seed]['student'][idx]
        v0, v1 = top_margin(q0), top_margin(ss)
        assert (v0 <= threshold) != (v1 <= threshold)
        checks.append(dict(seed=seed, draw=idx, arm=r['arm'], threshold=threshold,
                           cached_margin=v0, single_flow_margin=v1, delta=v1-v0,
                           reference_student=int(q0.argmax()), single_flow_student=int(ss.argmax()),
                           reference_teacher=int(cache[seed]['teacher'][idx].argmax()),
                           single_flow_teacher=int(tt.argmax())))
(HERE/'boundary_check.json').write_text(json.dumps(checks,indent=2)+'\n')
print(checks)
