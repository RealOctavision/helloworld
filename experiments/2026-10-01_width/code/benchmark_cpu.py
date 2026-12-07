import sys, json, time, resource, platform
from pathlib import Path
import numpy as np
import torch
import runner
work = Path(sys.argv[1]); name = sys.argv[2]
runner.legacy.CLASSES = json.loads((work / 'data_manifest.json').read_text())['classes']
out = work / 'runs/seed42_n200' / name
config = json.loads((out / 'config.json').read_text())
with np.load(work / 'validation.npz', allow_pickle=False) as data:
    x = torch.from_numpy(runner.clip(data['X'][:64]))
torch.set_num_threads(1)
if config['model'] == 'M0':
    import lightgbm as lgb
    model = lgb.Booster(model_file=str(out / 'best.txt'))
    def forward(one):
        return model.predict(runner.statistics(one.numpy())[0], num_threads=1)
    parameter_count = None
else:
    model = runner.model_for(config).eval()
    model.load_state_dict(torch.load(out / 'best.pt', weights_only=True, map_location='cpu'), strict=True)
    forward = model
    parameter_count = sum(p.numel() for p in model.parameters())
with torch.inference_mode():
    for i in range(100):
        forward(x[i % 64:i % 64 + 1])
    times = []
    for i in range(500):
        one = x[i % 64:i % 64 + 1]
        start = time.perf_counter_ns(); forward(one)
        times.append((time.perf_counter_ns() - start) / 1e6)
record = dict(name=name, batch=1, threads=1, precision='FP32', p50_ms=float(np.percentile(times,50)), p95_ms=float(np.percentile(times,95)), parameters=parameter_count, peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024, platform=platform.platform(), note='Fresh CPU process. Includes internal encoding or M0 statistics; excludes common clipping and packet observation.')
(out / 'cpu_benchmark.json').write_text(json.dumps(record, indent=2))
print(json.dumps(record), flush=True)
