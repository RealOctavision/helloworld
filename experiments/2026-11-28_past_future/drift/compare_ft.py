"""RQ4 fine-tune summary: XS Mar-May test split Macro-F1 of code/ft_<run>_<pool>_k<k>/test.json vs the frozen runs.
Output: result_ft.json"""
import json
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; Cd = H.parent / 'code'
frozen = {r: json.loads((Cd / r / 'test.json').read_text())['overall']['macro_f1'] * 100 for r in [f'p{a}{s}' for a in 'wgr' for s in (815, 816, 817)]}
rows = {}
for f in sorted(Cd.glob('ft_*/test.json')):
    _, run, pool, k = f.parent.name.split('_'); rows.setdefault((pool, int(k[1:])), {})[run] = json.loads(f.read_text())['overall']['macro_f1'] * 100
out = dict(frozen=frozen, finetune={})
print('frozen', {k: round(v, 2) for k, v in frozen.items()})
for (pool, k), v in sorted(rows.items()):
    arms = {a: {r: x for r, x in v.items() if r.startswith('p' + a)} for a in 'wgr'}
    seeds = sorted({r[2:] for r in v})
    pair = [v[f'pg{s}'] - v[f'pw{s}'] for s in seeds if f'pg{s}' in v and f'pw{s}' in v]
    pr = [v[f'pg{s}'] - v[f'pr{s}'] for s in seeds if f'pg{s}' in v and f'pr{s}' in v]
    gain_w = [v[f'pw{s}'] - frozen[f'pw{s}'] for s in seeds if f'pw{s}' in v]
    rec = dict(runs=v, mean={a: float(np.mean(list(x.values()))) for a, x in arms.items() if x}, domain_minus_wide=pair, domain_minus_random=pr, wide_gain_over_frozen=gain_w)
    out['finetune'][f'{pool}_k{k}'] = rec
    print(pool, k, {a: round(m, 2) for a, m in rec['mean'].items()}, 'dom-wide', np.round(pair, 2).tolist(), 'dom-rand', np.round(pr, 2).tolist(), 'wide vs frozen', np.round(gain_w, 2).tolist())
(H / 'result_ft.json').write_text(json.dumps(out, indent=1) + '\n')
