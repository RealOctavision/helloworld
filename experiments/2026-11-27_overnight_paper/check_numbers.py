"""Assert that key numbers quoted in the paper draft and morning report match the result files (rounded)."""
import json
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; E = H.parent
rv = json.loads((H / 'review_summary.json').read_text()); reg = json.loads((H / 'regret.json').read_text())
feas = json.loads((E / '2026-11-27_share_estimation_feasibility/results.json').read_text())['accurate']['mean']
tail = json.loads((H / 'tail_index.json').read_text())
paper = (E.parent / 'reports/2026-11-28_paper_draft/paper.md').read_text()
report = (E.parent / 'reports/2026-11-28_paper_draft/아침보고_20261128.md').read_text()
def need(val, text_val, where=paper):
    assert f'{val:.2f}' == text_val, (val, text_val)
    assert text_val in where, text_val
for coh, P in [('fresh', {'TOP': '0.53', 'TEAM': '0.50', 'UNC': '0.24', 'CAL': '0.25'}), ('stale', {'TOP': '2.81', 'TEAM': '2.17', 'UNC': '2.37', 'CAL': '2.26'}),
               ('ext:tls', {'TOP': '1.87', 'TEAM': '1.78', 'UNC': '1.42', 'CAL': '1.46'}), ('ext:ucd', {'TOP': '15.98', 'TEAM': '10.27', 'UNC': '14.58', 'CAL': '10.19'})]:
    for p, v in P.items(): need(rv[coh]['500'][p], v); need(rv[coh]['500'][p], v, report)
for p, v in {'TOP': '2.26', 'TEAM': '2.11', 'UNC': '1.43', 'CAL': '1.05'}.items():
    need(max(r[p] for r in reg['500'].values()), v)
need(feas['500']['B8A_soft']['tv'], '1.33'); need(feas['500']['B8B_soft']['tv'], '0.83')
assert f"{feas['500']['B8A_soft']['cov_major']:.2f}" == '0.87'
h = np.median([r['hill_1pct'] for r in tail['fresh']]); assert f'{h:.2f}' == '0.93', h
print('all checked numbers match')
