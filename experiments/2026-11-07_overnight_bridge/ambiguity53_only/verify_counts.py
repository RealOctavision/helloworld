"""Independently regenerate collision counts by grouping full Python byte strings and labels."""
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
import numpy as np
from measure import HERE, D, ROOT, CASES, TAX, H, sha


def verify():
    rows = list(csv.DictReader((HERE/'accuracy_bounds.csv').open()))
    checked = 0
    full_conflicts = []
    for month, source in [('April', D/'unseen_april/s_202504.npz'),
                          ('May', ROOT/'side_experiments/2026-11-06_specificity53/unused_may/s_202505.npz')]:
        with np.load(source) as z:
            x, y, w = (z[k] for k in ('X', 'y', 'weight'))
        for length, channels in CASES:
            ch = 'interval_direction_size' if len(channels)==3 else 'direction_size'
            by_input = defaultdict(Counter)
            by_pair = Counter()
            for i, sample in enumerate(x):
                key = sample[list(channels), :length].tobytes()
                label = int(y[i])
                by_input[key][label] += 1
                by_pair[key,label] += float(w[i])
            collisions = {k:v for k,v in by_input.items() if len(v)>1}
            error_mass = 0.
            observed_rows = 0
            checks = next(r for r in rows if r['scope']=='all53' and r['month']==month and r['channels']==ch and int(r['packets'])==length)
            for key, labels in collisions.items():
                mass = [by_pair[key,c] for c in labels]
                error_mass += sum(mass) - max(mass)
                observed_rows += labels.total()
                if length==30 and len(channels)==3:
                    full_conflicts.append(dict(month=month, labels={TAX[c]: n for c,n in labels.items()}))
            assert int(checks['cross_label_groups']) == len(collisions)
            assert int(checks['cross_label_rows']) == observed_rows
            assert math.isclose(float(checks['minimum_error_mass']), error_mass, abs_tol=1e-5)
            checked += 1
            del collisions, by_input, by_pair
    receipt = dict(checks=checked, all_53_prefix_cells_agree=True, full_input_cross_label_composition=full_conflicts,
                   code=sha(__file__), primary=sha(HERE/'receipt.json'))
    (HERE/'independent_counts.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n')
    print(checked, full_conflicts)


if __name__ == '__main__':
    verify()
