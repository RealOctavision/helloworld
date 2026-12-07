"""E4: alarm thresholds fixed from the past only, then applied to the future.
Calibration: online alarm scores (online_series.json; daily max TVD over channels rmin/first/srv10) from the first
available day up to 2024-12-31. Threshold per operator = 99th percentile of that operator's calibration scores;
also a pooled threshold (99th percentile over all operators' calibration scores).
Test: 2025-01-01 .. end of data, same alarm rule as online_alarm.py (28-day silence after an alarm).
Note: the events in the data were already seen before this rule was written; the rule itself is not tuned on 2025.
Usage: python e4_pre_registered.py
"""
import json
from pathlib import Path
import numpy as np

H = Path(__file__).resolve().parent
S = json.load(open(H / 'online_series.json'))
days = np.array(S['days']); cal = days <= 20241231; test = days >= 20250101
NAMES = {'15169': 'Google', '32934': 'Meta', '13335': 'Cloudflare', '20940': 'Akamai', '396982': 'Google Cloud',
         '54113': 'Fastly', '8075': 'Microsoft'}
score = {op: np.nanmax(np.array([[np.nan if v is None else v for v in s] for s in ch.values()], float), 0)
         for op, ch in S['series'].items()}
for v in score.values(): v[np.isnan(v)] = -1  # days without a score never alarm


def alarms(op, thr):
    out, quiet = [], -1
    for j in np.flatnonzero(test):
        if j > quiet and score[op][j] >= thr: out.append((int(days[j]), round(float(score[op][j]), 3))); quiet = j + 28
    return out


pooled = float(np.percentile(np.concatenate([s[cal & (s >= 0)] for s in score.values()]), 99))
res = {'pooled_p99': round(pooled, 4), 'operators': {}}
for op, s in score.items():
    c = s[cal & (s >= 0)]; thr = float(np.percentile(c, 99))
    res['operators'][NAMES.get(op, op)] = {'calib_days': int(len(c)), 'calib_max': round(float(c.max()), 3), 'p99': round(thr, 4),
                                          'alarms_per_op_threshold': alarms(op, thr), 'alarms_pooled_threshold': alarms(op, pooled)}
tot = lambda k: sum(len(v[k]) for v in res['operators'].values())
res['n_alarms'] = {'per_op': tot('alarms_per_op_threshold'), 'pooled': tot('alarms_pooled_threshold')}
print('pooled p99', res['pooled_p99'], res['n_alarms'])
for n, v in res['operators'].items():
    print(f"{n:13s} calib n={v['calib_days']} max={v['calib_max']} p99={v['p99']}\n   per-op {v['alarms_per_op_threshold']}\n   pooled {v['alarms_pooled_threshold']}")
json.dump(res, open(H / 'e4_pre_registered.json', 'w'), indent=1)
