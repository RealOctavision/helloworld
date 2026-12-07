"""Describe paired X/Y/Z changes from saved readout only; no model execution."""
from pathlib import Path
from collections import Counter
import hashlib
import json

HERE = Path(__file__).resolve().parent
readout = HERE / 'readout.json'
data = json.loads(readout.read_text())
known_changes, outside_changes, prior_losses = [], [], []
counts = Counter()

def correct(row, arm):
    model = row['models'][arm]
    return row['y'] >= 0 and model['argmax_index'] == row['y']

def correct_accept(row, arm):
    return correct(row, arm) and row['models'][arm]['accepted']

for seed, result in data['seeds'].items():
    for cohort in ['202505', 'QUIC22_Week47']:
        for row in result['cohorts'][cohort]['rows']:
            models = {arm: row['models'][arm] for arm in ['X', 'Y', 'Z']}
            record = dict(seed=int(seed), cohort=cohort,
                          **{k: v for k, v in row.items() if k != 'models'},
                          models=models, operating_point=result['operating_point'])
            if row['y'] >= 0:
                counts['known_repeated_seed_rows'] += 1
                ca = {arm: correct_accept(row, arm) for arm in models}
                for arm in models:
                    counts[arm + '_correct_accepts'] += int(ca[arm])
                    counts[arm + '_raw_correct'] += int(correct(row, arm))
                if ca['X'] and not ca['Y']:
                    prior_losses.append(dict(record, recovered_by_Z=ca['Z']))
                    counts['previous_X_to_Y_CA_losses'] += 1
                    counts['previous_X_to_Y_CA_losses_recovered_by_Z'] += int(ca['Z'])
                if ca['Y'] != ca['Z']:
                    gained = ca['Z']
                    event = 'gain' if gained else 'loss'
                    other = 'Y' if gained else 'Z'
                    mechanism = ('correct_argmax_rejection' if correct(row, other)
                                 else 'wrong_argmax')
                    counts[event + '_' + mechanism] += 1
                    known_changes.append(dict(record, event=event, mechanism=mechanism))
            else:
                counts['outside_repeated_seed_rows'] += 1
                before, after = models['Y']['accepted'], models['Z']['accepted']
                counts['Y_outside_accepts'] += int(before)
                counts['Z_outside_accepts'] += int(after)
                if before != after:
                    event = 'new_wrong_accept' if after else 'new_rejection'
                    counts[event] += 1
                    outside_changes.append(dict(record, event=event))

assert counts['known_repeated_seed_rows'] == counts['outside_repeated_seed_rows'] == 1536
assert counts['Z_correct_accepts'] - counts['Y_correct_accepts'] == sum(
    1 if row['event'] == 'gain' else -1 for row in known_changes)
assert counts['Z_outside_accepts'] - counts['Y_outside_accepts'] == sum(
    1 if row['event'] == 'new_wrong_accept' else -1 for row in outside_changes)
output = dict(status='saved_prediction_attribution_complete',
              source_readout_sha256=hashlib.sha256(readout.read_bytes()).hexdigest(),
              script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              new_fits=0, new_model_forwards=0, new_calibrations=0,
              counts=dict(counts), known_changes=known_changes,
              outside_changes=outside_changes, previous_X_to_Y_CA_losses=prior_losses,
              interpretation='Paired descriptions on repeatedly used development inputs; not independent causal or deployment evidence.')
(HERE / 'paired_change_attribution.json').write_text(
    json.dumps(output, indent=2, ensure_ascii=False) + '\n')
print(json.dumps(output['counts'], ensure_ascii=False, indent=2))
