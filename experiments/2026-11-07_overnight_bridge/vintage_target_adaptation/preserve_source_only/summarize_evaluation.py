"""Combine complete seed reports without using their results to choose a model."""
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
PANELS = ('W47', '202504', '202505')
SEEDS = ('301','302')
SUBSETS = ('strict','strict_no_replay')
CANDIDATES = ('block_ce','midpoint','replay')
ARMS = ('raw_student', *CANDIDATES, 'raw_teacher','residual_teacher')
CRITERIA = (('W47','uniform',5.0), ('202504','natural',-.5), ('202504','uniform',-.5),
            ('202505','natural',-.5), ('202505','uniform',-.5))


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def write(name, rows):
    p = HERE / name
    with p.with_suffix('.tmp').open('w') as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    p.with_suffix('.tmp').replace(p)
    return p


def read(file):
    with (HERE/file).open() as f:
        return list(csv.DictReader(f))


def run():
    data, effects, services = {}, {}, {}
    receipts = {}
    for seed in SEEDS:
        receipt = HERE / f'evaluation_s{seed}.json'
        r = json.loads(receipt.read_text()); receipts[receipt.name] = sha(receipt)
        assert r['models'] == sha(HERE / 'models_lock.json') and r['program'] == sha(HERE / 'evaluate.py')
        for name, expected in r['outputs'].items():
            assert sha(HERE/name) == expected
        for panel in PANELS:
            for row in read(f'scores_{panel}_s{seed}.csv'):
                data[row['subset'],panel,seed,row['arm']] = row
            for row in read(f'effects_{panel}_s{seed}.csv'):
                effects[row['subset'],panel,seed,row['arm'],row['reference'],row['metric']] = row
            for row in read(f'services_{panel}_s{seed}.csv'):
                services[row['subset'],panel,seed,row['arm'],row['service']] = row
    goals, mean_scores, differences = [], [], []
    for subset in SUBSETS:
        for arm in CANDIDATES:
            for seed in SEEDS:
                out = dict(subset=subset, arm=arm, seed=seed)
                meets, interval = [], []
                for panel,metric,threshold in CRITERIA:
                    e = effects[subset,panel,seed,arm,'raw_student',metric]
                    d, lo = map(float,(e['delta_pp'],e['day_lo']))
                    ok = d >= threshold
                    column = f'{panel}_{metric}'
                    out[column + '_delta_pp'] = d
                    out[column + '_lower_percentile_pp'] = lo
                    out[column + '_point_pass'] = int(ok)
                    meets.append(ok); interval.append(lo >= threshold)
                out['point_joint_pass'] = int(all(meets))
                out['every_marginal_95pct_lower_bound_meets_individually'] = int(all(interval))
                goals.append(out)
        for panel in PANELS:
            for arm in ARMS:
                rows = [data[subset,panel,seed,arm] for seed in SEEDS]
                means = {m:mean(float(r[m]) for r in rows) for m in ('natural','uniform','accuracy')}
                out = dict(subset=subset,panel=panel,arm=arm,**means)
                for seed,r in zip(SEEDS,rows):
                    out['n_s'+seed] = int(r['n'])
                    for m in means: out[m+'_s'+seed] = float(r[m])
                mean_scores.append(out)
            classes = sorted(k[-1] for k in services if k[:4]==(subset,panel,'301','raw_student'))
            assert len(classes)==20
            for arm in CANDIDATES:
                for ref in ('raw_student','block_ce'):
                    if arm==ref: continue
                    for service in classes:
                        for m in ('natural','uniform'):
                            delta = [float(services[subset,panel,s,arm,service][m]) - float(services[subset,panel,s,ref,service][m]) for s in SEEDS]
                            differences.append(dict(subset=subset,panel=panel,arm=arm,reference=ref,service=service,
                                                    metric=m,mean_pp=mean(delta),s301_pp=delta[0],s302_pp=delta[1]))
    outputs=[write('goal_check.csv',goals),write('scores_two_seeds.csv',mean_scores),write('service_deltas.csv',differences)]
    final=dict(program=sha(Path(__file__)),receipts=receipts,outputs={p.name:sha(p) for p in outputs},
               point_rule='All five criteria must hold for each seed; no rounding. Mean is descriptive only.',
               date_intervals='Paired daily percentile intervals are marginal, not a simultaneous test of five criteria.',
               W47_natural='Ordinary Macro-F1 on the historical stratified sample; original population prevalence is unknown.')
    (HERE/'evaluation_summary.json').write_text(json.dumps(final,indent=2)+'\n')

if __name__=='__main__': run()
