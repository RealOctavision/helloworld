"""One-shot attribution from immutable prediction caches; no models or tuning."""
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sources = {}


def pin(path):
    path = ROOT/path
    sources[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return path


def read(path):
    return json.loads(pin(path).read_text())


def distribution(values):
    return dict(n=len(values), min=float(min(values)), median=float(np.median(values)),
                mean=float(np.mean(values)), max=float(max(values))) if values else dict(n=0)


def main():
    base = str(HERE.relative_to(ROOT))
    result = read(base+'/readout.json')
    assert sources[base+'/readout.json'] == 'd916f92f6eebc4eef08db0d3c591feedb2f7d3dc99817dff22461323b5e6a6d9'
    protocol = read('experiments/2026-10-03_input_contract/frozen_protocol.json')
    classes = protocol['class_order']; output = {}; all_rows = []; ig_rows = []
    for seed, sd in result['seeds'].items():
        policy = sd['operating_point']; gate = policy['accept_threshold']; output[seed] = {}
        cachedir = f'experiments/2026-10-01_autoloop/current_runtime_results/deadline500_entropy_control/seed{seed}'
        receipt = read(cachedir+'/summary.json')
        assert receipt['checkpoint_sha256'] == protocol['seeds'][seed]['models']['original']['checkpoint_sha256']
        assert receipt['calibration']['temperature'] == policy['temperature']
        assert receipt['calibration']['thresholds']['entropy'] == gate
        for cohort in ['202505','QUIC22_Week47']:
            with np.load(pin(cachedir+f'/{cohort}_predictions.npz'), allow_pickle=False) as z:
                ids, labels, pred, score = (z[k] for k in ['id','y','pred','entropy'])
            assert len(np.unique(ids)) == len(ids)
            lookup = {str(v): i for i,v in enumerate(ids)}
            rows = []
            for row in sd['cohorts'][cohort]['rows']:
                index = lookup[row['id'].split('/')[-1]]; assert int(labels[index]) == row['y']
                if row['y'] >= 0: continue
                models = {a: dict(row['models'][a], score_minus_fixed_threshold=row['models'][a]['entropy_score']-gate)
                          for a in ['B','L','S','U']}
                accepted = bool(score[index] >= gate)
                models['A'] = dict(argmax_index=int(pred[index]), argmax=classes[int(pred[index])],
                    entropy_score=float(score[index]), accepted=accepted,
                    prediction_index=int(pred[index]) if accepted else -1,
                    prediction=classes[int(pred[index])] if accepted else 'REJECT',
                    score_minus_fixed_threshold=float(score[index]-gate))
                rows.append(dict(seed=int(seed), cohort=cohort, id=row['id'], y=row['y'], models=models))
            assert len(rows) == 256
            def select(before, after):
                return [r for r in rows if not r['models'][before]['accepted'] and r['models'][after]['accepted']]
            groups = dict(B_rejected_U_accepted=select('B','U'), A_rejected_U_accepted=select('A','U'),
                S_to_U_added=select('S','U'), S_to_U_removed=select('U','S'),
                B_rejected_A_accepted=select('B','A'), A_rejected_B_accepted=select('A','B'),
                U_rejected_B_accepted=select('U','B'), U_rejected_A_accepted=select('U','A'))
            detail = {}
            for name, selected in groups.items():
                detail[name] = dict(count=len(selected),
                    U_argmax_classes=dict(Counter(r['models']['U']['argmax'] for r in selected)),
                    score_minus_fixed_threshold={a: distribution([r['models'][a]['score_minus_fixed_threshold'] for r in selected])
                        for a in ['A','B','L','S','U']}, rows=selected)
            counts = {a: sum(r['models'][a]['accepted'] for r in rows) for a in ['A','B','L','S','U']}
            output[seed][cohort] = dict(outside_n=256, fixed_policy=policy, accepts=counts,
                net_U_minus_B=counts['U']-counts['B'], net_U_minus_S=counts['U']-counts['S'],
                net_A_minus_B=counts['A']-counts['B'],
                B_relative_guard_failed_before_U=counts['S'] > counts['B'],
                B_relative_guard_failed_after_U=counts['U'] > counts['B'],
                U_surplus_over_B_already_A_accepted=sum(r['models']['A']['accepted'] for r in groups['B_rejected_U_accepted']),
                accepted_argmax_classes={a: dict(Counter(r['models'][a]['argmax'] for r in rows if r['models'][a]['accepted']))
                    for a in ['A','B','L','S','U']}, paired_disagreements=detail,
                A_cache_join=dict(id_and_label_exact=True, checkpoint_and_policy_exact=True,
                    cache=str(Path(cachedir)/f'{cohort}_predictions.npz'), new_model_forwards=0))
            all_rows.extend(rows)
        for row in sd['cohorts']['O_cloud']['rows']:
            if row['service'] == 'instagram':
                ig_rows.append(dict(seed=int(seed), id=row['id'], y=row['y'],
                    models={a: row['models'][a] for a in ['L','S','U']}))
    ig_wrong = [r for r in ig_rows if r['models']['S']['accepted'] and r['models']['S']['argmax_index'] != r['y']]
    fixed = [r for r in ig_wrong if r['models']['U']['prediction_index'] == r['y']]
    residual = [r for r in ig_wrong if r['models']['U']['prediction_index'] != r['y']]
    total = {a: sum(r['models'][a]['accepted'] for r in all_rows) for a in ['A','B','L','S','U']}
    surplus = [r for r in all_rows if not r['models']['B']['accepted'] and r['models']['U']['accepted']]
    a_surplus = [r for r in all_rows if not r['models']['B']['accepted'] and r['models']['A']['accepted']]
    b_surplus = [r for r in all_rows if r['models']['B']['accepted'] and not r['models']['A']['accepted']]
    pin(__file__)
    out = dict(status='cached_U_source_outside_attribution_complete', completed_utc=datetime.now(timezone.utc).isoformat(),
        new_model_forwards=0, new_fits=0, new_calibrations=0, new_captures=0, gate_tuning=False,
        policy_adopted=False, final_test_opened=False,
        denominator_note='1536 seed-row predictions: two fixed outside pools of256 evaluated across3seeds; seeds do not add independent connections.',
        aggregate=dict(outside_n=len(all_rows), accepts=total, net_U_minus_S=total['U']-total['S'],
            net_A_minus_B=total['A']-total['B'], B_rejected_A_accepted=len(a_surplus), A_rejected_B_accepted=len(b_surplus),
            B_rejected_U_accepted=len(surplus), U_surplus_over_B_already_A_accepted=sum(r['models']['A']['accepted'] for r in surplus),
            U_surplus_argmax_classes=dict(Counter(r['models']['U']['argmax'] for r in surplus)),
            U_surplus_score_minus_threshold=distribution([r['models']['U']['score_minus_fixed_threshold'] for r in surplus])),
        per_seed=output,
        O_instagram=dict(seed_row_n=len(ig_rows), S_wrong_accepted=len(ig_wrong), recovered_correct_accept=len(fixed),
            residual_wrong_or_rejected=len(residual), recovered_rows=fixed, residual_rows=residual,
            unique_S_wrong_sessions=len({r['id'] for r in ig_wrong})),
        interpretation=[
            'Net counts distinguish inherited S/B failures from U additions; paired transitions reveal changes hidden by equal totals.',
            'A is the source-known KL target, but current training has no outside A anchor. These cached outside predictions assess a possible target, not an existing outside regularizer.',
            'A outside overacceptance relative to B would make copying A outside outputs an insufficient preservation guarantee; any future objective needs an explicit reference and unchanged B-relative guards.',
            'Positive score-minus-threshold describes the fixed operating point. This analysis neither chooses a threshold nor establishes a causal mechanism.',
            'Matched Instagram support recovery and remaining source outside failures are separate findings; cached source outside confidence preservation is the next objective to investigate before further native support expansion. No hyperparameters or training objective selected here.'
        ], sources_sha256=sources)
    path = HERE/'source_outside_attribution.json'; path.write_text(json.dumps(out,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps(dict(path=str(path.relative_to(ROOT)), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        aggregate=out['aggregate'], O_instagram={k:v for k,v in out['O_instagram'].items() if not k.endswith('rows')},
        cells={seed:{cohort:dict(accepts=v['accepts'],
            S_to_U_added=v['paired_disagreements']['S_to_U_added']['count'],
            S_to_U_removed=v['paired_disagreements']['S_to_U_removed']['count'],
            B_rejected_U_accepted=v['paired_disagreements']['B_rejected_U_accepted']['count'],
            A_rejected_U_accepted=v['paired_disagreements']['A_rejected_U_accepted']['count'])
            for cohort,v in cells.items()} for seed,cells in output.items()}),indent=2))


if __name__ == '__main__':
    main()
