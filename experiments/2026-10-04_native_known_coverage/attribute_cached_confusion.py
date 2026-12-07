"""Posthoc S attribution from saved logits only; no models, fitting, or policy changes."""
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
SOURCES = {}


def record(path, expected=None):
    path = ROOT / path
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if expected is not None:
        assert digest == expected, str(path)
    SOURCES[str(path.relative_to(ROOT))] = digest
    return path


def read(path, expected=None):
    return json.loads(record(path, expected).read_text())


def arrays(path, expected=None):
    with np.load(record(path, expected), allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def counts(rows, arm):
    known = [r for r in rows if r['y'] >= 0]
    outside = [r for r in rows if r['y'] < 0]
    return dict(known_n=len(known), outside_n=len(outside),
        raw_correct=sum(r['models'][arm]['argmax_index'] == r['y'] for r in known),
        correct_accept=sum(r['models'][arm]['prediction_index'] == r['y'] for r in known),
        wrong_accept=sum(r['models'][arm]['accepted'] and r['models'][arm]['argmax_index'] != r['y'] for r in known),
        known_reject=sum(not r['models'][arm]['accepted'] for r in known),
        outside_accept=sum(r['models'][arm]['accepted'] for r in outside))


def distribution(values):
    x = np.asarray(values, dtype=np.float64)
    return dict(n=len(x), min=float(x.min()), median=float(np.median(x)),
                mean=float(x.mean()), max=float(x.max()))


def main():
    relative = str(HERE.relative_to(ROOT))
    s = read(f'{relative}/readout.json', '42e8ffc2cb52e886f47be81a5ee696ca177609553fa3e6f05add848189ac0dd0')
    plan = read(f'{relative}/evaluation_plan.json', s['evaluation_plan_sha256'])
    lread = read(plan['paths']['L_readout'], plan['sources_sha256'][plan['paths']['L_readout']])
    originals = {c: read(plan['paths'][f'{p}_readout'], plan['sources_sha256'][plan['paths'][f'{p}_readout']])
                 for c, p in [('O_cloud', 'O'), ('R_known', 'R')]}
    train = read(f'{relative}/admitted_data/input_manifest.json')
    classes = train['class_order']
    fb, ig = classes.index('facebook-web'), classes.index('instagram')
    losses, new_class_rows, per_seed, identity = [], [], {}, {}
    cache_score_error = 0.0

    for seed, sd in s['seeds'].items():
        op = sd['operating_point']
        receipt = read(f'{relative}/runs/seed{seed}/feature_receipt.json')
        assert receipt['extractor_state_sha256'] == lread['seeds'][seed]['initial_encoder_state_sha256']
        assert sd['nonclassifier_exact_A'] and sd['weights_and_buffers_unchanged']
        identity[seed] = dict(A_encoder_state_sha256=receipt['extractor_state_sha256'],
            L_terminal_head_sha256=lread['seeds'][seed]['terminal_head_sha256'],
            S_terminal_head_sha256=sd['terminal_head_sha256'], operating_point=op,
            identical_A_encoder=True, identical_class_order=True, identical_native_batch=1)
        per_seed[seed] = {}
        for cohort, cd in sd['cohorts'].items():
            rows = cd['rows']
            per_seed[seed][cohort] = {
                'all': {a: counts(rows, a) for a in ['L', 'S']},
                'by_service': {v: {a: counts([r for r in rows if r['service'] == v], a)
                    for a in ['L', 'S']} for v in sorted({r['service'] for r in rows})}
                if all('service' in r for r in rows) else {}}
        for cohort in ['O_cloud', 'R_known']:
            rows = sd['cohorts'][cohort]['rows']
            original = originals[cohort]['seeds'][seed]
            assert op == original['operating_point']
            assert original['model_identity']['L']['nonclassifier_exact_A']
            assert original['model_identity']['L']['weights_and_buffers_unchanged']
            assert original['model_identity']['L']['candidate']['head_sha256'] == identity[seed]['L_terminal_head_sha256']
            assert [r['id'] for r in rows] == [r['id'] for r in original['rows']]
            for row, old in zip(rows, original['rows']):
                assert row['models']['L'] == old['models']['L']
            c = plan['cohorts'][cohort]
            lrec = next(x for x in c['L_cache_records'] if str(x['seed']) == seed)
            srec = next(x for x in s['inference'] if str(x['seed']) == seed and x['cohort'] == cohort)
            assert lrec['batch'] == srec['batch'] == 1
            cached = {'L': arrays(lrec['path'], lrec['sha256']), 'S': arrays(srec['path'], srec['sha256'])}
            for arm, z in cached.items():
                assert z['id'].tolist() == c['ids'] == [r['id'] for r in rows]
                assert z['y'].tolist() == c['labels'] == [r['y'] for r in rows]
                assert str(z['source_inputs_sha256']) == c['input_sha256']
                assert str(z['raw500_array_sha256']) == c['raw500_array_sha256']
                assert z['logits'].shape == (len(rows), len(classes)) and np.isfinite(z['logits']).all()
                if 'selected_indices' in z:
                    assert z['selected_indices'].tolist() == c['indices']
            for i, row in enumerate(rows):
                y = row['y']
                detail = dict(seed=int(seed), cohort=cohort, id=row['id'], service=row['service'],
                              mode=row['mode'], raw500_tensor_sha256=row['raw500_tensor_sha256'])
                for arm, z in cached.items():
                    logits = z['logits'][i].astype(np.float64)
                    m = row['models'][arm]
                    q = logits / op['temperature']; p = np.exp(q - q.max()); p /= p.sum()
                    entropy = float(-np.sum(p * np.log(p)))
                    score = 1 - entropy / np.log(len(classes))
                    error = abs(score - m['entropy_score']); cache_score_error = max(cache_score_error, error)
                    assert error < 1e-6 and int(np.argmax(logits)) == m['argmax_index']
                    assert (score >= op['accept_threshold']) == m['accepted']
                    top = np.argsort(logits)[::-1]
                    rival = next(int(j) for j in top if j != y) if y >= 0 else None
                    detail[arm] = dict(m, entropy_nats=entropy, gate=op['accept_threshold'],
                        entropy_score_minus_gate=m['entropy_score']-op['accept_threshold'],
                        top2=[dict(service=classes[j], logit=float(logits[j])) for j in top[:2]],
                        facebook_minus_instagram=float(logits[fb]-logits[ig]),
                        correct_minus_winner=float(logits[y]-logits[top[0]]) if y >= 0 else None,
                        strongest_other_class=classes[rival] if rival is not None else None,
                        correct_minus_strongest_other=float(logits[y]-logits[rival]) if y >= 0 else None)
                a, b = cached['L']['logits'][i].astype(np.float64), cached['S']['logits'][i].astype(np.float64)
                dz = b-a
                detail['logit_change_S_minus_L'] = dict(zip(classes, map(float, dz)))
                detail['facebook_instagram_margin_change'] = dict(
                    total=float((b[fb]-b[ig])-(a[fb]-a[ig])),
                    facebook_logit_change=float(dz[fb]), minus_instagram_logit_change=float(-dz[ig]))
                if y >= 0:
                    rival = int(np.argsort(b)[::-1][0 if np.argmax(b) != y else 1])
                    detail['fixed_S_rival_margin'] = dict(rival=classes[rival],
                        L=float(a[y]-a[rival]), S=float(b[y]-b[rival]),
                        change=float(dz[y]-dz[rival]), correct_logit_change=float(dz[y]),
                        minus_rival_logit_change=float(-dz[rival]))
                lost = row['known'] and detail['L']['prediction_index'] == y and detail['S']['prediction_index'] != y
                if cohort == 'O_cloud' and lost:
                    detail['loss_mechanism'] = 'argmax_changed' if detail['S']['argmax_index'] != y else 'correct_argmax_rejected'
                    losses.append(detail)
                if cohort == 'R_known' and row['service'] in ['google-www', 'facebook-web']:
                    detail['S_correct_accept'] = detail['S']['prediction_index'] == y
                    new_class_rows.append(detail)

    # Compare already admitted int32 raw500 tensors, not files with different .npy headers.
    pool_path = 'experiments/2026-10-04_native_diversity/runs/native_pool_manifest.json'
    pool = read(pool_path)
    oldx = arrays('experiments/2026-10-04_native_diversity/runs/native_pool.npz', pool['inputs_sha256'])['X']
    newx = arrays(train['inputs_path'], train['inputs_sha256'])['X']
    om = read(plan['paths']['O_manifest'], plan['sources_sha256'][plan['paths']['O_manifest']])
    ox = arrays(om['inputs_path'], om['inputs_sha256'])['X']
    assert len(oldx) == len(pool['rows']) == 58 and len(newx) == len(train['rows']) == 8
    assert all(r['split'] == 'train' for r in pool['rows'] + train['rows'])
    trainrows = pool['rows'] + train['rows']; tx = np.concatenate([oldx, newx])
    assert tx.dtype == ox.dtype == np.int32 and tx.shape[1:] == ox.shape[1:] == (3, 30)
    duplicate_pairs = [dict(train_id=trainrows[i]['id'], train_service=trainrows[i]['service'],
                            O_id=om['rows'][j]['id'], O_service=om['rows'][j]['service'])
                       for i in range(len(tx)) for j in range(len(ox)) if np.array_equal(tx[i], ox[j])]
    igloss = [r for r in losses if r['service'] == 'instagram']
    residual = [r for r in new_class_rows if r['service'] == 'facebook-web' and not r['S_correct_accept']]
    aggregate = {}
    for cohort in s['seeds']['42']['cohorts']:
        allrows = [r for sd in s['seeds'].values() for r in sd['cohorts'][cohort]['rows']]
        aggregate[cohort] = {a: counts(allrows, a) for a in ['L', 'S']}
    source_outside = {}
    for seed, sd in s['seeds'].items():
        source_outside[seed] = {}
        for cohort in ['202505', 'QUIC22_Week47']:
            rows = [r for r in sd['cohorts'][cohort]['rows'] if r['y'] < 0]
            accepted = {a: {r['id'] for r in rows if r['models'][a]['accepted']} for a in ['B', 'L', 'S']}
            source_outside[seed][cohort] = dict(outside_n=len(rows),
                accepts={a: len(ids) for a, ids in accepted.items()},
                L_minus_B=len(accepted['L'])-len(accepted['B']),
                S_minus_B=len(accepted['S'])-len(accepted['B']),
                S_minus_L=len(accepted['S'])-len(accepted['L']),
                L_to_S_new_accept_ids=sorted(accepted['S']-accepted['L']),
                L_to_S_removed_accept_ids=sorted(accepted['L']-accepted['S']),
                L_to_S_new_accept_count=len(accepted['S']-accepted['L']),
                L_to_S_removed_accept_count=len(accepted['L']-accepted['S']),
                B_relative_failure_already_present_in_L=len(accepted['L']) > len(accepted['B']))
    record(__file__)
    out = dict(status='posthoc_S_confusion_attribution_complete', completed_utc=datetime.now(timezone.utc).isoformat(),
        scope='Stored L/S predictions and logits only; descriptive attribution within S, not a new model experiment.',
        new_model_forwards=0, new_fits=0, new_captures=0, new_calibrations=0, gate_tuning=False,
        hybrid_model_constructed=False, policy_adopted=False, final_test_opened=False,
        unit='Seed-row predictions; repeated seeds on one session are not independent sessions.',
        class_order=classes, identities=identity, maximum_cached_entropy_score_reconstruction_error=cache_score_error,
        aggregate_counts=aggregate, per_seed_counts=per_seed, source_outside_attribution=source_outside,
        O_lost_correct_accept=dict(count=len(losses), unique_sessions=len({r['id'] for r in losses}),
            by_seed=dict(Counter(str(r['seed']) for r in losses)),
            mechanisms=dict(Counter(r['loss_mechanism'] for r in losses)),
            transitions=dict(Counter(r['service']+'->'+r['S']['prediction'] for r in losses)), rows=losses),
        O_instagram_facebook_boundary=dict(count=len(igloss), unique_sessions=len({r['id'] for r in igloss}),
            L_FB_minus_IG=distribution([r['L']['facebook_minus_instagram'] for r in igloss]),
            S_FB_minus_IG=distribution([r['S']['facebook_minus_instagram'] for r in igloss]),
            margin_change=distribution([r['facebook_instagram_margin_change']['total'] for r in igloss]),
            facebook_logit_change=distribution([r['facebook_instagram_margin_change']['facebook_logit_change'] for r in igloss]),
            instagram_logit_change=distribution([r['logit_change_S_minus_L']['instagram'] for r in igloss])),
        R_new_class_rows=new_class_rows, R_residual_facebook_errors=residual,
        exact_native_train_O_input_duplicates=dict(train_rows=66, O_rows=46, comparisons=66*46,
            array_contract='int32 raw500 [3,30], before normalization; exact array equality',
            duplicate_pairs=duplicate_pairs, duplicate_pair_count=len(duplicate_pairs),
            source_dataset_training_rows_compared=False,
            interpretation='No similarity or feature separability conclusion follows from absence of exact duplicates.'),
        weighting_confound=dict(native_known_coefficient=0.25, native_total_effective_weight=1600,
            L_old_class_weight=400, S_each_six_class_weight=1600/6,
            every_old_native_row_weight_multiplier=2/3, old_relative_weights_preserved=True,
            L_old_class_objective_coefficient=0.25/4, S_each_class_objective_coefficient=0.25/6,
            new_sessions=8, new_session_weight=1600/24, new_sessions_per_service_mode=2,
            unchanged_role_coefficients=dict(source_known=0.75, source_outside=0.075, native_outside=0.025),
            source_known_A_KL=dict(coefficient=0.5, temperature=2.0),
            interpretation='Adding two native classes also reduces old four positive mass by one third; S does not isolate coverage from weighting.'),
        interpretation=[
            'Five of seven O correct-accept losses cross the Instagram/Facebook top-two boundary. Both rising Facebook logits and falling Instagram logits contribute.',
            'The same head change repairs many R Facebook inputs previously called Instagram, while four Facebook seed-row outcomes remain incorrect or rejected.',
            'This is localized bidirectional class competition plus two Snapchat failures, not evidence of uniform forgetting across all native classes.',
            'Frozen A encoders, unchanged inputs, classes, batches, temperatures and gates support a head-boundary interpretation; logit components describe the net change and do not isolate causal loss terms.',
            'Suggested next bounded TRAIN addition: 2 Instagram modes x 2 fresh sessions = 4, in the same cloud setup as S Facebook. Keep existing S Facebook/Google support, six-class/mode objective masses and every other setting fixed; redistribute only within the Instagram cells. This tests missing matched Instagram support without another coefficient search.',
            'O/R remain development only. Any followup must retain source B-relative preservation and outside false-accept guards, as well as S new-class gains and old-native preservation; do not reuse the observed failures for training.'
        ], sources_sha256=SOURCES)
    path = HERE/'confusion_attribution.json'
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False)+'\n')
    print(json.dumps(dict(path=str(path.relative_to(ROOT)), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        O_loss_count=len(losses), O_unique_loss_sessions=len({r['id'] for r in losses}),
        native_train_O_exact_duplicate_pairs=len(duplicate_pairs), aggregate_counts=aggregate,
        instagram_margin=out['O_instagram_facebook_boundary']), indent=2))


if __name__ == '__main__':
    main()
