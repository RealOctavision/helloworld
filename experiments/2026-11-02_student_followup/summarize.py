"""Read-only, paired-seed summaries of the fixed follow-up campaign.

No fitting, checkpoint selection, inference, or significance test is performed.
The default refuses incomplete inputs. ``--allow-partial`` explicitly publishes
an incomplete inventory and never labels its aggregates as a completed campaign.
Scores are fractions; differences suffixed ``_pp`` are percentage points.
"""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / '2026-11-01_student_improvements'
MONTHS = ['202501', '202504', '202505']
ROBUST_MONTHS = ['202501', '202504']
CONDITIONS = ['clean', 'round32', 'jitter16', 'one_random_packet16',
              'all_size_plus16', 'zero_size']
SCORES = ['uniform_macro_f1', 'macro_f1', 'balanced_accuracy', 'accuracy']
FOCUSED_PAIRS = [
    ('hybrid', 'embedding', 'Add continuous SIZE to categorical SIZE.'),
    ('embedding_jitter', 'embedding', 'Training SIZE jitter; architecture unchanged.'),
    ('hybrid_jitter', 'hybrid', 'Training SIZE jitter; architecture unchanged.'),
    ('hybrid_jitter', 'embedding_jitter', 'Continuous SIZE added under the same jitter.'),
    ('hybrid_jitter_long150', 'hybrid_jitter', 'Longer training and cosine horizon, 150 versus 50 epochs.'),
    ('hybrid_jitter_rf19', 'hybrid_jitter', 'Dilated local span 19 versus 7; same parameter count.'),
    ('hybrid_jitter_rf19_long150', 'hybrid_jitter_rf19', 'Longer training at local span 19.'),
    ('hybrid_jitter_rf19_long150', 'hybrid_jitter_long150', 'Local span 19 versus 7 at 150 epochs.'),
    ('wide4', 'wide2', 'Greater CNN width and cost; same shared learning recipe.'),
    ('batch64_updates', 'batch64', 'Matched updates versus fixed epochs; data exposure changes.'),
    ('batch256_updates', 'batch256', 'Matched updates versus fixed epochs; data exposure changes.'),
    ('window20', 'prefix20', 'Same first20 inference input; random contiguous20 training windows.'),
    ('sample_uniform15', 'prefix15', 'Same packet budget; different packet positions and reconstructed IPT.'),
    ('sample_random15', 'prefix15', 'Training sampling plus uniform inference; more than augmentation alone differs.'),
    ('sample_random15', 'sample_uniform15', 'Same uniform15 inference input; random15 training selection.'),
    ('hybrid_logitKD', 'hybrid', 'Logit KD on the same hybrid student.'),
    ('hybrid_pooledKD', 'hybrid', 'Logit plus pooled-feature KD on the same hybrid student.'),
    ('hybrid_hierKD', 'hybrid', 'Logit, pooled-feature, and attention KD on the same hybrid student.'),
    ('hybrid_pooledKD', 'hybrid_logitKD', 'Add pooled-feature alignment.'),
    ('hybrid_hierKD', 'hybrid_pooledKD', 'Add first/last layer attention alignment.'),
    ('hybrid_hierKD', 'hybrid_logitKD', 'Add pooled-feature and first/last attention alignment.'),
]


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def csvout(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    temp = path.with_suffix(path.suffix + '.tmp')
    with temp.open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v
                             for k, v in row.items()})
    temp.replace(path)


def describe(values):
    a = np.asarray([v for v in values if v is not None], dtype=float)
    if not np.isfinite(a).all():
        raise ValueError('Nonfinite summary input')
    return dict(n=len(a), mean=float(a.mean()) if len(a) else None,
                sd=float(a.std(ddof=1)) if len(a) > 1 else None,
                minimum=float(a.min()) if len(a) else None,
                maximum=float(a.max()) if len(a) else None)


def with_scores(row, records, fields=SCORES):
    for field in fields:
        stats = describe(r.get(field) for r in records)
        row.update({f'{field}_{key}': value for key, value in stats.items()})
    return row


def unique(records, key):
    output = {}
    for row in records:
        identity = key(row)
        if identity in output:
            raise ValueError(f'Duplicate record: {identity}')
        output[identity] = row
    return output


def grouped(records, fields):
    output = defaultdict(list)
    for row in records:
        output[tuple(row[key] for key in fields)].append(row)
    for rows in output.values():
        rows.sort(key=lambda r: r['seed'])
    return output


def paired(rows, references, metadata, fields=SCORES):
    left = unique(rows, lambda r: r['seed'])
    right = unique(references, lambda r: r['seed'])
    seeds = sorted(left.keys() & right.keys())
    if not seeds:
        return []
    for seed in seeds:
        if left[seed]['n'] != right[seed]['n'] or left[seed]['support'] != right[seed]['support']:
            raise ValueError(f'Paired comparison populations differ: {metadata}')
    output = []
    for field in fields:
        valid = [seed for seed in seeds if left[seed].get(field) is not None and right[seed].get(field) is not None]
        delta = [100 * (left[s][field] - right[s][field]) for s in valid]
        stats = describe(delta)
        output.append(dict(**metadata, metric=field, seeds=valid, paired_seeds=len(valid),
                           mean_pp=stats['mean'], sd_pp=stats['sd'], min_pp=stats['minimum'],
                           max_pp=stats['maximum'], positive_seeds=sum(v > 0 for v in delta),
                           zero_seeds=sum(v == 0 for v in delta), seed_differences_pp=delta))
    return output


def monthly_tables(records, protocol):
    groups = grouped(records, ['cohort', 'month', 'variant'])
    monthly, services, confusion, subsets, contrasts = [], [], [], [], []
    for (cohort, month, variant), rows in groups.items():
        classes = protocol['cohorts'][cohort]['classes']
        if any(r['support'] != rows[0]['support'] for r in rows):
            raise ValueError('Query support changes across fitted seeds')
        info = dict(cohort=cohort, month=month, variant=variant)
        monthly.append(with_scores(dict(**info, n=rows[0]['n'], seeds=[r['seed'] for r in rows],
                                        complete_seed_group=len(rows) == len(protocol['seeds'])), rows))
        matrices = np.asarray([r['confusion'] for r in rows], dtype=float)
        supports = matrices.sum(2)
        rates = np.divide(matrices, supports[:, :, None], out=np.zeros_like(matrices),
                          where=supports[:, :, None] > 0)
        mean_rate = rates.mean(0)
        for index, service in enumerate(classes):
            service_row = dict(**info, service=service, support=int(rows[0]['support'][index]), seeds=len(rows))
            for field, source in [('recall', 'recall'), ('f1', 'per_class_f1')]:
                service_row.update({f'{field}_{k}': v for k, v in describe(r[source][index] for r in rows).items()})
            precision = [matrices[i, index, index] / matrices[i, :, index].sum()
                         if matrices[i, :, index].sum() else 0. for i in range(len(rows))]
            service_row.update({f'precision_{k}': v for k, v in describe(precision).items()})
            services.append(service_row)
            # Top three directional confusions per service; rates use true-class support.
            wrong = [j for j in range(len(classes)) if j != index]
            for rank, target in enumerate(sorted(wrong, key=lambda j: (-mean_rate[index, j], j))[:3], 1):
                confusion.append(dict(**info, true_service=service, predicted_service=classes[target],
                    rank=rank, support=int(rows[0]['support'][index]), seeds=len(rows),
                    fraction_of_true_class_mean=float(mean_rate[index, target]),
                    fraction_of_true_class_sd=float(rates[:, index, target].std(ddof=1)) if len(rows)>1 else None,
                    confused_flows_mean=float(matrices[:, index, target].mean())))
        for subset in ['length_gt8', 'length_le8']:
            rr = [dict(seed=r['seed'], **r['length_subsets'][subset]) for r in rows]
            subsets.append(with_scores(dict(**info, subset=subset, n=rr[0]['n'], support=rr[0]['support'],
                present_classes=rr[0]['present_classes'], seeds=len(rr)), rr,
                SCORES + ['present_class_macro_f1']))
        refs = [('baseline', 'Same campaign baseline; shared training recipe.')] if variant != 'baseline' else []
        refs += [(reference, note) for candidate, reference, note in FOCUSED_PAIRS if candidate == variant]
        for reference, note in refs:
            if (cohort, month, reference) not in groups:
                continue
            base = groups[cohort, month, reference]
            metadata = dict(**info, reference=reference, reference_campaign='current', comparison_note=note)
            contrasts += paired(rows, base, dict(**metadata, subset='all'))
            # Same L>8 population separates prefix masking from losing all observations on short flows.
            if variant == 'mask_first8' or reference == 'mask_first8':
                a = [dict(seed=r['seed'], **r['length_subsets']['length_gt8']) for r in rows]
                b = [dict(seed=r['seed'], **r['length_subsets']['length_gt8']) for r in base]
                contrasts += paired(a, b, dict(**metadata, subset='length_gt8'))
    return monthly, services, confusion, subsets, contrasts


def training_tables(fits, histories):
    groups = grouped(fits, ['cohort', 'variant'])
    summaries, selections, curves = [], [], []
    for (cohort, variant), rows in groups.items():
        z = dict(cohort=cohort, variant=variant, seeds=len(rows), parameters=rows[0]['parameters'],
                 inference_parameters=rows[0]['inference_parameters'],
                 batch_size=rows[0]['schedule']['batch_size'],
                 match_updates=rows[0]['schedule']['match_updates'],
                 requested_epochs=rows[0]['schedule']['requested_epochs'])
        for field in ['selected_epoch', 'selected_updates', 'completed_updates', 'completed_passes',
                      'evaluated_passes', 'examples_seen', 'elapsed_seconds']:
            z.update({f'{field}_{k}': v for k, v in describe(r[field] for r in rows).items()})
        for split in ['training', 'validation', 'last_training']:
            for field in SCORES:
                z.update({f'{split}_{field}_{k}': v for k,v in describe(r[split][field] for r in rows).items()})
        summaries.append(z)
        epoch_groups = defaultdict(list)
        for row in rows:
            history = histories[cohort, variant, row['seed']]
            last = history[-1]
            selections.append(dict(cohort=cohort, variant=variant, seed=row['seed'],
                selected_epoch=row['selected_epoch'], selected_updates=row['selected_updates'],
                evaluated_passes=len(history), last_complete_pass=last['complete_pass'],
                last_pass_fraction=last['pass_fraction'], completed_updates=row['completed_updates'],
                examples_seen=row['examples_seen'], train_accuracy=row['training']['accuracy'],
                last_train_accuracy=row['last_training']['accuracy'], validation_macro_f1=row['validation']['macro_f1'],
                last_validation_macro_f1=last['validation']['macro_f1'],
                selected_at_last_evaluation=row['selected_epoch'] == last['epoch']))
            for point in history:
                epoch_groups[point['epoch']].append(point)
        for epoch, points in sorted(epoch_groups.items()):
            point = dict(cohort=cohort, variant=variant, epoch=epoch, seeds=len(points),
                         all_complete_passes=all(p['complete_pass'] for p in points))
            for field in ['updates', 'examples_seen', 'train_loss', 'pass_fraction']:
                point.update({f'{field}_{k}': v for k,v in describe(p[field] for p in points).items()})
            for field in SCORES + ['gt_cross_entropy']:
                point.update({f'validation_{field}_{k}': v for k,v in describe(p['validation'][field] for p in points).items()})
            for component in sorted(set(k for p in points for k in p['loss_components'])):
                point.update({f'loss_{component}_{k}': v for k,v in describe(p['loss_components'].get(component) for p in points).items()})
            curves.append(point)
    return summaries, selections, curves


def robustness_tables(records):
    expanded = []
    for row in records:
        clean = row['conditions'][0]['metrics']
        for condition in row['conditions']:
            expanded.append(dict(cohort=row['cohort'], month=row['month'], variant=row['variant'],
                seed=row['seed'], condition=condition['condition'], flip_rate=condition['flip_rate'],
                changed_packet_fraction=condition['changed_packet_fraction'],
                maximum_size_change_bytes=condition['maximum_size_change_bytes'],
                clean_uniform_f1_delta_pp=100*(condition['metrics']['uniform_macro_f1']-clean['uniform_macro_f1']),
                clean_full_evaluation_agreement=row['clean_full_evaluation_agreement'], **condition['metrics']))
    groups = grouped(expanded, ['cohort', 'month', 'variant', 'condition'])
    summaries, contrasts = [], []
    for (cohort, month, variant, condition), rows in groups.items():
        info = dict(cohort=cohort, month=month, variant=variant, condition=condition)
        summaries.append(with_scores(dict(**info, n=rows[0]['n'], seeds=len(rows)), rows,
            SCORES + ['flip_rate', 'changed_packet_fraction', 'maximum_size_change_bytes',
                      'clean_uniform_f1_delta_pp', 'clean_full_evaluation_agreement']))
        refs = {'baseline'} if variant != 'baseline' else set()
        refs.update(reference for candidate, reference, _ in FOCUSED_PAIRS if candidate == variant)
        for reference in sorted(refs):
            base = groups.get((cohort, month, reference, condition))
            if base:
                contrasts += paired(rows, base, dict(**info, reference=reference,
                    reference_campaign='current', note='Same fixed synthetic probe IDs and perturbation.'))
    return summaries, contrasts


def external_tables(records, protocol, provenance):
    """Reuse existing Nov1 measurements explicitly; never silently pool campaigns."""
    old_path = PREVIOUS/'evaluation/results.json'
    old_protocol_path = PREVIOUS/'protocol.json'
    hashes_path = PREVIOUS/'evaluation_hashes.json'
    if not all(path.exists() for path in [old_path, old_protocol_path, hashes_path]):
        return [], [], [], ['Previous campaign references unavailable.']
    for path in [old_path, old_protocol_path, hashes_path]:
        provenance[str(path)] = digest(path)
    old_protocol = read(old_protocol_path)
    if digest(old_protocol_path) != protocol['previous_protocol_sha256']:
        raise ValueError('Previous protocol differs from frozen follow-up reference')
    old = read(old_path)
    if not old['completed']:
        raise ValueError('Previous campaign reference is incomplete')
    old_map = unique(old['records'], lambda r: (r['cohort'],r['month'],r['variant'],r['seed'],r['kd']))
    old_hashes = read(hashes_path)
    reference_rows, differences, consistency = [], [], []
    for (cohort, month, variant), rows in grouped(records, ['cohort','month','variant']).items():
        if protocol['cohorts'][cohort]['classes'] != old_protocol['cohorts'][cohort]['classes']:
            raise ValueError('External class order differs')
        expected_source = old_hashes[f'evaluation_inputs/{cohort}_{month}.npz']
        if any(row['source_sha256'] != expected_source for row in rows):
            raise ValueError('External comparison source population differs')
        external_variant = {'baseline':'baseline', 'embedding':'size_embedding',
                            'prefix_fullstats':'full_stats'}.get(variant)
        if not external_variant:
            continue
        refs = [old_map[cohort, month, external_variant, row['seed'], False] for row in rows]
        note = ('Whole-flow FLOWSTATS has additional packet information and collection latency; '
                'prefix37 derives only from stored canonical first30. Exporter byte/time semantics also differ.') if variant == 'prefix_fullstats' else (
                'Repeatability comparison against the prior campaign; inspect actual initialization and selection differences.')
        reference_rows.append(with_scores(dict(cohort=cohort,month=month,variant=external_variant,
            campaign='2026-11-01_student_improvements',n=refs[0]['n'],seeds=len(refs),note=note),refs))
        differences += paired(rows,refs,dict(cohort=cohort,month=month,variant=variant,
            reference=external_variant,reference_campaign='2026-11-01_student_improvements',subset='all',comparison_note=note))
        if variant == 'baseline':
            for current, previous in zip(rows, refs):
                run=current['run']
                a=HERE/'evaluation'/cohort/month/run/'predictions.npz'
                b=PREVIOUS/'evaluation'/cohort/month/run/'predictions.npz'
                if digest(a) != current['predictions_sha256']:
                    raise ValueError('Current baseline prediction hash differs')
                with np.load(a,allow_pickle=False) as new_npz, np.load(b,allow_pickle=False) as old_npz:
                    newer,older=new_npz['predicted_label'],old_npz['predicted_label']
                if newer.shape != older.shape:
                    raise ValueError('Baseline prediction population shape differs')
                provenance[str(b)] = digest(b)
                consistency.append(dict(cohort=cohort,month=month,seed=current['seed'],n=len(newer),
                    matching_predictions=int((newer==older).sum()),
                    prediction_agreement=float((newer==older).mean()),
                    uniform_f1_difference_pp=100*(current['uniform_macro_f1']-previous['uniform_macro_f1']),
                    new_prediction_sha256=current['predictions_sha256'],old_prediction_sha256=provenance[str(b)],
                    note='Prediction comparison, not a claim of bitwise identical weights; rare numerical ties may differ.'))
    return reference_rows,differences,consistency,[]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--allow-partial',action='store_true')
    args=parser.parse_args()
    protocol=read(HERE/'protocol.json'); protocol_hash=digest(HERE/'protocol.json')
    expected_fits={(cohort,variant,seed) for cohort,variants in protocol['runs_by_cohort'].items()
                   for variant in variants for seed in protocol['seeds']}
    expected_monthly={(cohort,month,variant,seed) for cohort,variant,seed in expected_fits for month in MONTHS}
    expected_robust={(cohort,month,variant,seed) for cohort,variant,seed in expected_fits for month in ROBUST_MONTHS}
    if len(expected_fits)!=protocol['planned_fits'] or len(expected_monthly)!=protocol['evaluation']['expected_monthly']:
        raise ValueError('Protocol run inventory mismatch')
    provenance={str(HERE/'protocol.json'):protocol_hash, str(Path(__file__)):digest(__file__)}
    fits=[]; histories={}; missing=[]
    for cohort,variant,seed in sorted(expected_fits):
        directory=HERE/'recovered'/cohort/f'{variant}_s{seed}'; path=directory/'metrics.json'
        if not path.exists():
            missing.append(str(path)); continue
        record=read(path)
        if not record.get('completed') or record.get('protocol_sha256')!=protocol_hash:
            raise ValueError(f'Incomplete or mismatched fitted record: {path}')
        if (record['cohort'],record['variant'],record['seed'])!=(cohort,variant,seed):
            raise ValueError(f'Wrong fit identity: {path}')
        hp=directory/'history.json'
        if digest(hp)!=record['history_sha256']:
            raise ValueError(f'Changed learning history: {hp}')
        history=read(hp)
        if not history or history[-1]['updates']!=record['completed_updates']:
            raise ValueError(f'Incomplete learning history: {hp}')
        fits.append(record);histories[cohort,variant,seed]=history
        provenance[str(path)]=digest(path);provenance[str(hp)]=record['history_sha256']
    inventories={}; records_by_kind={}; statuses={}
    terminal_path=HERE/'recovered/operations/results/status.json'
    statuses['training']=read(terminal_path) if terminal_path.exists() else {'state':'missing'}
    if terminal_path.exists():provenance[str(terminal_path)]=digest(terminal_path)
    for kind,expected in [('evaluation',expected_monthly),('robustness',expected_robust)]:
        status_path=HERE/kind/'status.json';statuses[kind]=read(status_path) if status_path.exists() else {'state':'missing'}
        if status_path.exists():provenance[str(status_path)]=digest(status_path)
        rows=[]
        for cohort,month,variant,seed in sorted(expected):
            path=HERE/kind/cohort/month/f'{variant}_s{seed}'/'metrics.json'
            if not path.exists():missing.append(str(path));continue
            record=read(path)
            if not record.get('completed') or record.get('protocol_sha256')!=protocol_hash:
                raise ValueError(f'Incomplete or mismatched {kind} record: {path}')
            if (record['cohort'],record['month'],record['variant'],record['seed'])!=(cohort,month,variant,seed):
                raise ValueError(f'Wrong {kind} identity: {path}')
            if record['classes']!=protocol['cohorts'][cohort]['classes']:
                raise ValueError(f'Wrong class order: {path}')
            if kind=='robustness' and [c['condition'] for c in record['conditions']]!=CONDITIONS:
                raise ValueError(f'Incomplete robustness conditions: {path}')
            rows.append(record);provenance[str(path)]=digest(path)
        records_by_kind[kind]=rows;inventories[kind]=dict(expected=len(expected),found=len(rows))
    fits_map=unique(fits,lambda r:(r['cohort'],r['variant'],r['seed']))
    for kind,rows in records_by_kind.items():
        for row in rows:
            fitted=fits_map.get((row['cohort'],row['variant'],row['seed']))
            if fitted is None or fitted['best_sha256']!=row['checkpoint_sha256']:
                raise ValueError(f'{kind} references an absent or different selected checkpoint')
    completed=(not missing and all(s['state']=='completed' for s in statuses.values()))
    if not completed and not args.allow_partial:
        raise RuntimeError(f'Inputs incomplete: fits {len(fits)}/{len(expected_fits)}, '
            f'evaluation {inventories["evaluation"]}, robustness {inventories["robustness"]}, '
            f'states {statuses}. No summary written. Use --allow-partial to label a partial inventory explicitly.')
    populations=[]
    for (cohort,month),rows in grouped(records_by_kind['evaluation'],['cohort','month']).items():
        source_fields=['source','source_sha256','source_id_sha256','source_y_sha256','source_rows','support']
        if any(any(row[field]!=rows[0][field] for field in source_fields) for row in rows):
            raise ValueError('Monthly source IDs or labels differ across compared models')
        populations.append(dict(cohort=cohort,month=month,**{field:rows[0][field] for field in source_fields}))
    monthly,services,confusions,subsets,contrasts=monthly_tables(records_by_kind['evaluation'],protocol)
    training,selections,curves=training_tables(fits,histories)
    robust,robust_contrasts=robustness_tables(records_by_kind['robustness'])
    references,external_contrasts,consistency,notes=external_tables(records_by_kind['evaluation'],protocol,provenance)
    contrasts+=external_contrasts
    tables={'monthly_summary.csv':monthly,'paired_differences.csv':contrasts,
            'service_results.csv':services,'top_confusions.csv':confusions,'length_subsets.csv':subsets,
            'training_summary.csv':training,'checkpoint_selections.csv':selections,'learning_curves.csv':curves,
            'robustness_summary.csv':robust,'robustness_paired_differences.csv':robust_contrasts,
            'external_references.csv':references,'baseline_consistency.csv':consistency}
    for name,rows in tables.items():csvout(HERE/name,rows)
    result=dict(completed=completed,state='completed' if completed else 'partial',
        created_utc=datetime.now(timezone.utc).isoformat(),
        counts=dict(fits=len(fits),expected_fits=len(expected_fits),monthly_evaluations=len(records_by_kind['evaluation']),
                    expected_monthly_evaluations=len(expected_monthly),robustness_model_months=len(records_by_kind['robustness']),
                    robustness_input_evaluations=len(records_by_kind['robustness'])*len(CONDITIONS),
                    expected_robustness_input_evaluations=len(expected_robust)*len(CONDITIONS)),
        statuses=statuses,missing=missing,query_populations=populations,
        summary=monthly,paired_differences=contrasts,training=training,
        length_subsets=subsets,robustness=robust,robustness_paired_differences=robust_contrasts,
        external_references=references,baseline_consistency=consistency,
        tables={name:dict(path=str(HERE/name),rows=len(rows),sha256=digest(HERE/name)) for name,rows in tables.items()},
        source_artifact_sha256=provenance,
        metric_notes=[
            'Scores are fractions; _pp differences are percentage points. SD is sample SD across fitted seeds (ddof=1).',
            'Uniform Macro-F1 normalizes each true-class confusion row to unit mass before computing class F1; it is not accuracy or natural Macro-F1.',
            'Paired comparisons align the same seed, class order, and query support. Five seeds share evaluation flows; SD is not an independent-query confidence interval.',
            'No significance tests or test-based candidate selection are performed. Small positive averages do not establish a reliable superiority claim.',
            'Length subgroups retain the fixed class set and also report present-class Macro-F1; inspect support when classes are absent.',
            'All perturbation summaries use fixed balanced subsets, not the full monthly query populations.',
            'Training losses from CE versus KD or augmentation are not directly comparable objectives; validation ground-truth loss is shared.',
            'Learning-curve epochs are completed/evaluated data passes. Equal-update batch64 may end with a partial final pass.',
            'Top confusions are directional true-service error rates, averaged over seeds; they are descriptive, not new test selections.'
        ], limitations=protocol['scope_notes']+notes)
    write_json(HERE/'summary.json',result)
    print(json.dumps(dict(completed=completed,counts=result['counts'],summary=str(HERE/'summary.json')),ensure_ascii=False))


if __name__=='__main__':
    main()
