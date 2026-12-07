"""Post-hoc January holdout diagnostic. Loads frozen models; never fits.

January is sampled before predictions, independently of outcomes. April/May
predictions are reused and reweighted to the same class prior, not reselected.
"""
import argparse
import csv
import gc
import importlib.metadata
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
OLD = ROOT / 'experiments/2026-10-30_midterm_restart'
sys.path.insert(0, str(OLD))
from data import canonical, contains, curate, digest, exact_keys, load_config, read_split, save_npz, write_json
from models import make_model, statistics
from training import hash_bytes, load_checkpoint
from colab_main import compact_metrics

COHORT = 'google_only20'
BASE = OLD / 'continuation_recovered/googleonly_n200'
SEEDS = [201, 202, 203, 204, 205]
C = 20
SAMPLE_SEED = 20261031
CAP = 1000


def registry(name):
    p = ROOT / json.loads((BASE / f'{name}_registry.json').read_text())['verification']
    r = json.loads(p.read_text())
    assert r['verified']
    return r, p


def scores(y, pred, lp, prior=None):
    """Class-prior standardization using all rows, no majority downsampling."""
    raw = compact_metrics(y, pred, lp, C)
    cm = np.asarray(raw['confusion'], dtype=float)
    support = cm.sum(1)
    assert np.all(support > 0)
    conditional = cm / support[:, None]
    prior = np.full(C, 1 / C) if prior is None else np.asarray(prior, float)
    assert np.isclose(prior.sum(), 1) and np.all(prior > 0)
    wcm = conditional * prior[:, None]
    tp = np.diag(wcm)
    den = prior + wcm.sum(0)
    f1 = 2 * tp / den
    return dict(macro_f1=float(f1.mean()), accuracy=float(tp.sum()),
                macro_recall=float(np.diag(conditional).mean()),
                per_class_f1=f1.tolist(), per_class_recall=np.diag(conditional).tolist(),
                support=support.astype(int).tolist(), confusion=raw['confusion'],
                class_prior=prior.tolist(), raw_macro_f1=raw['macro_f1'],
                raw_accuracy=raw['accuracy'], n=len(y))


def predict(kind, model, x, features=None):
    n = len(x)
    result = np.empty((n, C), dtype='f4')
    # Measured on this CPU: teacher batch1 is ~30x faster than batch256.
    # Frozen evaluation-mode BN makes this an inference implementation change.
    batch_size = 1 if kind in ['M1', 'M2'] else 256
    for off in range(0, n, batch_size):
        end = min(n, off + batch_size)
        if kind == 'M0':
            prob = model.predict(features[off:end], num_threads=1)
            assert np.isfinite(prob).all() and np.allclose(prob.sum(1), 1, atol=2e-6)
            result[off:end] = np.log(np.clip(prob, 1e-30, 1))
        else:
            with torch.inference_mode():
                result[off:end] = model(torch.as_tensor(x[off:end], dtype=torch.float32)).log_softmax(1).numpy()
    assert np.isfinite(result).all()
    return result


def run():
    import lightgbm as lgb
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    started = time.perf_counter()
    cfg = load_config()
    frozen = json.loads((OLD / 'continuation_frozen.json').read_text())
    for name, expected in frozen['core_source_sha256'].items():
        assert digest(OLD / name) == expected, name
    train, train_path = registry('training')
    ev, ev_path = registry('evaluation')
    # The representative mixed campaign already archived M0 in its 60 records.
    if (BASE / 'local_m0_registry.json').exists():
        m0, m0_path = registry('local_m0')
    else:
        m0, m0_path = {'records': []}, ev_path
    assert len(train['records']) == 30
    prior_records = {(r['model'], r['seed'], r['month']): r for r in ev['records'] + m0['records']}
    assert len(prior_records) == 60
    assert {(r['model'],r['seed']) for r in train['records']} == {(f'M{i}',s)for i in range(6)for s in SEEDS}
    prep = json.loads((OLD / 'prepared/manifest.json').read_text())
    audit_dir = (OLD / cfg['audit_dir']).resolve()
    assert digest(audit_dir / 'manifest.json') == prep['audit_manifest_sha256']
    for name, expected in prep['cache_sha256'].items():
        assert digest(audit_dir / name) == expected, name
    audit = json.loads((audit_dir / 'manifest.json').read_text())
    meta = np.load(audit_dir / 'meta.npy', mmap_mode='r')[:audit['selected_valid_rows']]
    ppi = np.load(audit_dir / 'ppi.npy', mmap_mode='r')[:len(meta)]

    # Exclude the union of all five evaluated training runs, plus conservatively
    # all prepared development/validation splits (including other cohorts).
    references, reference_ids, ref_names = [], [], []
    training_sets = {}
    for seed in SEEDS:
        d = read_split(COHORT, f'main_seed{seed}', 200)
        training_sets[seed] = d
        references.append(exact_keys(d['X']))
        reference_ids.append(d['id'])
        ref_names.append(f'{COHORT}/main_seed{seed}:rank<200')
    for cohort in cfg['cohorts']:
        for split in ['development_seed101', 'development_seed102', 'validation']:
            d = read_split(cohort, split)
            references.append(exact_keys(d['X']))
            reference_ids.append(d['id'])
            ref_names.append(f'{cohort}/{split}')
    excluded_keys = np.unique(np.concatenate(references))
    excluded_ids = np.unique(np.concatenate(reference_ids))
    classes = cfg['cohorts'][COHORT]['classes']
    codes = cfg['cohorts'][COHORT]['codes']
    indices = np.flatnonzero((meta['month'] == audit['months'].index('202501')) & np.isin(meta['app'], codes))
    mm = meta[indices]
    x = canonical(ppi[indices].transpose(0, 2, 1))
    labels = np.full(len(indices), -1, dtype='i8')
    for label, code in enumerate(codes):
        labels[mm['app'] == code] = label
    assert np.all(labels >= 0)
    key_overlap = contains(exact_keys(x), excluded_keys)
    id_overlap = np.isin(mm['id'], excluded_ids)
    eligible = ~(key_overlap | id_overlap)
    rng = np.random.default_rng(SAMPLE_SEED)
    chosen = np.concatenate([rng.permutation(np.flatnonzero(eligible & (labels == c)))[:CAP] for c in range(C)])
    jan = dict(X=x[chosen], y=labels[chosen], id=mm['id'][chosen], day=mm['day'][chosen],
               length=mm['length'][chosen], audit_cache_row=indices[chosen])
    assert np.bincount(jan['y'], minlength=C).min() >= 100
    assert not contains(exact_keys(jan['X']), excluded_keys).any()
    assert not np.isin(jan['id'], excluded_ids).any()
    # Sensitivity mask: equality group must be unique and nonconflicting in the
    # entire eligible month, not only the sampled rows.
    ei = np.flatnonzero(eligible)
    unique, _, jan_clean_info = curate(x[ei], labels[ei], mm['id'][ei])
    jan_clean_ids = mm['id'][ei][unique]
    jan_clean = np.isin(jan['id'], jan_clean_ids)
    eligible_support = np.bincount(labels[eligible], minlength=C)
    protocol = dict(created_utc=datetime.now(timezone.utc).isoformat(), purpose='Post-hoc same-month diagnostic; no training or model selection',
        cohort=COHORT, classes=classes, seeds=SEEDS, models=[f'M{i}' for i in range(6)], budget_per_class=200,
        january_sampling=dict(seed=SAMPLE_SEED, cap_per_class=CAP, selected_rows=len(chosen),
            eligible_rows=int(eligible.sum()), source_rows=len(indices), eligible_support=eligible_support.tolist(),
            selected_support=np.bincount(jan['y'], minlength=C).tolist(), selection_before_predictions=True),
        exclusions=ref_names, excluded_key_count=len(excluded_keys), excluded_source_ids=len(excluded_ids),
        january_excluded_by_input=int(key_overlap.sum()), january_excluded_by_id=int(id_overlap.sum()),
        actual_training_overlap=0, validation_and_development_overlap=0,
        prior_standardization=f'Row-normalize confusion then multiply each true-class row by 1/{C}; recompute F1. This is not the original natural-prior Macro-F1.',
        sensitivity='Repeat on unique nonconflicting PPI groups, with minimum-source-ID representatives in each full eligible month.',
        january_curation_sensitivity=jan_clean_info, january_dataset_sha256=None,
        core_source_sha256=frozen['core_source_sha256'], cache_sha256=prep['cache_sha256'],
        training_verification=str(train_path.relative_to(ROOT)), training_verification_sha256=digest(train_path),
        prior_evaluation_verification=list(dict.fromkeys(str(p.relative_to(ROOT)) for p in [ev_path, m0_path])),
        checkpoints={r['run']:r['checkpoint_sha256'] for r in train['records']},
        limitations=['January labels were already accessed for prior curation/service selection; this is not a pristine untouched test.',
            'Exclusion is relative to the five training seeds of this cohort/budget; some rows may have trained other cohort/budget models. Cohort-specific holdouts are not disjoint across all prior models.',
            'Same month may share collection days/hosts/sessions; exact PPI and ID disjointness does not prove session disjointness.',
            'Month gaps also change traffic mix within each service; the contrast does not identify time alone as a causal effect.',
            'January is sampled up to1000/class; model-seed SD is not a confidence interval or sampling uncertainty.'])
    dataset_path = OUT / 'january_holdout.npz'
    if dataset_path.exists():
        with np.load(dataset_path, allow_pickle=False) as old:
            for key,value in dict(**jan,unique_nonconflicting=jan_clean).items():
                assert np.array_equal(old[key],value), key
    else:
        save_npz(dataset_path, **jan, unique_nonconflicting=jan_clean)
    protocol['january_dataset_sha256'] = digest(dataset_path)
    # Do not silently change a previously frozen diagnostic sample/checkpoints.
    pp = OUT / 'protocol.json'
    if pp.exists():
        previous = json.loads(pp.read_text())
        for key in ['checkpoints', 'exclusions', 'january_sampling', 'core_source_sha256']:
            assert previous[key] == protocol[key], key
        protocol['created_utc'] = previous['created_utc']
    write_json(pp, protocol)
    print(json.dumps(dict(state='sample_frozen', n=len(chosen), support=protocol['january_sampling']['selected_support'], elapsed=time.perf_counter()-started)), flush=True)
    del x, mm, ppi, meta, labels, indices, references
    gc.collect()

    months = {}
    for month in ['202504', '202505']:
        d = read_split(COHORT, f'evaluation_{month}')
        mask = ~(contains(exact_keys(d['X']), excluded_keys) | np.isin(d['id'], excluded_ids))
        ii = np.flatnonzero(mask)
        unique, _, info = curate(d['X'][ii], d['y'][ii], d['id'][ii])
        clean_mask = np.zeros(len(mask), bool)
        clean_mask[ii[unique]] = True
        months[month] = dict(data=d, mask=mask, clean=clean_mask, curation=info)
    april_support = np.bincount(months['202504']['data']['y'][months['202504']['mask']], minlength=C)
    april_prior = april_support / april_support.sum()
    jan_features = statistics(jan['X'])[0]
    # A stratified20/class reference checks existing archived inference vs CPU.
    apr = months['202504']['data']
    parity_ids = np.concatenate([np.flatnonzero(apr['y'] == c)[:20] for c in range(C)])
    parity_features = statistics(apr['X'][parity_ids])[0]
    records, parity = [], []
    for r in train['records']:
        kind, seed = r['model'], r['seed']
        cp = ROOT / r['checkpoint']
        assert digest(cp) == r['checkpoint_sha256']
        tr = training_sets[seed]
        for field, key in [('train_ids_sha256', 'id'), ('train_input_sha256', 'X'), ('train_labels_sha256', 'y')]:
            assert r['context'][field] == hash_bytes(tr[key])
        if kind == 'M0':
            model = lgb.Booster(model_file=str(cp))
        else:
            model = make_model(kind, C, seed, cfg, load_pretrained=False)
            load_checkpoint(cp, model)
            model.eval()
        out = OUT / 'predictions' / r['run']
        out.mkdir(parents=True, exist_ok=True)
        past = {}
        for month, md in months.items():
            old = prior_records[kind, seed, month]
            assert old['checkpoint_sha256'] == r['checkpoint_sha256']
            path = ROOT / old['prediction_path']
            assert digest(path) == old['prediction_sha256']
            with np.load(path, allow_pickle=False) as z:
                p = dict(z)
            assert np.array_equal(p['id'], md['data']['id']) and np.array_equal(p['y'], md['data']['y'])
            past[month] = p
            for group, mask in [('nonoverlap', md['mask']), ('unique_nonconflicting', md['clean'])]:
                y, pred, lp = [p[k][mask] for k in ['y', 'predicted_label', 'true_log_probability']]
                records.append(dict(model=kind, seed=seed, month=month, group=group,
                    uniform=scores(y,pred,lp), april_prior=scores(y,pred,lp,april_prior),
                    original_all_macro_f1=old['groups']['all']['macro_f1'], source_prediction=old['prediction_path']))
        before = predict(kind, model, apr['X'][parity_ids], parity_features)
        expected = past['202504']
        err = float(np.max(np.abs(before[np.arange(len(parity_ids)), apr['y'][parity_ids]] - expected['true_log_probability'][parity_ids])))
        agreement = float(np.mean(before.argmax(1) == expected['predicted_label'][parity_ids]))
        parity.append(dict(model=kind, seed=seed, n=len(parity_ids), label_agreement=agreement, max_true_logp_absolute_error=err))
        assert agreement == 1 and err < .001, parity[-1]
        t = time.perf_counter()
        predpath = out / 'predictions.npz'
        if predpath.exists():
            prior_meta=json.loads((out/'metrics.json').read_text())
            assert prior_meta['checkpoint_sha256']==r['checkpoint_sha256']
            assert prior_meta['january_dataset_sha256']==digest(dataset_path)
            prior_jan=next(v for v in prior_meta['records']if v['month']=='202501')
            assert digest(predpath)==prior_jan['prediction_sha256']
            with np.load(predpath, allow_pickle=False) as z:
                p = dict(z)
            assert np.array_equal(p['id'],jan['id']) and np.array_equal(p['y'],jan['y'])
            pred,lp=p['predicted_label'],p['true_log_probability']
        else:
            logp = predict(kind, model, jan['X'], jan_features)
            pred = logp.argmax(1).astype('u1')
            lp = logp[np.arange(len(pred)), jan['y']]
            save_npz(predpath, id=jan['id'], y=jan['y'].astype('u1'), predicted_label=pred,
                     true_log_probability=lp, maximum_probability=np.exp(logp.max(1)))
        for group, mask in [('nonoverlap', np.ones(len(pred),bool)), ('unique_nonconflicting',jan_clean)]:
            records.append(dict(model=kind, seed=seed, month='202501',group=group,
                uniform=scores(jan['y'][mask],pred[mask],lp[mask]),
                april_prior=scores(jan['y'][mask],pred[mask],lp[mask],april_prior),
                original_all_macro_f1=None, source_prediction=str(predpath.relative_to(ROOT)), prediction_sha256=digest(predpath)))
        write_json(out / 'metrics.json', dict(checkpoint_sha256=r['checkpoint_sha256'], january_dataset_sha256=digest(dataset_path),
            records=[v for v in records if v['model']==kind and v['seed']==seed], parity=parity[-1]))
        write_json(OUT / 'status.json',dict(state='evaluating',completed=len(parity),planned=30,elapsed_seconds=time.perf_counter()-started))
        print(json.dumps(dict(run=r['run'],completed=len(parity),n=len(pred),inference_seconds=round(time.perf_counter()-t,2),elapsed=round(time.perf_counter()-started,2))),flush=True)
        del model,past
        gc.collect()
    aggregates=[]
    for group in ['nonoverlap','unique_nonconflicting']:
        for kind in [f'M{i}' for i in range(6)]:
            for month in ['202501','202504','202505']:
                rr=sorted([r for r in records if (r['group'],r['model'],r['month'])==(group,kind,month)],key=lambda r:r['seed'])
                assert len(rr)==5
                a=dict(group=group,model=kind,month=month,support=rr[0]['uniform']['support'],n=rr[0]['uniform']['n'])
                for scope in ['uniform','april_prior']:
                    for metric in ['macro_f1','macro_recall','accuracy']:
                        values=[r[scope][metric] for r in rr]
                        a[f'{scope}_{metric}']=dict(mean=float(np.mean(values)),std=float(np.std(values,ddof=1)),values=values)
                if month!='202501':a['original_all_macro_f1_mean']=float(np.mean([r['original_all_macro_f1']for r in rr]))
                aggregates.append(a)
    paired=[]
    for kind in [f'M{i}'for i in range(6)]:
        for month in ['202504','202505']:
            vals=[]
            for seed in SEEDS:
                v={r['month']:r['uniform']['macro_f1'] for r in records if r['group']=='nonoverlap' and r['model']==kind and r['seed']==seed}
                vals.append(v['202501']-v[month])
            paired.append(dict(model=kind,contrast=f'January_minus_{month}',values=vals,mean=float(np.mean(vals)),std=float(np.std(vals,ddof=1))))
    result=dict(completed=True,protocol_sha256=digest(pp),classes=classes,aggregates=aggregates,paired=paired,records=records,
        parity=parity,month_curation={m:md['curation']for m,md in months.items()},
        runtime=dict(device='local_cpu',threads=1,training_performed=False,python=platform.python_version(),platform=platform.platform(),
            packages={p:importlib.metadata.version(p)for p in ['torch','numpy','lightgbm','cesnet-models']},
            inference_batch_sizes=dict(M0=256,M1=1,M2=1,M3=256,M4=256,M5=256),
            script_sha256=digest(Path(__file__)),elapsed_seconds=time.perf_counter()-started))
    write_json(OUT/'results.json',result)
    with (OUT/'summary.csv').open('w',newline='')as f:
        w=csv.writer(f);w.writerow(['group','model','month','n','uniform_macro_f1_mean','uniform_macro_f1_std','macro_recall_mean','april_prior_macro_f1_mean'])
        for a in aggregates:w.writerow([a['group'],a['model'],a['month'],a['n'],a['uniform_macro_f1']['mean'],a['uniform_macro_f1']['std'],a['uniform_macro_recall']['mean'],a['april_prior_macro_f1']['mean']])
    write_json(OUT/'status.json',dict(state='completed',completed=30,planned=30,new_fits=0,elapsed_seconds=time.perf_counter()-started))
    print('COMPLETED',json.dumps([{k:a[k]for k in ['model','month','n','uniform_macro_f1']}for a in aggregates if a['group']=='nonoverlap']),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description='Existing200/class models only; no training.')
    parser.add_argument('--cohort',required=True,choices=['google_included20','non_google13'])
    args=parser.parse_args()
    COHORT=args.cohort
    C=len(load_config()['cohorts'][COHORT]['classes'])
    BASE=OLD/'main_recovered' if COHORT=='google_included20' else OLD/'continuation_recovered/nongoogle_n200'
    OUT=OUT/COHORT
    OUT.mkdir(exist_ok=True)
    run()
