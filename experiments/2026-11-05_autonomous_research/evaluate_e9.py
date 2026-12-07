"""Read-only E9 formal readout. No training, future selection, or implicit smoke admission.

Formal results are written only after recovered CUDA campaign identity is verified.
Preparation self-test uses a separate directory and cannot create formal results.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import hashlib
import importlib.util
import json
import math
import platform
import tempfile
import zipfile
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from evaluate_e2 import (read, sha, dump, load, csvsave, save_npz, absolute,
                         metrics, infer, from_cm, daily_cms)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = HERE / 'e9'
POINTS = [100, 250, 500, 1000, 2500, 5000, 7500, 10000]
SEEDS = [401, 402]
MONTHS = ['202501', '202504', '202505']
METHODS = ['teacher', 'ce', 'kd', 'public1nn', 'publiclinear']
METRICS = ['uniform_macro_f1', 'macro_f1', 'accuracy', 'balanced_accuracy', 'nll']
PAIRS = [('kd', 'ce'), ('teacher', 'kd'), ('public1nn', 'kd')]
FORMAL_SHA = '846f760f77a1239930072a45f6617ee1eceeed8323467aab530f67b35969a07b'
spec = importlib.util.spec_from_file_location('e9_readout_models', BASE / 'models.py')
models = importlib.util.module_from_spec(spec)
spec.loader.exec_module(models)


def utc(): return datetime.now(timezone.utc).isoformat()
def equal(a, b, message):
    if a != b: raise ValueError(message)
def semantic_sha(p): return hashlib.sha256(json.dumps(p, sort_keys=True).encode()).hexdigest()
def array_digest(a):
    a = np.ascontiguousarray(a)
    h = hashlib.sha256(str((a.dtype.str, a.shape)).encode())
    h.update(a.tobytes()); return h.hexdigest()
def state_digest(state):
    h = hashlib.sha256()
    for key, value in sorted(state.items()):
        h.update(key.encode()); h.update(str((value.dtype, tuple(value.shape))).encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
def nll_vector(y, z):
    z = z.astype('f8'); z -= z.max(1, keepdims=True)
    return np.log(np.exp(z).sum(1)) - z[np.arange(len(y)), y]
def checked_metrics(y, z=None, predicted=None):
    if z is not None and (z.shape != (len(y), 20) or not np.isfinite(z).all()):
        raise ValueError('Expected finite N x20 logits')
    p = z.argmax(1) if z is not None else predicted
    if p is None or p.shape != y.shape or not np.isin(p, np.arange(20)).all():
        raise ValueError('Invalid hard predictions')
    result = metrics(y.astype('i8'), z, predicted=p.astype('i8'))
    from sklearn.metrics import f1_score
    count = np.bincount(y, minlength=20)
    for key, weights in [('macro_f1', None), ('uniform_macro_f1', 1. / count[y])]:
        independent = f1_score(y, p, labels=np.arange(20), average='macro', sample_weight=weights, zero_division=0)
        if not np.isclose(independent, result[key], atol=1e-12, rtol=0):
            raise ValueError('Independent F1 mismatch: ' + key)
    if z is not None:
        independent = float(torch.nn.functional.cross_entropy(torch.tensor(z, dtype=torch.float64), torch.tensor(y, dtype=torch.long)))
        if not np.isclose(independent, result['nll'], atol=1e-10, rtol=0):
            raise ValueError('Independent NLL mismatch')
    return result


def canonical_protocol():
    equal(sha(BASE / 'protocol.json'), FORMAL_SHA, 'Canonical formal protocol changed')
    p = read(BASE / 'protocol.json')
    equal(read(BASE / 'verification.json')['formal_protocol_sha256'], FORMAL_SHA, 'Preparation identity changed')
    equal(set((j['variant'], j['seed']) for j in p['jobs']),
          set((v, s) for v in ['teacher', 'ce', 'kd'] for s in SEEDS), 'Expected exact3conditions x2seeds')
    equal(len(p['jobs']), 6, 'Duplicate/extra E9 jobs')
    for job in p['jobs']:
        for k, v in dict(max_updates=10000, warmup_updates=500, batch_size=128,
                         evaluation_updates=POINTS, checkpoint_updates=POINTS,
                         selection_metric='uniform_macro_f1', jitter=True,
                         gamma=1., alpha=.5, temperature=1., label_smoothing=0., weight_decay=.0001).items():
            equal(job[k], v, 'Not the formal E9 recipe: ' + k)
        equal(job['id'], f"e9_{job['variant']}_s{job['seed']}", 'Nonformal job ID')
        equal(job['lr'], .0001 if job['variant'] == 'teacher' else .003, 'Unexpected LR')
    if p.get('allow_cpu_smoke', False): raise ValueError('Smoke protocol rejected')
    for name, digest in p['expected_sha256'].items():
        equal(sha(BASE / name), digest, 'Frozen E9 input/source changed: ' + name)
    return p


def admit_campaign(root, p):
    equal(read(root / 'protocol_snapshot.json'), p, 'Recovered protocol is not exact formal E9; smoke/preflight rejected')
    identity = read(root / 'campaign_identity.json')
    equal(identity, dict(protocol_file_sha256=FORMAL_SHA,
                        code_hashes={n: sha(BASE / n) for n in ['models.py', 'train_campaign.py']},
                        device_type='cuda'), 'Recovered campaign is not the frozen CUDA source/protocol')
    env = read(root / 'environment.json')
    equal(env['device'], 'cuda', 'CPU/preflight environment rejected')
    equal(env['protocol_file_sha256'], FORMAL_SHA, 'Remote environment protocol differs')
    if not any(name in (env.get('cuda_name') or '') for name in p['allowed_cuda_names']):
        raise ValueError('Missing/unauthorized real remote GPU name')
    # Resume sessions are additional actual evidence, never synthesized from local environment.
    envpaths = [root / 'environment.json'] + sorted(root.glob('environment_resume_*.json'))
    for path in envpaths:
        e = read(path)
        equal(e['device'], 'cuda', 'NonCUDA resume'); equal(e['protocol_file_sha256'], FORMAL_SHA, 'Resume protocol differs')
        if not any(name in (e.get('cuda_name') or '') for name in p['allowed_cuda_names']):
            raise ValueError('Unauthorized resume GPU')
    stable = {str(path.relative_to(root)): sha(path) for path in
              [root / 'protocol_snapshot.json', root / 'campaign_identity.json', root / 'environment.json']}
    return stable, {str(path.relative_to(root)): sha(path) for path in envpaths}


def source_specs(full_march):
    specs = {'validation785': dict(source=str(BASE / 'inputs/validation785.npz'),
                                   sha256=sha(BASE / 'inputs/validation785.npz'))}
    for item in read(HERE / 'inputs/evaluation_days_manifest.json')['artifacts']:
        pop = Path(item['path']).stem.split('_')[1]
        if pop in MONTHS:
            specs[pop] = dict(source=str(ROOT / item['source']), sha256=item['source_sha256'],
                              day_source=str(HERE / 'inputs' / item['path']), day_sha256=item['sha256'])
    equal(set(specs), {'validation785', *MONTHS}, 'Missing monthly sources')
    if full_march:
        fp = read(HERE / 'frozen_update/protocol.json')['populations']['march_late_validation']
        specs['march_full55089'] = dict(source=str(HERE / fp['source']), sha256=fp['sha256'])
    return specs


def dataset(spec):
    equal(sha(spec['source']), spec['sha256'], 'Query source changed')
    d = load(spec['source'])
    if 'day_source' in spec:
        equal(sha(spec['day_source']), spec['day_sha256'], 'Day sidecar changed')
        days = load(spec['day_source'])
        if not np.array_equal(days['id'], d['id']): raise ValueError('Day/source row order differs')
        d['day'] = days['day']
    if d['X'].dtype != np.float32 or d['X'].shape != (len(d['y']), 3, 30) or not np.isfinite(d['X']).all():
        raise ValueError('Invalid canonical query input')
    if len(np.unique(d['id'])) != len(d['id']) or not np.isin(d['y'], np.arange(20)).all():
        raise ValueError('Invalid query ID/label')
    return d


def row_keys(x):
    a = np.ascontiguousarray(x).reshape(len(x), -1)
    return a.view(np.dtype((np.void, a.dtype.itemsize * a.shape[1]))).reshape(-1)


def subset_indices(source_ids, target_ids):
    order = np.argsort(source_ids); pos = np.searchsorted(source_ids[order], target_ids)
    if np.any(pos >= len(order)) or not np.array_equal(source_ids[order[pos]], target_ids):
        raise ValueError('Target IDs not present in baseline/full population')
    return order[pos]


def fit_directory(root, name):
    options = [root / name, root / 'jobdirs' / name]
    existing = [p for p in options if p.is_dir()]
    if len(existing) > 1: raise ValueError('Ambiguous recovered job directories')
    return existing[0] if existing else options[0]


def checkpoint(path):
    cp = torch.load(path, map_location='cpu', weights_only=True)
    if not cp.get('model') or any(not torch.isfinite(v).all() for v in cp['model'].values()):
        raise ValueError('Invalid/nonfinite checkpoint: ' + str(path))
    return cp


def load_model(cp, variant):
    model = models.Teacher(20) if variant == 'teacher' else models.Student(20)
    model.load_state_dict(cp['model'], strict=True)
    return model.eval().requires_grad_(False)


def check_gpu_predictions(fit, name, data, stored_metrics):
    a = load(fit / (name + '_predictions.npz'))
    if not np.array_equal(a['id'], data['id']) or not np.array_equal(a['y'], data['y']):
        raise ValueError('Stored GPU row identity differs: ' + name)
    r = checked_metrics(a['y'], a['logits'])
    for k, other in [('uniform_macro_f1', 'uniform_macro_f1'), ('macro_f1', 'macro_f1'),
                     ('accuracy', 'accuracy'), ('nll', 'gt_cross_entropy')]:
        if not np.isclose(r[k], stored_metrics[other], atol=2e-5 if k == 'nll' else 1e-12, rtol=0):
            raise ValueError('GPU metric not reproducible: ' + name + '/' + k)
    return r


def audit_fit(root, fit, job, p):
    m = read(fit / 'metrics.json'); ident = m['identity']
    equal(m['completed'], True, 'Partial fit rejected'); equal(m['completed_updates'], 10000, 'Incomplete update budget')
    equal(ident, read(fit / 'identity.json'), 'Metrics/identity file differ')
    equal(ident['job'], job, 'Recovered job differs'); equal(ident['classes'], p['classes'], 'Class order differs')
    equal(ident['device_type'], 'cuda', 'Fit was not CUDA formal training')
    equal(ident['parameters'], 695593 if job['variant'] == 'teacher' else 32956, 'Model parameter count differs')
    equal(ident['protocol_sha256'], semantic_sha(p), 'Fit semantic protocol differs')
    equal(ident['code_hashes'], {n: sha(BASE / n) for n in ['train_campaign.py', 'models.py']}, 'Fit source differs')
    train, val = load(BASE / job['train_path']), load(BASE / job['validation_path'])
    equal((len(train['y']), len(val['y'])), (3847, 785), 'Wrong direct label population')
    equal(ident['train_file_sha256'], sha(BASE / job['train_path']), 'Train file differs')
    equal(ident['validation_file_sha256'], sha(BASE / job['validation_path']), 'Validation file differs')
    hashes = dict(training_id_sha256=array_digest(train['id']), training_ppi_sha256=array_digest(train['X']),
                  training_y_sha256=array_digest(train['y']), validation_id_sha256=array_digest(val['id']))
    for key, value in hashes.items(): equal(ident[key], value, 'Train/val arrays differ: ' + key)
    equal(ident['training_rows'], 3847, 'Metadata train rows differ'); equal(ident['validation_rows'], 785, 'Metadata val rows differ')
    if np.intersect1d(train['id'], val['id']).size or np.intersect1d(row_keys(train['X']), row_keys(val['X'])).size:
        raise ValueError('Training/selection ID or canonical PPI overlap')
    counts = np.bincount(train['y'], minlength=20); weights = counts.astype('f8') ** -1; weights = (weights / weights.mean()).astype('f4')
    equal(ident['training_class_counts'], counts.tolist(), 'Class counts differ')
    if not np.array_equal(np.asarray(ident['training_class_weights'], dtype='f4'), weights): raise ValueError('Loss weights differ')
    # Recovered archive manifest is required; an outer archive is checked additionally when retained.
    inner = read(fit / 'file_hashes.json')
    for name, digest in inner.items(): equal(sha(fit / name), digest, 'Archive inner hash differs: ' + name)
    for name, digest in m['artifact_sha256'].items(): equal(sha(fit / name), digest, 'Fit artifact hash differs: ' + name)
    archive = fit.with_suffix('.zip'); outer_checked = False
    if archive.exists():
        outer = read(archive.with_suffix('.zip.json'))
        equal(sha(archive), outer['sha256'], 'Outer archive SHA differs'); equal(archive.stat().st_size, outer['bytes'], 'Outer archive size differs')
        with zipfile.ZipFile(archive) as z:
            if z.testzip() is not None: raise ValueError('Recovered archive CRC failure')
        outer_checked = True
    initial = checkpoint(fit / 'initial.pt'); equal(initial['meta'], ident, 'Initial checkpoint metadata differs')
    equal(state_digest(initial['model']), job['expected_initial_state_sha256'], 'Initial state differs from preparation')
    equal(ident['initial_state_sha256'], job['expected_initial_state_sha256'], 'Initial hash metadata differs')
    bn = {k: v for k, v in initial['model'].items() if k.endswith(('running_mean', 'running_var', 'num_batches_tracked'))}
    fresh_public = None
    if job['variant'] == 'teacher':
        equal(ident['pretrained_file']['sha256'], sha(BASE / job['pretrained_path']), 'Public pretraining source differs')
        fresh = models.make_teacher(20, job['seed'], BASE / job['pretrained_path'])
        equal(state_digest(fresh.state_dict()), state_digest(initial['model']), 'Teacher was not fresh public initialized')
        fresh_public = dict(exact_initial_state=True, public_file_sha256=sha(BASE / job['pretrained_path']),
                            backbone_tensors=sum(k.startswith('backbone.') for k in initial['model']), bn_buffers=len(bn))
        del fresh
    else:
        equal(ident['initial_file']['sha256'], sha(BASE / job['initial_checkpoint']), 'Student initial file differs')
        source = checkpoint(BASE / job['initial_checkpoint'])
        equal(state_digest(source['model']), state_digest(initial['model']), 'Student initial state not paired source')
    history = read(fit / 'history.json'); equal([h['updates'] for h in history], POINTS, 'Not exactly8 actual stored validation checks')
    equal(sorted(x.name for x in fit.glob('update_*.pt')), sorted(f'update_{u:07d}.pt' for u in POINTS),
          'Recovered candidate set is not exactly8 frozen checkpoints')
    selected = max(history, key=lambda h: (h['validation']['uniform_macro_f1'], -h['validation']['gt_cross_entropy'], -h['updates']))
    equal(selected['updates'], m['selected_updates'], 'Selection key differs from uniformF1/CE/earlier update')
    for key in ['uniform_macro_f1', 'macro_f1', 'accuracy', 'gt_cross_entropy']:
        if not np.isclose(selected['validation'][key], m['validation'][key], atol=2e-5 if key == 'gt_cross_entropy' else 1e-12, rtol=0):
            raise ValueError('Selected history metric differs from final GPU readout: ' + key)
    candidates = []
    for h in history:
        u = h['updates']; cp = checkpoint(fit / f'update_{u:07d}.pt')
        equal(cp['meta'], ident, 'Candidate checkpoint metadata differs'); equal(cp['updates'], u, 'Candidate update differs')
        factor = (u + 1) / 500 if u < 500 else .5 * (1 + math.cos(math.pi * (u - 500) / 9500))
        if not np.isclose(h['lr'], job['lr'] * factor, atol=1e-12, rtol=1e-9): raise ValueError('Candidate LR differs')
        if bn and any(not torch.equal(v, cp['model'][k]) for k, v in bn.items()): raise ValueError('Teacher BN buffers changed')
        candidates.append(dict(updates=u, checkpoint_sha256=sha(fit / f'update_{u:07d}.pt'), state_sha256=state_digest(cp['model']),
                               validation=h['validation'], lr=h['lr']))
    best = checkpoint(fit / 'best.pt'); last = checkpoint(fit / 'last.pt'); resume = checkpoint(fit / 'resume.pt')
    for cp in [best, last, resume]: equal(cp['meta'], ident, 'Checkpoint identity differs')
    equal(best['updates'], m['selected_updates'], 'Best checkpoint update differs')
    equal(state_digest(best['model']), candidates[POINTS.index(m['selected_updates'])]['state_sha256'], 'Best state differs from selected candidate')
    for cp in [last, resume]: equal(cp['updates'], 10000, 'Final state not completed10000')
    equal(state_digest(last['model']), state_digest(resume['model']), 'Last/resume state differs')
    passes, remainder = divmod(10000, math.ceil(3847 / 128)); examples = passes * 3847 + remainder * 128
    equal(m['examples_seen'], examples, 'Completed example count differs'); equal(m['completed_passes'], passes, 'Pass count differs')
    equal(resume['cursor']['examples_seen'], examples, 'Resume example count differs')
    equal(resume['cursor']['pass_index'], passes, 'Resume permutation pass differs')
    equal(resume['cursor']['next_batch'], remainder, 'Resume permutation cursor differs')
    equal(resume['history'], history, 'Resume history differs'); equal(tuple(resume['best_key']),
        (selected['validation']['uniform_macro_f1'], -selected['validation']['gt_cross_entropy'], -selected['updates']), 'Resume selection key differs')
    if not isinstance(resume['rng_augmentation'], torch.Tensor) or not len(resume['rng_cuda']): raise ValueError('Missing actual RNG evidence')
    teacher = ident['teacher']
    if job['variant'] == 'kd':
        tf = fit_directory(root, job['teacher_job']); tm = read(tf / 'metrics.json'); tcp = checkpoint(tf / 'best.pt')
        equal(tm['completed'], True, 'KD teacher incomplete'); equal(tm['completed_updates'], 10000, 'KD teacher budget incomplete')
        equal(teacher['sha256'], sha(tf / 'best.pt'), 'KD selected teacher hash differs')
        equal(teacher['completion_sha256'], sha(tf / 'metrics.json'), 'KD teacher completion hash differs')
        equal(teacher['original_meta'], tcp['meta'], 'KD teacher metadata differs')
        equal(tm['identity'], tcp['meta'], 'Teacher completion/checkpoint metadata differs')
        equal(teacher['selected_updates'], tm['selected_updates'], 'KD teacher selected update differs')
        equal(tcp['updates'], tm['selected_updates'], 'Teacher checkpoint update differs')
        equal(tcp['meta']['protocol_sha256'], semantic_sha(p), 'KD teacher protocol differs')
        equal(tcp['meta']['job']['seed'], job['seed'], 'KD teacher seed differs')
        for key, value in hashes.items(): equal(tcp['meta'][key], value, 'KD teacher support/validation differs')
    else: equal(teacher, None, 'Unexpected teacher metadata')
    gv = check_gpu_predictions(fit, 'validation', val, m['validation'])
    gt = check_gpu_predictions(fit, 'training', train, m['training'])
    return load_model(best, job['variant']), dict(job=job['id'], variant=job['variant'], seed=job['seed'],
        selected_updates=m['selected_updates'], completed_updates=10000, examples_seen=examples,
        checkpoint_sha256=sha(fit / 'best.pt'), metrics_sha256=sha(fit / 'metrics.json'),
        archive_inner_hash_count=len(inner), outer_sha_crc_checked=outer_checked,
        fit_artifact_hash_count=len(m['artifact_sha256']), training_validation_hashes=hashes,
        initial_state_sha256=state_digest(initial['model']), fresh_public=fresh_public,
        fixed_bn_buffers=len(bn), stored_validation_checks=8, candidate_checkpoints=candidates,
        selection_key_verified=True, gpu_validation_recomputed=gv, gpu_training_recomputed=gt,
        rng_augmentation_final_sha256=array_digest(resume['rng_augmentation'].numpy()),
        rng_cpu_final_sha256=array_digest(resume['rng_cpu'].numpy()),
        rng_note='Runner source+seed scheme and actual final states archived; per-update random views were not logged.',
        fit_seconds=m['elapsed_seconds'], all_checks_passed=True)


def baseline_sources():
    files = {}
    for seed in SEEDS:
        for pop in ['march_late_validation'] + MONTHS:
            for method in ['1nn', 'linear']:
                folder = HERE / 'frozen_update/predictions' / f'e2_march_s{seed}' / pop / method
                for name in ['metrics.json', 'predictions.npz']: files[str(folder / name)] = sha(folder / name)
    files[str(HERE / 'frozen_update/protocol.json')] = sha(HERE / 'frozen_update/protocol.json')
    return files


def bind_plan(root, out, p, specs, campaign, args):
    identity = dict(checkpoint_dir=str(root), protocol_sha256=FORMAL_SHA, recovered_metadata_sha256=campaign,
        executable_sources={str(x): sha(x) for x in [Path(__file__), HERE / 'evaluate_e2.py', BASE / 'models.py']},
        query_sources=specs, baseline_sources_sha256=baseline_sources(), class_order=p['classes'],
        inference=dict(device='cpu', dtype='float32', threads=2, interop_threads=1, nnpack=False, batch=512),
        bootstrap=dict(draws=args.bootstrap, seed=2026110509, unit='stored source local-day cluster',
                       fit_seeds=SEEDS, paired=True, seed_resampling=False),
        full_march_diagnostic=args.full_march_diagnostic,
        selection='Frozen before readout:785 validation uniform F1, tie lower GPU CE, then earlier update;8 candidates only',
        label_accounting=read(BASE / 'inputs/manifest.json')['label_accounting'],
        limits=['Monthly readouts already examined historically; this is not blind confirmation.',
                'Direct4632 labels excludes label-dependent curation, prior development, and public pretraining.',
                'Teacher8 plusKD8 selections versusCE8; same labels do not equal model-selection freedom.',
                'One public-pretrained full-finetune/LD recipe cannot establish failure of pretraining in general.'],
        local_environment=dict(torch=str(torch.__version__), numpy=str(np.__version__), python=platform.python_version(), platform=platform.platform()))
    if out.exists():
        if not args.resume: raise FileExistsError('Output exists; use --resume for exact identity')
        equal(read(out / 'evaluation_plan.json')['identity'], identity, 'Existing evaluation identity changed')
    else:
        if args.resume: raise FileNotFoundError('--resume requires existing evaluation output')
        out.mkdir(parents=True); dump(out / 'evaluation_plan.json', dict(created_utc=utc(), identity=identity))
        (out / 'executed_evaluate_e9.py').write_bytes(Path(__file__).read_bytes())
    return sha(out / 'evaluation_plan.json')


def save_readout(dest, d, p, metadata, z=None, predicted=None):
    score = checked_metrics(d['y'], z, predicted); pred = z.argmax(1) if z is not None else predicted
    a = dict(id=d['id'], y=d['y'], day=d['day'], predicted_label=pred.astype('u1'))
    if z is not None: a['logits'] = z
    save_npz(dest / 'predictions.npz', **a)
    dump(dest / 'metrics.json', dict(**metadata, **score, nll_available=z is not None,
                                   prediction_sha256=sha(dest / 'predictions.npz')))
    cm = np.asarray(score['confusion']); losses = nll_vector(d['y'], z) if z is not None else None
    classes, fps = [], []
    for i, name in enumerate(p['classes']):
        mask = d['y'] == i
        classes.append(dict(service=name, support=int(mask.sum()), precision=score['precision'][i], recall=score['recall'][i],
            natural_f1=score['per_class_f1'][i], uniform_f1=score['per_class_uniform_f1'][i],
            nll=float(losses[mask].mean()) if losses is not None and mask.any() else None,
            false_positive=int(cm[:, i].sum() - cm[i, i]), false_negative=int(cm[i].sum() - cm[i, i])))
        for j, true in enumerate(p['classes']):
            if i != j: fps.append(dict(predicted_service=name, true_service=true, false_positives=int(cm[j, i])))
    csvsave(dest / 'classes.csv', classes); csvsave(dest / 'false_positive_sources.csv', fps)
    return score


def full_march_check(d, val, p):
    equal(len(d['y']), 55089, 'Original March full population differs')
    ix = subset_indices(d['id'], val['id'])
    for key in ['X', 'y', 'day']:
        if not np.array_equal(d[key][ix], val[key]): raise ValueError('Small/full March subset differs: ' + key)
    for job in p['jobs']:
        train = load(BASE / job['train_path'])
        if np.intersect1d(d['id'], train['id']).size or np.intersect1d(row_keys(d['X']), row_keys(train['X'])).size:
            raise ValueError('Full March diagnostic overlaps training ID/PPI')
    remaining = ~np.isin(d['id'], val['id']); equal(int(remaining.sum()), 54304, 'Wrong remaining March rows')
    return remaining


def evaluate_fit(root, fit, job, p, specs, out, plan_sha):
    dest = out / 'jobs' / job['id']; model, audit = audit_fit(root, fit, job, p)
    if dest.exists():
        if not (dest / 'completion.json').exists(): raise FileExistsError('Partial output requires review/new output: ' + str(dest))
        done = read(dest / 'completion.json'); equal(done['plan_sha256'], plan_sha, 'Job plan changed')
        equal(done['checkpoint_sha256'], audit['checkpoint_sha256'], 'Job checkpoint changed')
        for name, digest in done['artifacts'].items(): equal(sha(dest / name), digest, 'Existing output changed')
        return
    dest.mkdir(parents=True); dump(dest / 'audit.json', audit)
    val = dataset(specs['validation785'])
    for pop, source in specs.items():
        d = val if pop == 'validation785' else dataset(source)
        remaining = full_march_check(d, val, p) if pop == 'march_full55089' else None
        z = infer(model, d['X'])
        meta = dict(job=job['id'], method=job['variant'], seed=job['seed'], population=pop,
                    checkpoint_sha256=audit['checkpoint_sha256'], input_sha256=source['sha256'], selection_used=pop == 'validation785')
        score = save_readout(dest / pop, d, p, meta, z=z)
        if pop == 'validation785':
            gpu = load(fit / 'validation_predictions.npz'); delta = np.abs(z.astype('f8') - gpu['logits'].astype('f8'))
            old = audit['gpu_validation_recomputed']; disagreements = int((z.argmax(1) != gpu['logits'].argmax(1)).sum())
            dump(dest / 'parity.json', dict(n=785, gpu_torch_version=read(fit / 'identity.json')['torch_version'],
                cpu_torch_version=str(torch.__version__), all_logits_finite=True, argmax_disagreements=disagreements,
                max_abs_logit_difference=float(delta.max()), mean_abs_logit_difference=float(delta.mean()),
                review_required=bool(disagreements or delta.max() > 1e-3),
                metric_differences={k: score[k] - old[k] for k in METRICS},
                note='Original GPU-selected checkpoint retained regardless of CPU parity; no reselection.'))
        if remaining is not None:
            rd = {k: v[remaining] for k, v in d.items()}
            save_readout(dest / 'march_remaining54304', rd, p,
                dict(**{**meta, 'population': 'march_remaining54304', 'selection_used': False},
                     diagnostic='Full55089 minus selected785; training ID/PPI disjoint; historically observed development population'), z=z[remaining])
        print(json.dumps(dict(job=job['id'], population=pop, uniform_macro_f1=score['uniform_macro_f1'])), flush=True)
    dump(dest / 'completion.json', dict(completed_utc=utc(), plan_sha256=plan_sha, checkpoint_sha256=audit['checkpoint_sha256'],
        artifacts={str(x.relative_to(dest)): sha(x) for x in dest.rglob('*') if x.is_file()}))


def evaluate_baselines(p, specs, out, plan_sha):
    for seed in SEEDS:
        for method, oldmethod in [('public1nn', '1nn'), ('publiclinear', 'linear')]:
            dest = out / 'baselines' / f'{method}_s{seed}'
            if (dest / 'completion.json').exists():
                done = read(dest / 'completion.json'); equal(done['plan_sha256'], plan_sha, 'Baseline plan changed')
                for name, digest in done['artifacts'].items(): equal(sha(dest / name), digest, 'Baseline output changed')
                continue
            if dest.exists(): raise FileExistsError('Partial baseline output requires review/new output')
            for pop, source in specs.items():
                original = 'march_late_validation' if pop in ['validation785', 'march_full55089'] else pop
                folder = HERE / 'frozen_update/predictions' / f'e2_march_s{seed}' / original / oldmethod
                meta = read(folder / 'metrics.json'); a = load(folder / 'predictions.npz'); d = dataset(source)
                equal(sha(folder / 'predictions.npz'), meta['predictions_sha256'], 'E4 baseline prediction hash differs')
                equal(meta['protocol_sha256'], sha(HERE / 'frozen_update/protocol.json'), 'E4 baseline protocol differs')
                equal(meta['support_source_sha256'], sha(BASE / f'inputs/march_s{seed}.npz'), 'E4 support is not same3847')
                expected_query = read(HERE / 'frozen_update/protocol.json')['populations'][original]['sha256']
                equal(meta['query_source_sha256'], expected_query, 'E4 query source differs')
                original_score = checked_metrics(a['y'], predicted=a['predicted_label'])
                for key in METRICS[:-1]:
                    if not np.isclose(original_score[key], meta[key], atol=1e-12, rtol=0): raise ValueError('E4 metric does not reproduce')
                ix = subset_indices(a['id'], d['id'])
                if not np.array_equal(a['y'][ix], d['y']): raise ValueError('E4 baseline labels differ')
                pred = a['predicted_label'][ix]
                if pop == 'validation785' and method == 'public1nn':
                    prepared = load(BASE / f'inputs/E4_public1nn_validation785_s{seed}.npz')
                    for key, value in [('id', d['id']), ('y', d['y']), ('predicted_label', pred)]:
                        if not np.array_equal(prepared[key], value): raise ValueError('Prepared785 E4 subset differs')
                info = dict(method=method, seed=seed, population=pop, source_prediction_sha256=sha(folder / 'predictions.npz'),
                            support_sha256=meta['support_source_sha256'], selection_used=False,
                            note='Verified fixed E4 predictions reused; no refit or hyperparameter choice; NLL unavailable for hard-label cache')
                save_readout(dest / pop, d, p, info, predicted=pred)
                if pop == 'march_full55089':
                    remaining = full_march_check(d, dataset(specs['validation785']), p)
                    save_readout(dest / 'march_remaining54304', {k: v[remaining] for k, v in d.items()}, p,
                                 {**info, 'population': 'march_remaining54304'}, predicted=pred[remaining])
            dump(dest / 'completion.json', dict(plan_sha256=plan_sha, artifacts={str(x.relative_to(dest)): sha(x) for x in dest.rglob('*') if x.is_file()}))


def summarize(p, specs, out, draws):
    if not all((out / 'jobs' / j['id'] / 'completion.json').exists() for j in p['jobs']): return False
    if (out / 'summary.json').exists():
        for name, digest in read(out / 'summary_completion.json')['artifacts'].items():
            equal(sha(out / name), digest, 'Existing aggregate artifact changed')
        return True
    pops = list(specs) + (['march_remaining54304'] if 'march_full55089' in specs else [])
    arrays, scores, audits, parities = {}, {}, {}, []
    for method in METHODS:
        for seed in SEEDS:
            folder = out / ('jobs' if method in ['teacher', 'ce', 'kd'] else 'baselines') / (f'e9_{method}_s{seed}' if method in ['teacher', 'ce', 'kd'] else f'{method}_s{seed}')
            done = read(folder / 'completion.json')
            for name, digest in done['artifacts'].items(): equal(sha(folder / name), digest, 'Summary input changed')
            if method in ['teacher', 'ce', 'kd']:
                audits[method, seed] = read(folder / 'audit.json'); parities.append(dict(job=f'e9_{method}_s{seed}', **read(folder / 'parity.json')))
            for pop in pops:
                a = load(folder / pop / 'predictions.npz'); r = checked_metrics(a['y'], a.get('logits'), a['predicted_label'])
                stored = read(folder / pop / 'metrics.json')
                for k in r:
                    if k in METRICS and not np.isclose(r[k], stored[k], atol=1e-12, rtol=0): raise ValueError('Final metrics changed')
                arrays[method, seed, pop] = a; scores[method, seed, pop] = r
    paired_rng = []
    for seed in SEEDS:
        ca, ka = audits['ce', seed], audits['kd', seed]
        for key in ['initial_state_sha256', 'training_validation_hashes', 'rng_augmentation_final_sha256', 'rng_cpu_final_sha256']:
            equal(ca[key], ka[key], 'CE/KD initial/data/RNG pairing differs: ' + key)
        paired_rng.append(dict(seed=seed, exact_initial_data_final_augmentation_cpu_rng_pairing=True))
    aggregate, contrasts, classdiff, boot = [], [], [], []
    for method in METHODS:
        for pop in pops:
            row = dict(method=method, population=pop, n=scores[method, SEEDS[0], pop]['n'])
            for k in METRICS:
                vals = [scores[method, s, pop].get(k) for s in SEEDS]
                row[k + '_mean'] = float(np.mean(vals)) if None not in vals else None
                row[k + '_sd'] = float(np.std(vals, ddof=1)) if None not in vals else None
            aggregate.append(row)
    for pop in pops:
        ref = arrays['ce', 401, pop]; y = ref['y']; days, di = np.unique(ref['day'], return_inverse=True)
        rng = np.random.default_rng(np.random.SeedSequence([2026110509, int(pop) if pop.isdigit() else sum(pop.encode())]))
        weights = rng.multinomial(len(days), np.ones(len(days)) / len(days), size=draws); cache = {}
        for method in METHODS:
            for seed in SEEDS:
                a = arrays[method, seed, pop]
                for key in ['id', 'y', 'day']:
                    if not np.array_equal(a[key], ref[key]): raise ValueError('Paired rows/dates differ')
                _, cm = daily_cms(y, a['predicted_label'], a['day']); v = from_cm(np.tensordot(weights, cm, axes=(1, 0)))
                if 'logits' in a:
                    dayloss = np.bincount(di, weights=nll_vector(y, a['logits']), minlength=len(days)); dayn = np.bincount(di)
                    v['nll'] = (weights @ dayloss) / (weights @ dayn)
                cache[method, seed] = v
        for aa, bb in PAIRS:
            label = aa + '_minus_' + bb
            for seed in SEEDS:
                a, b = arrays[aa, seed, pop], arrays[bb, seed, pop]
                gain = (a['predicted_label'] == y) & (b['predicted_label'] != y)
                harm = (a['predicted_label'] != y) & (b['predicted_label'] == y)
                sa, sb = scores[aa, seed, pop], scores[bb, seed, pop]
                available = [k for k in METRICS if k in sa and k in sb]
                contrasts.append(dict(comparison=label, seed=seed, population=pop, gained=int(gain.sum()), harmed=int(harm.sum()),
                                      **{k + '_difference': sa[k] - sb[k] for k in available}))
                for i, name in enumerate(p['classes']):
                    mask = y == i; ca, cb = np.asarray(sa['confusion']), np.asarray(sb['confusion'])
                    classdiff.append(dict(comparison=label, seed=seed, population=pop, service=name, support=int(mask.sum()),
                        gained=int((gain & mask).sum()), harmed=int((harm & mask).sum()),
                        natural_f1_difference=sa['per_class_f1'][i] - sb['per_class_f1'][i],
                        uniform_f1_difference=sa['per_class_uniform_f1'][i] - sb['per_class_uniform_f1'][i],
                        false_positive_difference=int(ca[:, i].sum() - ca[i, i] - cb[:, i].sum() + cb[i, i])))
            for k in available:
                delta = np.mean([cache[aa, s][k] - cache[bb, s][k] for s in SEEDS], axis=0)
                point = [scores[aa, s, pop][k] - scores[bb, s, pop][k] for s in SEEDS]; lo, hi = np.quantile(delta, [.025, .975])
                boot.append(dict(population=pop, comparison=label, metric=k, mean_difference=float(np.mean(point)),
                    low95=float(lo), high95=float(hi), seed401_difference=float(point[0]), seed402_difference=float(point[1]),
                    days=len(days), draws=draws, units='nats' if k == 'nll' else 'fraction',
                    limitation='Conditional on2 fixed fitted seeds and observed stored local-days; seeds not resampled; no future-domain or multiple-comparison coverage'))
    train_ids = [load(BASE / f'inputs/march_s{s}.npz')['id'] for s in SEEDS]
    val_ids = load(BASE / 'inputs/validation785.npz')['id']
    accounting = dict(per_seed_training=3847, common_selection=785, per_seed_direct=4632,
        two_seed_training_id_union=int(len(np.unique(np.concatenate(train_ids)))),
        two_seed_direct_id_union=int(len(np.unique(np.concatenate(train_ids + [val_ids])))),
        prior_public_pretraining_and_label_dependent_curation_and_development_excluded=True,
        teacher_and_kd_candidate_selections=16, ce_candidate_selections=8,
        note='Two-seed union is unique source-ID accounting, not an independently isolated total annotation-budget claim.')
    csvsave(out / 'aggregate.csv', aggregate); csvsave(out / 'paired_differences.csv', contrasts)
    csvsave(out / 'paired_class_differences.csv', classdiff); csvsave(out / 'paired_day_bootstrap.csv', boot)
    dump(out / 'summary.json', dict(completed_utc=utc(), formal_completed_fits=6, aggregate=aggregate, contrasts=contrasts,
        day_bootstrap=boot, parity=parities, backend_review_required=any(a['review_required'] for a in parities),
        paired_rng=paired_rng, label_accounting=accounting, limitations=read(out / 'evaluation_plan.json')['identity']['limits'],
        diagnostic_note='Full March and remaining54304 are descriptive only, selection never changed.' if len(pops) > 4 else None))
    dump(out / 'summary_completion.json', dict(artifacts={name: sha(out / name) for name in
        ['summary.json', 'aggregate.csv', 'paired_differences.csv', 'paired_class_differences.csv', 'paired_day_bootstrap.csv']}))
    return True


def self_test(out):
    if out.exists(): raise FileExistsError('Self-test output exists; use a fresh preparation directory')
    p = canonical_protocol(); d = dataset(source_specs(False)['validation785'])
    manifest = read(BASE / 'inputs/manifest.json')
    for seed in SEEDS:
        train = load(BASE / f'inputs/march_s{seed}.npz')
        for key, array in [('training_id_sha256', train['id']), ('training_ppi_sha256', train['X']), ('training_y_sha256', train['y'])]:
            equal(array_digest(array), manifest['seeds'][str(seed)]['training_hashes'][key], 'Runner array digest compatibility failed')
    model = models.Student(20); cp = checkpoint(BASE / 'inputs/student_initial_s401.pt')
    model.load_state_dict(cp['model']); model.eval().requires_grad_(False)
    z = infer(model, d['X'][:4], batch=2); r = checked_metrics(d['y'][:4], z)
    a = load(BASE / 'inputs/E4_public1nn_validation785_s401.npz')
    if not np.array_equal(a['id'], d['id']) or not np.array_equal(a['y'], d['y']): raise ValueError('Baseline subset schema differs')
    checked_metrics(a['y'], predicted=a['predicted_label'])
    fresh = models.make_teacher(20, 401, BASE / 'inputs/public_pretrained.pth').eval().requires_grad_(False)
    equal(state_digest(fresh.state_dict()), p['jobs'][0]['expected_initial_state_sha256'], 'Fresh teacher state digest differs')
    tz = infer(fresh, d['X'][:2], batch=2); checked_metrics(d['y'][:2], tz)
    synthetic = np.array([[0, 2, 1], [3, 0, 1], [1, 2, 4]], dtype='f4')
    full = np.zeros((3, 20), dtype='f4'); full[:, :3] = synthetic
    checked_metrics(np.array([1, 0, 2]), full)
    # Exercise the real formal admission function with a deliberately wrong snapshot;
    # no fake CUDA environment or campaign identity is produced.
    wrong = dict(p); wrong['jobs'] = [dict(p['jobs'][0], max_updates=1)]
    with tempfile.TemporaryDirectory(prefix='e9-rejected-preflight-') as folder:
        dump(Path(folder) / 'protocol_snapshot.json', wrong)
        try: admit_campaign(Path(folder), p)
        except ValueError: pass
        else: raise AssertionError('Preflight was admitted as formal E9')
    out.mkdir(parents=True)
    tiny = {k: value[:4] for k, value in d.items()}
    save_readout(out / 'tiny_student_loader', tiny, p, dict(mode='preparation_only', formal_fit=False), z=z)
    dump(out / 'self_test.json', dict(created_utc=utc(), mode='preparation_only', formal_fits_evaluated=0,
        student_rows=4, teacher_rows=2, raw_logits_finite=True, independent_metrics_passed=True,
        fresh_teacher_initial_sha256=state_digest(fresh.state_dict()), baseline785_schema_passed=True,
        preflight_admission_rejected=True, tiny_readout_serialization_passed=True, runner_array_digest_compatibility=True,
        cpu_threads=torch.get_num_threads(), cpu_interop_threads=torch.get_num_interop_threads(), nnpack_enabled=torch.backends.nnpack.enabled,
        executable_sha256=sha(__file__), note='No optimizer, formal results, campaign environment synthesis, or future-model-quality claim.'))
    print(json.dumps(dict(self_test='passed', formal_fits_evaluated=0, output=str(out))))


def run(args):
    if args.bootstrap < 100: raise ValueError('Use at least100 paired date draws')
    if args.self_test:
        if args.only_job or args.resume or args.full_march_diagnostic: raise ValueError('Self-test cannot be combined with formal run flags')
        self_test(absolute(args.results_out)); return
    root, out = absolute(args.checkpoint_dir), absolute(args.results_out)
    p = canonical_protocol(); campaign, environments = admit_campaign(root, p)
    jobs = {j['id']: j for j in p['jobs']}
    if args.only_job and args.only_job not in jobs: raise ValueError('Unknown formal job ID')
    specs = source_specs(args.full_march_diagnostic)
    plan_sha = bind_plan(root, out, p, specs, campaign, args)
    dump(out / 'remote_environment_evidence.json', dict(checkpoint_dir=str(root), environment_sources_sha256=environments))
    for name in ([args.only_job] if args.only_job else list(jobs)):
        fit = fit_directory(root, name)
        if not (fit / 'metrics.json').exists():
            if args.only_job: raise FileNotFoundError('Requested fit not completed/recovered: ' + name)
            continue
        evaluate_fit(root, fit, jobs[name], p, specs, out, plan_sha)
    evaluate_baselines(p, specs, out, plan_sha)
    completed = summarize(p, specs, out, args.bootstrap)
    finished = [name for name in jobs if (out / 'jobs' / name / 'completion.json').exists()]
    dump(out / 'status.json', dict(state='completed' if completed else 'waiting_for_completed_formal_fits',
        updated_utc=utc(), completed_jobs=finished, pending_jobs=[n for n in jobs if n not in finished], summary_created=completed))
    print(json.dumps(dict(completed_fits=len(finished), summary_created=completed, output=str(out))), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint-dir', default=str(HERE / 'recovered_e9'))
    parser.add_argument('--results-out', default=str(HERE / 'e9_evaluation/formal'))
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--only-job')
    parser.add_argument('--bootstrap', type=int, default=2000)
    parser.add_argument('--full-march-diagnostic', action='store_true')
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(2); torch.set_num_interop_threads(1)
    torch.backends.nnpack.enabled = False
    with threadpool_limits(limits=2), torch.backends.nnpack.flags(enabled=False), torch.inference_mode():
        if torch.backends.nnpack.enabled: raise RuntimeError('NNPACK was not disabled')
        run(args)


if __name__ == '__main__': main()
