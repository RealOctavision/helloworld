"""Verify recovered original ZIPs and student follow-up fit evidence; no fitting.

Full completion requires the complete frozen run set and a matching remote
terminal completion record.  Valid partial recovery is retained but never
reported as a completed campaign.  Extraction never overwrites differing files.
"""
import argparse
import hashlib
import json
import math
import os
import re
import stat
import tempfile
import traceback
import unicodedata
import zipfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

import numpy as np
import torch
from followup_models import make_model

HERE = Path(__file__).resolve().parent
SHA_RE = re.compile(r'^[0-9a-f]{64}$')
KD_VARIANTS = {'hybrid_logitKD', 'hybrid_pooledKD', 'hybrid_hierKD'}
FEATURE_KD = {'hybrid_pooledKD', 'hybrid_hierKD'}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f'Duplicate JSON key: {key}')
        result[key] = value
    return result


def read_json(path):
    return json.loads(Path(path).read_text(), object_pairs_hook=unique_object)


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    allow_nan=False)+'\n')
    temporary.replace(path)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def checked_name(name):
    require(isinstance(name, str) and bool(name), 'Empty/nonstring archive member')
    p = PurePosixPath(name)
    require(not p.is_absolute() and '..' not in p.parts and '.' not in name.split('/'),
            f'Unsafe archive path: {name}')
    require('\\' not in name and ':' not in p.parts[0] and '\x00' not in name,
            f'Nonportable archive path: {name}')
    require(str(p) == name and not name.endswith('/'), f'Noncanonical archive path: {name}')
    return p


def safe_target(destination, name):
    p = checked_name(name)
    target = destination.joinpath(*p.parts)
    require(not destination.is_symlink(), 'Extraction destination cannot be a symlink')
    require(target.resolve().is_relative_to(destination.resolve()), 'Extraction escaped destination')
    current = target
    while current != destination:
        require(not current.is_symlink(), f'Extraction target contains a symlink: {current}')
        current = current.parent
    return target


def immutable_copy_bytes(target, content, expected):
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        require(target.is_file() and sha(target) == expected,
                f'Refuse overwriting different recovered artifact: {target}')
        return
    fd, name = tempfile.mkstemp(prefix='.verify-', dir=target.parent)
    temporary = Path(name)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(content)
        require(sha(temporary) == expected, 'Extracted content hash changed')
        try:
            os.link(temporary, target)  # Exclusive publication, without overwrite races.
        except FileExistsError:
            require(sha(target) == expected, f'Concurrent differing recovered file: {target}')
    finally:
        temporary.unlink(missing_ok=True)


def verify_archive(path, expected, destination, *, cohort=None):
    """Verify entire ZIP first; publish only individually verified safe files."""
    require(SHA_RE.fullmatch(expected.get('sha256', '')) is not None,
            f'Invalid expected SHA256: {path.name}')
    actual = sha(path)
    require(actual == expected['sha256'], f'Whole archive SHA mismatch: {path.name}')
    if 'bytes' in expected:
        require(path.stat().st_size == expected['bytes'], f'Archive length mismatch: {path.name}')
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path) as archive:
        info = archive.infolist()
        require(len(info) <= 50000, 'Unexpected number of archive members')
        names = [item.filename for item in info]
        require(len(names) == len(set(names)), 'Duplicate archive names')
        normalized = [unicodedata.normalize('NFC', n).casefold() for n in names]
        require(len(normalized) == len(set(normalized)), 'Filesystem-aliasing archive names')
        require(sum(item.file_size for item in info) <= 8*1024**3,
                'Unexpected archive expansion exceeds 8 GiB')
        for item in info:
            checked_name(item.filename)
            mode = stat.S_IFMT(item.external_attr >> 16)
            require(mode in [0, stat.S_IFREG], f'Nonregular ZIP member: {item.filename}')
            require(not item.flag_bits & 1, 'Encrypted ZIP member is unsupported')
        require(archive.testzip() is None, f'ZIP CRC failure: {path.name}')
        require('file_hashes.json' in names, f'Missing internal manifest: {path.name}')
        manifest_bytes = archive.read('file_hashes.json')
        manifest = json.loads(manifest_bytes, object_pairs_hook=unique_object)
        require(set(names) == set(manifest) | {'file_hashes.json'},
                f'Internal manifest does not exactly cover payload: {path.name}')
        for name, expected_hash in manifest.items():
            checked_name(name)
            require(SHA_RE.fullmatch(expected_hash) is not None, f'Invalid internal hash: {name}')
            if cohort is not None:
                require(PurePosixPath(name).parts[0] == cohort,
                        f'Cohort archive contains another scope: {name}')
            h = hashlib.sha256()
            with archive.open(name) as stream:
                for block in iter(lambda: stream.read(1024*1024), b''):
                    h.update(block)
            require(h.hexdigest() == expected_hash, f'Internal file hash mismatch: {name}')
        # All payload names, sizes, CRCs and hashes passed before the first write.
        for name, expected_hash in manifest.items():
            target = safe_target(destination, name)
            immutable_copy_bytes(target, archive.read(name), expected_hash)
        manifest_path = destination/'manifests'/f'{path.name}.file_hashes.json'
        immutable_copy_bytes(manifest_path, manifest_bytes, hashlib.sha256(manifest_bytes).hexdigest())
    return dict(name=path.name, original_path=str(path.resolve()), sha256=actual,
                bytes=path.stat().st_size, files=len(manifest), crc=True,
                safe_paths=True, internal_hashes=True, extraction_root=str(destination.resolve()),
                manifest=manifest)


def state_digest(state, *, core=False):
    h = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        if core and name.startswith('projection.'):
            continue
        h.update(name.encode())
        h.update(str((tensor.dtype, tuple(tensor.shape))).encode())
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def schedule_for(n, config, training):
    batch = int(config.get('batch_size', training.get('batch_size', 128)))
    epochs = int(config.get('epochs', 50))
    passes = math.ceil(n/batch)
    reference = math.ceil(n/128)
    matched = bool(config.get('match_updates', False))
    updates = int(config.get('max_updates', reference*50 if matched else passes*epochs))
    warmup = (reference if matched else passes)*int(training.get('warmup_epochs', 5))
    return dict(batch_size=batch, requested_epochs=epochs, updates_per_full_pass=passes,
                total_updates=updates, warmup_updates=warmup, match_updates=matched,
                reference_batch_size=128, reference_epochs=50,
                maximum_passes=math.ceil(updates/passes))


def expected_history(n, schedule):
    result = []
    remaining = schedule['total_updates']
    updates = examples = 0
    epoch = 0
    while remaining:
        epoch += 1
        count = min(remaining, schedule['updates_per_full_pass'])
        pass_examples = min(n, count*schedule['batch_size'])
        updates += count
        examples += pass_examples
        result.append(dict(epoch=epoch, complete_pass=count == schedule['updates_per_full_pass'],
                           pass_fraction=pass_examples/n, pass_examples=pass_examples,
                           pass_updates=count, examples_seen=examples, updates=updates))
        remaining -= count
    return result


def score_logits(y, logits, classes):
    require(logits.shape == (len(y), classes), 'Saved logit shape differs')
    require(np.isfinite(logits).all(), 'Nonfinite saved logits')
    pred = logits.argmax(1)
    cm = np.bincount(y*classes+pred, minlength=classes*classes).reshape(classes, classes)
    support = cm.sum(1)
    den = cm.sum(0)+support
    f1 = np.divide(2*np.diag(cm), den, out=np.zeros(classes), where=den > 0)
    equal = np.divide(cm, support[:, None], out=np.zeros_like(cm, dtype=float),
                      where=support[:, None] > 0)
    ed = equal.sum(0)+equal.sum(1)
    ef = np.divide(2*np.diag(equal), ed, out=np.zeros(classes), where=ed > 0)
    # Float64 log-sum-exp is an independent arithmetic check of saved FP32 CE.
    z = logits.astype(np.float64)
    high = z.max(1)
    ce = np.mean(np.log(np.exp(z-high[:, None]).sum(1))+high-z[np.arange(len(y)), y])
    return dict(n=len(y), accuracy=float(np.mean(y == pred)), macro_f1=float(f1.mean()),
                uniform_macro_f1=float(ef.mean()), balanced_accuracy=float(np.diag(equal).mean()),
                gt_cross_entropy=float(ce), confusion=cm.tolist(), support=support.tolist(),
                recall=np.diag(equal).tolist(), per_class_f1=f1.tolist())


def compare_scores(actual, saved):
    for field, value in actual.items():
        if isinstance(value, (float, list)):
            tolerance = 2e-5 if field == 'gt_cross_entropy' else 1e-10
            require(np.allclose(value, saved[field], rtol=0, atol=tolerance),
                    f'Saved metric differs from predictions: {field}')
        else:
            require(value == saved[field], f'Saved metric differs: {field}')


class Verification:
    def __init__(self, destination, protocol, coverage):
        self.destination = destination
        self.protocol = protocol
        self.coverage = coverage
        self.protocol_hash = sha(HERE/'protocol.json')
        self.input_manifest = read_json(HERE/'input_hashes.json')
        for name, expected in self.input_manifest.items():
            p = HERE/name
            require(p.resolve().is_relative_to(HERE.resolve()), 'Input manifest path escaped experiment')
            require(sha(p) == expected, f'Frozen local input changed: {name}')
        self.index = read_json(HERE/'initial_states/index.json')
        self.code_hashes = {name: sha(HERE/name) for name in ['campaign.py', 'followup_models.py']}
        self.amendment_path = destination/'operations/amendment.json'
        self.amendment = read_json(self.amendment_path) if self.amendment_path.exists() else None
        self.amendment_hash = sha(self.amendment_path) if self.amendment else None
        self.preserved = {}
        if self.amendment:
            a = self.amendment
            require(a['schema_version'] == 1 and a['type'] == 'canonical_initial_state_portability',
                    'Unsupported recovered amendment')
            expected = {('google_only20', f'baseline_s{s}') for s in [201,202,203,204,205]}
            self.preserved = {(r['cohort'], r['run']): r for r in a['preserved_runs']}
            require(set(self.preserved) == expected and a['preserved_fits'] == 5,
                    'Amendment allows an unexpected original run set')
            require(a['new_identity']['protocol_sha256'] == self.protocol_hash == a['original_identity']['protocol_sha256'],
                    'Amendment changed frozen protocol')
            require(a['new_identity']['code_hashes'] == self.code_hashes,
                    'Recovered amendment new source differs from local frozen source')
            require(a['new_identity']['input_manifest_sha256'] == sha(HERE/'input_hashes.json'),
                    'Recovered amendment input manifest differs')
            require(a['canonical_index_sha256'] == sha(HERE/'initial_states/index.json'),
                    'Recovered initializer index differs')
            original = destination/'operations/amendment_original'
            require(sha(original/'campaign.py') == a['original_identity']['code_hashes']['campaign.py'],
                    'Original campaign snapshot mismatch')
            require(sha(original/'input_hashes.json') == a['original_identity']['input_manifest_sha256'],
                    'Original input manifest snapshot mismatch')
            old_manifest = read_json(original/'input_hashes.json')
            for name in ['protocol.json', 'followup_models.py', 'prefix_stats.py']:
                require(sha(HERE/name) == old_manifest[name], f'Amendment changed experiment behavior: {name}')
            for relative, expected_hash in a['original_snapshots'].items():
                require(sha(destination/'operations'/relative) == expected_hash,
                        f'Recovered original execution snapshot changed: {relative}')
        self.inputs = {}

    def input(self, cohort, seed=None):
        name = f'{cohort}_validation.npz' if seed is None else f'{cohort}_s{seed}.npz'
        if name not in self.inputs:
            with np.load(HERE/'inputs'/name, allow_pickle=False) as source:
                self.inputs[name] = {key: source[key] for key in source.files}
        return self.inputs[name]

    def meta(self, value, cohort, variant, seed, run):
        p = self.protocol
        train = self.input(cohort, seed)
        validation = self.input(cohort)
        classes = p['cohorts'][cohort]['classes']
        schedule = schedule_for(len(train['y']), p['variants'][variant], p['training'])
        preserved = self.preserved.get((cohort, run))
        source_hashes = self.amendment['original_identity']['code_hashes'] if preserved else self.code_hashes
        expected = dict(cohort=cohort, variant=variant, seed=seed,
                        classes=classes, schedule=schedule, epochs=schedule['requested_epochs'],
                        protocol_sha256=self.protocol_hash, code_hashes=source_hashes,
                        input_sha256=sha(HERE/'inputs'/f'{cohort}_s{seed}.npz'),
                        validation_input_sha256=sha(HERE/'inputs'/f'{cohort}_validation.npz'),
                        precision='FP32', kd=variant in KD_VARIANTS)
        for field, target in expected.items():
            require(value.get(field) == target, f'{cohort}/{run}: metadata differs: {field}')
        require(len(np.intersect1d(train['id'], validation['id'])) == 0, 'Train/validation source IDs overlap')
        spec = self.index[cohort][str(seed)][variant]
        initializer = torch.load(HERE/spec['file'], map_location='cpu', weights_only=True)['model']
        require(sha(HERE/spec['file']) == spec['file_sha256'], 'Canonical initializer file changed')
        canonical_digest = state_digest(initializer)
        require(canonical_digest == spec['state_sha256'] == p['initial_refs'][cohort][str(seed)][variant],
                f'Canonical intended initial state differs: {cohort}/{run}')
        require(value['initial_state_sha256'] == canonical_digest, f'Initial state mismatch: {cohort}/{run}')
        require(value['initial_core_sha256'] == state_digest(initializer, core=True),
                f'Initial core state mismatch: {cohort}/{run}')
        model = make_model(len(classes), variant, seed)
        model.load_state_dict(initializer, strict=True)
        total = sum(t.numel() for t in model.parameters())
        adapter = sum(t.numel() for name, t in model.named_parameters() if name.startswith('projection.'))
        for field, number in [('parameters', total), ('inference_parameters', total-adapter),
                              ('training_adapter_parameters', adapter)]:
            require(value[field] == number, f'Parameter count differs: {cohort}/{run}: {field}')
        if preserved:
            require(value.get('amendment_sha256') is None, 'Original fit falsely claims amended execution')
            for name, expected_hash in preserved['files'].items():
                require(sha(self.destination/cohort/run/name) == expected_hash,
                        f'Original preserved fit artifact changed: {cohort}/{run}/{name}')
        else:
            require(self.amendment is not None, 'Amended fit lacks recovered amendment evidence')
            require(value.get('amendment_sha256') == self.amendment_hash,
                    f'Fit references another amendment: {cohort}/{run}')
            for field, target in [('initialization_file', spec['file']),
                                  ('initialization_file_sha256', spec['file_sha256']),
                                  ('initialization_index_sha256', sha(HERE/'initial_states/index.json'))]:
                require(value[field] == target, f'Canonical initialization provenance differs: {field}')
        kd = p.get('kd', {})
        expected_kd = dict(alpha=float(kd.get('alpha', .5)) if variant in KD_VARIANTS else 0.,
                           T=float(kd.get('T', 1)),
                           pooled_weight=float(kd.get('pooled_weight', .1)) if variant in FEATURE_KD else 0.,
                           attention_weight=float(kd.get('attention_weight', .1)) if variant == 'hybrid_hierKD' else 0.)
        for field, target in expected_kd.items():
            require(value[field] == target, f'KD loss configuration changed: {cohort}/{run}: {field}')
        if variant in KD_VARIANTS:
            feature_path = HERE/'teacher_features'/f'{cohort}_s{seed}.npz'
            with np.load(feature_path, allow_pickle=False) as target:
                require(np.array_equal(target['id'], train['id']), 'Teacher feature input IDs differ')
                require(target['pooled'].shape == (len(train['id']),448), 'Teacher pooled shape differs')
                require(target['attentions'].shape == (len(train['id']),2,30), 'Teacher attention shape differs')
                error = float(np.max(np.abs(target['logits']-train['teacher_logits'])))
                require(error < .002 and abs(value['teacher_cache_logit_max_error']-error) < 1e-12,
                        'Teacher logit/feature cache correspondence differs')
                require(value['teacher_checkpoint_sha256'] == str(target['teacher_sha256'].item()),
                        'KD teacher checkpoint correspondence differs')
            require(value['teacher_features_sha256'] == sha(feature_path), 'Teacher feature cache hash differs')
        if variant == 'prefix_fullstats':
            a = train['prefix_stats37'].astype(np.float32)
            mean, std = a.mean(0), a.std(0)
            std[std < 1e-8] = 1
            require(np.allclose(value['prefix_mean'], mean, rtol=1e-6, atol=1e-6),
                    'Prefix feature mean was not fitted on the declared training split')
            require(np.allclose(value['prefix_std'], std, rtol=1e-6, atol=1e-6),
                    'Prefix feature std was not fitted on the declared training split')
        return model, schedule, train, validation

    def checkpoint(self, payload, model, meta):
        require(payload['meta'] == meta, 'Checkpoint metadata differs from fit metadata')
        model.load_state_dict(payload['model'], strict=True)
        for name, tensor in payload['model'].items():
            require(isinstance(tensor, torch.Tensor) and torch.isfinite(tensor).all().item(),
                    f'Nonfinite/nontensor checkpoint state: {name}')

    def fit(self, cohort, variant, seed):
        run = f'{variant}_s{seed}'
        directory = self.destination/cohort/run
        if not directory.exists():
            return dict(cohort=cohort, run=run, state='missing', verified=False)
        metric_path = directory/'metrics.json'
        if not metric_path.exists():
            return self.partial(cohort, variant, seed, directory)
        for name in ['metrics.json','best.pt','last.pt','history.json','training_predictions.npz','validation_predictions.npz']:
            relative = f'{cohort}/{run}/{name}'
            require(relative in self.coverage and sha(directory/name) == self.coverage[relative],
                    f'Completed artifact lacks verified original archive coverage: {relative}')
        result = read_json(metric_path)
        require(result.get('completed') is True, f'Incomplete metrics marked as finished: {directory}')
        model, schedule, train, validation = self.meta(result, cohort, variant, seed, run)
        files = [('best.pt','best_sha256'), ('last.pt','last_sha256'), ('history.json','history_sha256'),
                 ('training_predictions.npz','training_predictions_sha256'),
                 ('validation_predictions.npz','validation_predictions_sha256')]
        for name, field in files:
            require(sha(directory/name) == result[field], f'Fit artifact hash differs: {directory/name}')
        history = read_json(directory/'history.json')
        expected = expected_history(len(train['y']), schedule)
        require(len(history) == len(expected), f'Epoch/pass count differs: {directory}')
        for row, intended in zip(history, expected):
            for field, value in intended.items():
                require(row[field] == value, f'History update/exposure count differs: {directory}: {field}')
            require(np.isfinite(row['train_loss']), 'Nonfinite training history loss')
            require(row['train_loss'] == row['loss_components']['total'], 'Training loss accounting mismatch')
            require(row['validation']['n'] == len(validation['y']), 'History validation population differs')
        selected = max(history, key=lambda h: (h['validation']['macro_f1'],
                                               -h['validation']['gt_cross_entropy'], -h['epoch']))
        require(result['selected_epoch'] == selected['epoch'], 'Selected epoch violates February rule')
        require(result['selected_updates'] == selected['updates'], 'Selected update count differs')
        require(result['validation'] == selected['validation'], 'Selected validation metrics differ')
        require(result['completed_updates'] == schedule['total_updates'], 'Incomplete optimizer update budget')
        require(result['completed_passes'] == sum(int(r['complete_pass']) for r in expected), 'Completed full passes differ')
        require(result['evaluated_passes'] == len(expected), 'Evaluated pass count differs')
        require(result['examples_seen'] == expected[-1]['examples_seen'], 'Total sample exposure differs')
        best = torch.load(directory/'best.pt', map_location='cpu', weights_only=True)
        last = torch.load(directory/'last.pt', map_location='cpu', weights_only=True)
        # Exact meta is a subset of the extended result metrics dictionary.
        for payload in [best, last]:
            require(all(result.get(k) == v for k,v in payload['meta'].items()), 'Fit and checkpoint metadata disagree')
            self.checkpoint(payload, model, best['meta'])
        require(best['epoch'] == selected['epoch'] and best['updates'] == selected['updates'], 'Best checkpoint selection differs')
        require(last['epoch'] == len(expected) and last['updates'] == schedule['total_updates'], 'Last checkpoint is incomplete')
        for filename, source, field in [('training_predictions.npz', train, 'training'),
                                        ('validation_predictions.npz', validation, 'validation')]:
            with np.load(directory/filename, allow_pickle=False) as prediction:
                require(np.array_equal(prediction['id'], source['id']), f'Saved source IDs differ: {filename}')
                require(np.array_equal(prediction['y'], source['y']), f'Saved labels differ: {filename}')
                measured = score_logits(source['y'], prediction['logits'], len(result['classes']))
                compare_scores(measured, result[field])
        return dict(cohort=cohort, run=run, variant=variant, seed=seed, state='completed', verified=True,
                    original_preserved=(cohort,run) in self.preserved,
                    epochs=len(expected), full_passes=result['completed_passes'],
                    partial_final_pass=not expected[-1]['complete_pass'],
                    updates=result['completed_updates'], examples_seen=result['examples_seen'],
                    selected_epoch=result['selected_epoch'], selected_updates=result['selected_updates'],
                    initial_state_sha256=result['initial_state_sha256'], best_sha256=result['best_sha256'],
                    last_sha256=result['last_sha256'], teacher_checkpoint_sha256=result.get('teacher_checkpoint_sha256'))

    def partial(self, cohort, variant, seed, directory):
        run = directory.name
        resume_path = directory/'resume.pt'
        if not resume_path.exists():
            return dict(cohort=cohort, run=run, state='partial_without_resume', verified=False,
                        files=sorted(p.name for p in directory.iterdir() if p.is_file()),
                        reason='No completed metrics or optimizer/RNG resume payload; not counted as a fit')
        relative = f'{cohort}/{run}/resume.pt'
        require(relative in self.coverage and sha(resume_path) == self.coverage[relative],
                'Partial resume payload lacks verified original archive coverage')
        payload = torch.load(resume_path, map_location='cpu', weights_only=True)
        model, schedule, train, validation = self.meta(payload['meta'], cohort, variant, seed, run)
        model.load_state_dict(payload['model'], strict=True)
        cursor = payload['cursor']
        require(0 <= cursor['updates'] <= schedule['total_updates'], 'Partial cursor exceeds update budget')
        require(payload['scheduler']['last_epoch'] == cursor['updates'], 'Partial scheduler/update cursor mismatch')
        require(isinstance(payload['rng_cpu'], torch.Tensor) and isinstance(payload['rng_cuda'], list),
                'Partial checkpoint missing RNG state')
        history = payload['history']
        expected = expected_history(len(train['y']), schedule)
        require(len(history) <= len(expected), 'Partial history exceeds planned passes')
        for row, intended in zip(history, expected):
            for field,value in intended.items():
                require(row[field] == value, f'Partial history count mismatch: {field}')
        require(cursor['epoch'] == len(history), 'Partial epoch cursor differs from recorded history')
        previous_updates = history[-1]['updates'] if history else 0
        previous_examples = history[-1]['examples_seen'] if history else 0
        require(cursor['updates'] == previous_updates+cursor['pass_batches'], 'Partial within-pass update count differs')
        require(cursor['examples_seen'] == previous_examples+cursor['pass_examples'], 'Partial sample exposure differs')
        require(cursor['next_batch'] == cursor['pass_batches'], 'Partial batch cursor differs')
        if (directory/'last.pt').exists():
            last = torch.load(directory/'last.pt', map_location='cpu', weights_only=True)
            require(last['updates'] == cursor['updates'] and last['epoch'] == cursor['epoch'],
                    'Partial last checkpoint/cursor mismatch')
            require(state_digest(last['model']) == state_digest(payload['model']), 'Partial last/resume weights differ')
        return dict(cohort=cohort, run=run, variant=variant, seed=seed,
                    state='partial_resumable_evidence', verified=True, counted_as_completed=False,
                    updates=cursor['updates'], target_updates=schedule['total_updates'],
                    recorded_passes=len(history), resume_sha256=sha(resume_path),
                    note='Resume payload exists; this verifier neither resumes training nor extends the deadline')

    def operations(self, completed_count, *, incomplete_recovery=False):
        root = self.destination/'operations'
        status_path = root/'results/status.json'
        if not status_path.exists():
            return dict(verified=False, state='missing', completed=False)
        for name in ['protocol.json','input_hashes.json','campaign.py','followup_models.py']:
            require(sha(root/name) == sha(HERE/name), f'Remote operational source differs: {name}')
        state = read_json(root/'results/campaign_state.json')
        environment = read_json(root/'results/environment.json')
        require(self.amendment is not None, 'Expected explicit initializer amendment is missing')
        for field,value in self.amendment['original_identity'].items():
            require(state[field] == value and environment[field] == value, f'Original operational identity differs: {field}')
        require(state['deadline_unix'] == self.amendment['original_deadline_unix'], 'Original deadline changed')
        require(state['started_unix'] == self.amendment['original_started_unix'], 'Original start time changed')
        require(abs((state['deadline_unix']-state['started_unix'])-self.protocol['maximum_gpu_training_seconds']) < 1e-5,
                'Original campaign duration cap differs')
        execution = read_json(root/'results/execution_identity.json')
        for field,value in self.amendment['new_identity'].items():
            require(execution[field] == value, f'Amended execution identity differs: {field}')
        require(execution['amendment_sha256'] == self.amendment_hash, 'Execution amendment digest differs')
        status = read_json(status_path)
        require(status['expected_fits'] == self.protocol['planned_fits'], 'Remote expected run count differs')
        if incomplete_recovery:
            require(completed_count <= status['completed_fits'], 'Local fit count exceeds remote completion evidence')
        else:
            require(status['completed_fits'] == completed_count, 'Remote/local completed fit count differs')
        require(status['state'] in ['completed','failed','budget_stopped','running'], 'Unknown remote terminal status')
        if status['state'] == 'completed':
            require(status['completed_fits'] == self.protocol['planned_fits'] and status['reason'] is None,
                    'Remote completion is inconsistent with actual verified fits')
        return dict(verified=True, state=status['state'],
                    completed=status['state']=='completed' and completed_count == self.protocol['planned_fits'],
                    remote_completed_fits=status['completed_fits'], completed_fits=completed_count, reason=status.get('reason'),
                    original_deadline_unix=state['deadline_unix'], elapsed_seconds=status['elapsed_seconds'],
                    amendment_sha256=self.amendment_hash, original_fits_preserved=5,
                    environment=environment,
                    original_log_preserved=(root/'amendment_original/campaign_first_attempt.log').exists())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--index', type=Path, default=HERE/'recovery_index.json')
    parser.add_argument('--archive-dir', type=Path, default=HERE/'recovered_archives')
    parser.add_argument('--destination', type=Path, default=HERE/'recovered')
    parser.add_argument('--report', type=Path, default=HERE/'recovery_verification.json')
    args = parser.parse_args()
    torch.set_num_threads(1)
    protocol = read_json(HERE/'protocol.json')
    index = read_json(args.index)
    destination = args.destination.resolve()
    archives = []
    fits = []
    report = dict(checked_utc=datetime.now(timezone.utc).isoformat(),
                  index_sha256=sha(args.index), verifier_sha256=sha(Path(__file__)),
                  expected_fits=protocol['planned_fits'], archives=archives, fits=fits,
                  original_archives_preserved=True, source_scope='No training or evaluation executed')
    try:
        expected_archives = {co+'.zip': co for co in protocol['runs_by_cohort']}
        expected_archives['operations.zip'] = None
        missing_archives = []
        for name, cohort in expected_archives.items():
            path = args.archive_dir/name
            if name not in index or not path.exists():
                missing_archives.append(name)
                continue
            output = destination if cohort is not None else destination/'operations'
            archives.append(verify_archive(path, index[name], output, cohort=cohort))
        if 'operations.zip' in missing_archives:
            report.update(state='verified_partial', completed=False, verified_completed_fits=0,
                          verified_epochs=0, verified_updates=0, missing_archives=missing_archives,
                          reason='Original ZIP integrity verified; fit attribution awaits the operations archive and amendment evidence. No fits are yet admitted.')
            dump(args.report, report)
            print(json.dumps({k:report[k] for k in ['state','completed','verified_completed_fits','reason']}))
            return 2
        coverage = {}
        for verified in archives:
            if verified['name'] != 'operations.zip':
                for name, value in verified['manifest'].items():
                    require(name not in coverage, f'Duplicate cross-archive payload: {name}')
                    coverage[name] = value
        verifier = Verification(destination, protocol, coverage)
        for cohort, variants in protocol['runs_by_cohort'].items():
            expected = {f'{v}_s{s}' for v in variants for s in protocol['seeds']}
            directory = destination/cohort
            if directory.exists():
                actual = {p.name for p in directory.iterdir() if p.is_dir()}
                require(actual <= expected, f'Unplanned recovered runs: {cohort}: {sorted(actual-expected)}')
            for variant in variants:
                for seed in protocol['seeds']:
                    fits.append(verifier.fit(cohort, variant, seed))
        completed = sum(r['state']=='completed' and r['verified'] for r in fits)
        operations = verifier.operations(completed, incomplete_recovery=bool(missing_archives))
        complete = not missing_archives and completed == protocol['planned_fits'] and operations['completed']
        report.update(state='verified_complete' if complete else 'verified_partial',
                      completed=complete, verified_completed_fits=completed,
                      verified_epochs=sum(r.get('epochs',0) for r in fits if r['state']=='completed'),
                      verified_updates=sum(r.get('updates',0) for r in fits if r['state']=='completed'),
                      missing_archives=missing_archives, operations=operations,
                      partial_or_missing=[{'cohort':r['cohort'],'run':r['run'],'state':r['state']}
                                          for r in fits if r['state']!='completed'])
        dump(args.report, report)
        print(json.dumps({k:report[k] for k in ['state','completed','verified_completed_fits','verified_epochs','verified_updates']}))
        return 0 if complete else 2
    except Exception:
        report.update(state='verification_failed', completed=False, error=traceback.format_exc(),
                      verified_completed_fits=sum(r.get('state')=='completed' and r.get('verified') for r in fits))
        dump(args.report, report)
        print(report['error'])
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
