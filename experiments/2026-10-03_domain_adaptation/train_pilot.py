"""Execute one registered, paired CPU native-domain adaptation pilot.

No model evaluation or checkpoint search is performed.  A separate readout may
run only after summary.json records both last-step checkpoints as complete.
--self-check exercises scheduling and leakage guards without neural training.
"""
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import argparse
import hashlib
import io
import json
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / '2026-10-03_input_contract'))
import replay as r
import teacher_lab as teacher
from run_scaled_size_mixture import mixture
from run_student_outlier_exposure import uniform_loss

READ = lambda p: json.loads(Path(p).read_text())
SHA = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
ARRAY_SHA = lambda a, dtype: hashlib.sha256(np.ascontiguousarray(a, dtype=dtype).tobytes()).hexdigest()
NOW = lambda: datetime.now(timezone.utc).isoformat()


def write(path, data):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def verified(path, digest):
    actual = SHA(path)
    if actual != digest:
        raise ValueError(f'Hash mismatch: {path}: {actual} != {digest}')
    return actual


def resolve(path):
    path = Path(path)
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def leakage_check(raw, normalized, rows):
    """Reject session overlap and identical train/development model inputs."""
    train = [i for i, row in enumerate(rows) if row['split'] == 'train']
    other = [i for i, row in enumerate(rows) if row['split'] != 'train']
    train_sessions = {rows[i]['capture_id'] for i in train}
    other_sessions = {rows[i]['capture_id'] for i in other}
    collisions = {'session': sorted(train_sessions & other_sessions), 'raw': [], 'normalized': []}
    hashes = {}
    for name, array, dtype in [('raw', raw, '<i4'), ('normalized', normalized, '<f4')]:
        values = [ARRAY_SHA(x, dtype) for x in array]
        hashes[name] = values
        lookup = defaultdict(list)
        for i in train:
            lookup[values[i]].append(i)
        for i in other:
            if values[i] in lookup:
                collisions[name].append(dict(nontrain_index=i, nontrain_capture=rows[i]['capture_id'],
                    training_indices=lookup[values[i]], training_captures=[rows[j]['capture_id'] for j in lookup[values[i]]],
                    sha256=values[i]))
    if any(collisions.values()):
        raise ValueError('Train/nontrain leakage; no automatic dropping: ' + json.dumps(collisions))
    return dict(train_sessions=len(train_sessions), nontrain_sessions=len(other_sessions),
        collisions=collisions, row_raw_sha256=hashes['raw'], row_normalized_sha256=hashes['normalized'])


def schedule(source_y, rows, native_classes, negative_count, seeds):
    """Fixed100x(48+16) known schedule with class-matched source substitutions."""
    assert len(native_classes) == 4 and len(set(native_classes)) == 4
    common_labels = np.arange(4800, dtype=np.int64) % 20
    np.random.default_rng(seeds['schedule']).shuffle(common_labels)
    common_labels = common_labels.reshape(100, 48)
    pools = {c: np.flatnonzero(source_y == c) for c in range(20)}
    assert all(len(pools[c]) for c in pools)
    common = np.empty((100, 48), np.int64)
    rng = np.random.default_rng(seeds['common_source'])
    for index in np.ndindex(common.shape):
        common[index] = rng.choice(pools[int(common_labels[index])])
    # Every native slot has a source-only control slot bearing the same label.
    native_labels = np.tile(np.repeat(sorted(native_classes), 4), (100, 1)).astype(np.int64)
    eligible = {c: defaultdict(list) for c in native_classes}
    for i, row in enumerate(rows):
        if row['split'] == 'train':
            assert row['known'] and row['y'] in native_classes
            eligible[row['y']][row['capture_id']].append(i)
    assert all(eligible[c] for c in native_classes), 'Missing admitted native training class'
    native = np.empty((100, 16), np.int64)
    substitute = np.empty_like(native)
    native_rng = np.random.default_rng(seeds['native'])
    source_rng = np.random.default_rng(seeds['substitute'])
    for index in np.ndindex(native.shape):
        label = int(native_labels[index])
        sessions = sorted(eligible[label])
        session = sessions[int(native_rng.integers(len(sessions)))]
        native[index] = native_rng.choice(eligible[label][session])
        substitute[index] = source_rng.choice(pools[label])
    outside = np.random.default_rng(seeds['outside']).integers(negative_count, size=(100, 64), dtype=np.int64)
    result = dict(common_source=common, common_labels=common_labels, native=native,
        substitute_source=substitute, native_labels=native_labels, outside=outside)
    assert np.array_equal(source_y[common], common_labels)
    assert np.array_equal(source_y[substitute], native_labels)
    assert np.array_equal(np.asarray([row['y'] for row in rows])[native], native_labels)
    assert all(rows[int(i)]['split'] == 'train' and rows[int(i)]['known'] for i in native.flat)
    assert np.array_equal(np.bincount(common_labels.ravel(), minlength=20), [240] * 20)
    return result


def load_sources(design):
    known, outside = design['source_known'], design['source_outside']
    verified(resolve(known['path']), known['sha256'])
    verified(resolve(outside['path']), outside['sha256'])
    with np.load(resolve(known['path']), allow_pickle=False) as f:
        raw = {k: f[k] for k in f.files}
    assert raw['X'].shape == (100000, 3, 30) and raw['X'].dtype == np.int32
    assert np.array_equal(np.bincount(raw['y'], minlength=20), [5000] * 20)
    assert np.char.startswith(raw['date'], '202501').all()
    augmented, mask = mixture(raw, budget=5000)
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **augmented)
    mix_sha = hashlib.sha256(buffer.getvalue()).hexdigest()
    assert mix_sha == known['augmented_original_npz_sha256_verified_in_memory']
    assert ARRAY_SHA(augmented['X'], '<i4') == known['augmented_raw_X_sha256']
    assert hashlib.sha256(mask.tobytes()).hexdigest() == known['mask_sha256']
    source500 = r.cropped(augmented['X'], 500)
    assert ARRAY_SHA(source500, '<i4') == known['raw500_X_sha256']
    with np.load(resolve(outside['path']), allow_pickle=False) as f:
        negative = {k: f[k] for k in f.files}
    eligible = negative['y'] < 0
    assert eligible.sum() == 10000 and np.char.startswith(negative['date'][eligible], '202501').all()
    assert not np.intersect1d(raw['id'], negative['id'][eligible]).size
    negative500 = r.cropped(negative['X'][eligible], 500)
    assert ARRAY_SHA(negative500, '<i4') == outside['raw500_X_sha256']
    assert ARRAY_SHA(negative['id'][eligible], '<u4') == outside['training_ids_little_endian_uint32_sha256']
    return dict(source=torch.from_numpy(r.runner.clip(source500)), y=torch.from_numpy(raw['y']),
        outside=torch.from_numpy(r.runner.clip(negative500)), source_raw=source500,
        equivalence=dict(recreated_original_mix25_sha256=mix_sha, source_raw500_sha256=known['raw500_X_sha256'],
            outside_raw500_sha256=outside['raw500_X_sha256'], source_augmentation_selected=int(mask.sum()),
            source_augmentation_changed=int(np.any(augmented['X'] != raw['X'], axis=(1, 2)).sum())))


def state_digest(state):
    value = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        value.update(name.encode())
        value.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return value.hexdigest()


def train_arm(arm, output, config, initial, data, native_x, draws, seeds, identity):
    folder = output / arm
    folder.mkdir(exist_ok=False)
    model = teacher.make_model(config)
    model.load_state_dict(initial, strict=True)
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 897641
    initial_digest = state_digest(model.state_dict())
    assert initial_digest == state_digest(initial)
    buffers = {name: tensor.clone() for name, tensor in model.named_buffers()
               if name.endswith(('running_mean', 'running_var', 'num_batches_tracked'))}
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=1e-4,
                                 betas=(.9, .999), eps=1e-8)
    model.train()
    assert all(not m.training for m in model.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm))
    torch.manual_seed(seeds['known_dropout'])
    history = []
    start = time.monotonic()
    write(folder / 'config.json', config)
    for step in range(100):
        started = time.monotonic()
        shared = data['source'][draws['common_source'][step]]
        substituted = data['source'][draws['substitute_source'][step]] if arm == 'B' else native_x[draws['native'][step]]
        x = torch.cat([shared, substituted])
        y = torch.from_numpy(np.concatenate([draws['common_labels'][step], draws['native_labels'][step]]))
        assert x.shape == (64, 3, 30) and y.shape == (64,)
        rng_before = ARRAY_SHA(torch.get_rng_state().numpy(), 'uint8')
        known_loss = F.cross_entropy(model(x), y)
        rng_after_known = torch.get_rng_state().clone()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seeds['outside_dropout_base'] + step)
            outside_loss = uniform_loss(model(data['outside'][draws['outside'][step]]))
        assert torch.equal(torch.get_rng_state(), rng_after_known), 'OE altered known dropout RNG'
        loss = known_loss + .1 * outside_loss
        assert torch.isfinite(loss), 'Nonfinite objective'
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float('inf'), error_if_nonfinite=True)
        optimizer.step()
        history.append(dict(step=step + 1, known_ce=float(known_loss.detach()),
            outside_uniform_ce=float(outside_loss.detach()), objective=float(loss.detach()),
            gradient_norm=float(gradient_norm), seconds=time.monotonic() - started,
            known_rng_before_sha256=rng_before,
            known_rng_after_sha256=ARRAY_SHA(rng_after_known.numpy(), 'uint8')))
        if (step + 1) % 5 == 0 or step == 0:
            write(folder / 'history.json', history)
            write(output / 'progress.json', dict(status='training', arm=arm, step=step + 1,
                completed_arms=[] if arm == 'B' else ['B'], updated_utc=NOW(), elapsed_arm_seconds=time.monotonic() - start))
            print('ADAPTATION_STEP', json.dumps(dict(arm=arm, step=step + 1,
                known_ce=history[-1]['known_ce'], outside_ce=history[-1]['outside_uniform_ce'],
                elapsed_seconds=time.monotonic() - start)), flush=True)
    assert all(torch.equal(tensor, dict(model.named_buffers())[name]) for name, tensor in buffers.items())
    state = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
    assert all(torch.isfinite(tensor).all() for tensor in state.values())
    delta = {name: dict(changed_elements=int(torch.count_nonzero(state[name] != original)),
        max_abs_delta=float((state[name] - original).abs().max()))
        for name, original in initial.items() if original.is_floating_point()}
    assert any(value['changed_elements'] for value in delta.values()), 'No learned weights changed'
    torch.save(state, folder / 'last.pt.tmp')
    (folder / 'last.pt.tmp').replace(folder / 'last.pt')
    write(folder / 'history.json', history)
    write(folder / 'parameter_changes.json', delta)
    metrics = dict(status='complete', arm=arm, config=config, steps=100,
        checkpoint_path=str((folder / 'last.pt').relative_to(ROOT)), checkpoint_sha256=SHA(folder / 'last.pt'),
        history_sha256=SHA(folder / 'history.json'), parameter_changes_sha256=SHA(folder / 'parameter_changes.json'),
        initial_state_sha256=initial_digest, final_state_sha256=state_digest(state), bn_buffers_unchanged=True,
        finite_state=True, trainable_parameters=897641, optimization_seconds=time.monotonic() - start,
        known_draws=6400, native_draws=1600 if arm == 'C' else 0, outside_draws=6400,
        selection='Exactly optimizer step100; no evaluation, calibration or checkpoint search', identity=identity)
    write(folder / 'metrics.json', metrics)
    return metrics, history


def main(plan_path):
    plan_path = plan_path.resolve()
    plan = READ(plan_path)
    assert plan['status'] == 'registered_before_training' and plan['steps'] == 100
    verified(Path(__file__), plan['trainer_sha256'])
    design_path = resolve(plan.get('design_path', str((HERE / 'training_design.json').relative_to(ROOT))))
    manifest_path = resolve(plan.get('input_manifest_path', str((HERE / 'development/input_manifest.json').relative_to(ROOT))))
    inputs_path = resolve(plan.get('inputs_path', str((HERE / 'development/inputs.npz').relative_to(ROOT))))
    verified(design_path, plan['design_sha256'])
    verified(manifest_path, plan['input_manifest_sha256'])
    verified(inputs_path, plan['inputs_sha256'])
    design, manifest = READ(design_path), READ(manifest_path)
    assert manifest['status'] == 'complete' and manifest['inputs_sha256'] == plan['inputs_sha256']
    for name, digest in design['sources_sha256'].items():
        verified(resolve(name), digest)
    protocol_path = resolve(design['initial_model']['protocol_path'])
    verified(protocol_path, design['initial_model']['protocol_sha256'])
    protocol = READ(protocol_path)
    assert manifest['class_order'] == protocol['class_order']
    r.runner.legacy.CLASSES = protocol['class_order']
    verified(Path(r.__file__), '8bf9b302a539c55118976124d61cd99c0e644a3d29acd791590f0c187bba2e19')
    for name in ['config_source', 'class_order_source']:
        source = design['initial_model'][name]
        verified(resolve(source), protocol['sources'][source]['sha256'])
    for module in [r.g, r.runner, teacher, r.runner.legacy, __import__('run_one_second_input')]:
        path = Path(module.__file__)
        entry = protocol['sources'].get(str(path.relative_to(ROOT)))
        assert entry, f'Module not covered by frozen protocol: {path}'
        verified(path, entry['sha256'])
    initial_path = resolve(design['initial_model']['checkpoint_path'])
    verified(initial_path, design['initial_model']['checkpoint_sha256'])
    with np.load(inputs_path, allow_pickle=False) as f:
        raw, y = f['X'], f['y']
    rows = manifest['rows']
    assert raw.shape == (len(rows), 3, 30) and raw.dtype == np.int32
    assert np.array_equal(y, [row['y'] for row in rows])
    assert set(row['split'] for row in rows) <= {'train', 'development'}
    assert any(row['split'] == 'development' for row in rows)
    assert all(row['known'] == (row['y'] >= 0) for row in rows)
    for index, row in enumerate(rows):
        path = resolve(row['source_npy'])
        verified(path, row['input_sha256'])
        assert np.array_equal(np.load(path, allow_pickle=False), raw[index])
    normalized = r.runner.clip(raw)
    leakage = leakage_check(raw, normalized, rows)
    native_classes = sorted(protocol['class_order'].index(name) for name in ['youtube', 'snapchat', 'instagram', 'spotify'])
    training_sessions = {c: sorted({row['capture_id'] for row in rows if row['split'] == 'train' and row['y'] == c}) for c in native_classes}
    assert set(y[[row['split'] == 'train' for row in rows]]) == set(native_classes)
    assert all(len(sessions) == plan.get('expected_train_sessions_per_class', 4) for sessions in training_sessions.values()), training_sessions
    # An existing incomplete directory is evidence to inspect, never restart over.
    output_name = plan['output_dir']
    assert Path(output_name).name == output_name and output_name not in ['.', '..']
    output = HERE / output_name
    identity = dict(training_plan_sha256=SHA(plan_path), trainer_sha256=plan['trainer_sha256'],
        design_sha256=plan['design_sha256'], input_manifest_sha256=plan['input_manifest_sha256'], inputs_sha256=plan['inputs_sha256'])
    if output.exists():
        summary = READ(output / 'summary.json') if (output / 'summary.json').exists() else {}
        assert summary.get('status') == 'complete' and all(summary.get('identity', {}).get(k) == v for k, v in identity.items()), 'Existing incomplete/different run; inspect its live process before recovery'
        verified(output / 'training_register.json', summary['identity']['training_register_sha256'])
        for record in summary['arms'].values():
            verified(resolve(record['checkpoint_path']), record['checkpoint_sha256'])
        print('ADAPTATION_ALREADY_COMPLETE', str(output / 'summary.json'), flush=True)
        return
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    data = load_sources(design)
    seeds = design['paired_schedule']['suggested_seeds']
    draws = schedule(data['y'].numpy(), rows, native_classes, len(data['outside']), seeds)
    replacements_equal = np.all(data['source'].numpy()[draws['substitute_source']] == normalized[draws['native']], axis=(2, 3))
    assert not replacements_equal.any(), 'Native replacement unexpectedly equals corresponding source model input'
    output.mkdir()
    np.savez_compressed(output / 'schedule.npz', **draws)
    native_draw_counts = Counter(int(index) for index in draws['native'].flat)
    schedule_receipt = dict(steps=100, shapes={key: list(value.shape) for key, value in draws.items()},
        schedule_sha256=SHA(output / 'schedule.npz'), arrays_sha256={key: ARRAY_SHA(value, '<i8') for key, value in draws.items()},
        common_source_class_counts=np.bincount(draws['common_labels'].ravel(), minlength=20).tolist(),
        native_class_counts=np.bincount(draws['native_labels'].ravel(), minlength=20).tolist(),
        native_row_draw_counts=dict(sorted(native_draw_counts.items())),
        native_session_draw_counts=dict(sorted(Counter(rows[int(i)]['capture_id'] for i in draws['native'].flat).items())),
        train_sessions_by_class=training_sessions, native_unique_sampled_sessions=len({rows[i]['capture_id'] for i in native_draw_counts}),
        labels_match_in_every_paired_slot=True, unchanged_common_source=True, identical_outside_schedule=True,
        native_replacement_changes_every_slot=True, only_registered_training_sessions=True,
        sampling='Uniform training session then eligible connection within session, per class; with replacement', seeds=seeds)
    write(output / 'schedule_manifest.json', schedule_receipt)
    config = teacher.settings(dict(READ(resolve(design['initial_model']['config_source'])),
        lr=1e-5, batch=64, freeze='none', bn_freeze=True, bn_affine_freeze=False,
        schedule='constant', warmup_epochs=0., weight_decay=1e-4,
        name='Native_domain_paired100', max_epochs=1, patience=0, train_input='500ms',
        selection_input='none_last_step100', optimizer_steps=100,
        continuation_checkpoint_sha256=design['initial_model']['checkpoint_sha256']))
    register = dict(status='registered_before_optimizer_execution', registered_utc=NOW(), identity=identity,
        config=config, trainable_parameters=897641, source_equivalence=data['equivalence'],
        native_split_check=leakage, schedule_sha256=schedule_receipt['schedule_sha256'],
        schedule_manifest_sha256=SHA(output / 'schedule_manifest.json'),
        runtime=dict(torch=torch.__version__, device='cpu', dtype='float32', threads=1, interop_threads=1,
            nnpack=False, deterministic_algorithms=True), no_evaluation_or_checkpoint_search=True)
    write(output / 'training_register.json', register)
    identity['training_register_sha256'] = SHA(output / 'training_register.json')
    initial = torch.load(initial_path, map_location='cpu', weights_only=True)
    records, histories = {}, {}
    native_x = torch.from_numpy(normalized)
    for arm in ['B', 'C']:
        records[arm], histories[arm] = train_arm(arm, output, config, initial, data, native_x, draws, seeds, identity)
    assert all(histories['B'][i][key] == histories['C'][i][key] for i in range(100)
               for key in ['known_rng_before_sha256', 'known_rng_after_sha256'])
    assert records['B']['initial_state_sha256'] == records['C']['initial_state_sha256']
    verified(initial_path, design['initial_model']['checkpoint_sha256'])
    summary = dict(status='complete', completed_utc=NOW(), identity=identity, initial_checkpoint=str(initial_path.relative_to(ROOT)),
        initial_checkpoint_sha256=SHA(initial_path), arms=records, config=config,
        paired_known_dropout_rng_exact=True, shared_oe_indices_and_dropout_exact=True,
        schedule_manifest_sha256=SHA(output / 'schedule_manifest.json'),
        total_optimizer_steps=200, evaluations_performed=0, selection='Last100 per arm; no validation selection',
        next='Independent A/B/C readout on train fit diagnostics, native development, and frozen source reference cohorts')
    write(output / 'summary.json', summary)
    write(output / 'progress.json', dict(status='complete', completed_arms=['B', 'C'], updated_utc=NOW(), total_steps=200))
    print('ADAPTATION_TRAINING_COMPLETE', str(output / 'summary.json'), flush=True)


def self_check():
    seeds = READ(HERE / 'training_design.json')['paired_schedule']['suggested_seeds']
    labels = np.repeat(np.arange(20), 5)
    rows = [dict(split='train', known=True, y=label, capture_id=f'train_{label}_{session}')
            for label in [1, 3, 7, 13] for session in range(2) for _ in range(1 + session)]
    rows += [dict(split='development', known=True, y=1, capture_id='dev_1'),
             dict(split='development', known=False, y=-1, capture_id='outside')]
    a = schedule(labels, rows, [1, 3, 7, 13], 17, seeds)
    b = schedule(labels, rows, [1, 3, 7, 13], 17, seeds)
    assert all(np.array_equal(a[key], b[key]) for key in a)
    assert set(a['native'].ravel()) == set(range(len(rows) - 2))
    assert a['outside'].min() >= 0 and a['outside'].max() < 17
    raw = np.zeros((len(rows), 3, 30), np.int32)
    raw[:, 1, 0] = 1
    raw[:, 2, 0] = np.arange(len(rows)) + 100
    norm = r.runner.clip(raw)
    assert not any(leakage_check(raw, norm, rows)['collisions'].values())
    def expect_failure(changed_raw, changed_norm, changed_rows, label):
        try:
            leakage_check(changed_raw, changed_norm, changed_rows)
        except ValueError as error:
            assert 'no automatic dropping' in str(error)
        else:
            raise AssertionError('Leakage guard missed ' + label)
    altered = raw.copy(); altered[-1] = raw[0]
    expect_failure(altered, r.runner.clip(altered), rows, 'raw duplicate')
    changed = norm.copy(); changed[-1] = norm[0]
    expect_failure(raw, changed, rows, 'normalization collision')
    changed_rows = [dict(row) for row in rows]; changed_rows[-1]['capture_id'] = rows[0]['capture_id']
    expect_failure(raw, norm, changed_rows, 'session reuse')
    print('SELF_CHECK_PASS: deterministic class-matched schedule, train-only sampling, all native sessions sampled, raw/normalized/session leakage guards; no neural training')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--plan', type=Path)
    group.add_argument('--self-check', action='store_true')
    args = parser.parse_args()
    if args.self_check:
        self_check()
    else:
        with torch.backends.nnpack.flags(enabled=False):
            assert not torch._C._get_nnpack_enabled()
            main(args.plan)
