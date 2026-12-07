"""Registered seed43/44 B/C/D confirmation; no calibration or evaluation."""
from collections import Counter, defaultdict
from pathlib import Path
import argparse
import hashlib
import json
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / '2026-10-03_domain_adaptation'))
import train_pilot as base


def arrays(path):
    with np.load(path, allow_pickle=False) as file:
        return {key: file[key] for key in file.files}


def source_data(seed, entry, design, class_order, source_hashes):
    """Recreate each seed's original fixed SIZE mixture and compare all arrays."""
    raw_path, augmented_path = ROOT / entry['source_raw_path'], ROOT / entry['source_augmented_path']
    for path in [raw_path, augmented_path]:
        base.verified(path, source_hashes[str(path.relative_to(ROOT))])
    manifest_path = ROOT / entry['initial_model']['class_order_source']
    base.verified(manifest_path, source_hashes[str(manifest_path.relative_to(ROOT))])
    manifest = base.READ(manifest_path)
    assert manifest['seed'] == seed and manifest['classes'] == class_order
    assert base.SHA(raw_path) == manifest['original_sha256']
    assert base.SHA(augmented_path) == manifest['artifacts'][f'train_seed{seed}.npz']
    raw, saved = arrays(raw_path), arrays(augmented_path)
    assert raw['X'].shape == (100000, 3, 30) and raw['X'].dtype == np.int32
    assert np.array_equal(np.bincount(raw['y'], minlength=20), [5000] * 20)
    assert len(np.unique(raw['id'])) == 100000 and np.char.startswith(raw['date'], '202501').all()
    recreated, mask = base.mixture(raw, budget=5000)
    assert set(saved) == set(recreated)
    assert all(np.array_equal(saved[key], recreated[key]) for key in saved), 'Augmented source differs from deterministic original recipe'
    assert hashlib.sha256(mask.tobytes()).hexdigest() == manifest['mask_sha256']
    assert int(mask.sum()) == manifest['selected_augmented_rows'] == 25000
    changed = int(np.any(saved['X'] != raw['X'], axis=(1, 2)).sum())
    assert changed == manifest['changed_rows']
    outside = design['source_outside']
    outside_path = ROOT / outside['path']
    base.verified(outside_path, outside['sha256'])
    base.verified(outside_path, source_hashes[outside['path']])
    negatives = arrays(outside_path)
    eligible = negatives['y'] < 0
    assert eligible.sum() == 10000 and np.char.startswith(negatives['date'][eligible], '202501').all()
    assert not np.intersect1d(raw['id'], negatives['id'][eligible]).size
    # The February IDs are checked only for disjointness, never model selection.
    validation_path = base.r.LAB / 'data/validation.npz'
    base.verified(validation_path, manifest['artifacts']['validation.npz'])
    validation_ids = arrays(validation_path)['id']
    assert not np.intersect1d(raw['id'], validation_ids).size
    assert not np.intersect1d(negatives['id'][eligible], validation_ids).size
    source500 = base.r.cropped(saved['X'], 500)
    negative500 = base.r.cropped(negatives['X'][eligible], 500)
    assert base.ARRAY_SHA(negative500, '<i4') == outside['raw500_X_sha256']
    assert base.ARRAY_SHA(negatives['id'][eligible], '<u4') == outside['training_ids_little_endian_uint32_sha256']
    return dict(source=torch.from_numpy(base.r.runner.clip(source500)), y=torch.from_numpy(raw['y']),
        outside=torch.from_numpy(base.r.runner.clip(negative500)),
        equivalence=dict(seed=seed, source_raw_sha256=base.SHA(raw_path),
            source_augmented_sha256=base.SHA(augmented_path), all_augmented_arrays_recreated_exactly=True,
            source_raw500_sha256=base.ARRAY_SHA(source500, '<i4'), source_ids_sha256=base.ARRAY_SHA(raw['id'], '<u4'),
            source_outside_raw500_sha256=outside['raw500_X_sha256'], augmented_rows=25000,
            changed_rows=changed, source_known_outside_id_overlap=0, source_training_validation_id_overlap=0))


def native_oe_schedule(rows, labels, service_seed, session_seed):
    services = ['cloudflare', 'discord', 'python']
    pools = {service: [i for i, row in enumerate(rows) if row['split'] == 'train' and row['service'] == service]
             for service in services}
    assert all(len(ids) == 4 for ids in pools.values())
    assert all(len({rows[i]['capture_id'] for i in ids}) == 4 for ids in pools.values())
    assert all(labels[i] == -1 and not rows[i]['known'] for ids in pools.values() for i in ids)
    assert sum(row['split'] == 'train' for row in rows) == 12
    service_indices = np.arange(1600, dtype=np.int64) % 3
    np.random.default_rng(service_seed).shuffle(service_indices)
    service_indices = service_indices.reshape(100, 16)
    indices = np.empty((100, 16), np.int64)
    rng = np.random.default_rng(session_seed)
    for index in np.ndindex(indices.shape):
        indices[index] = rng.choice(pools[services[int(service_indices[index])]])
    counts = np.bincount(service_indices.ravel(), minlength=3)
    assert counts.max() - counts.min() == 1
    assert all(rows[int(i)]['split'] == 'train' and labels[int(i)] == -1 for i in indices.flat)
    return dict(indices=indices, service_indices=service_indices), dict(services=services,
        counts=dict(zip(services, map(int, counts))),
        session_draws=dict(Counter(rows[int(i)]['capture_id'] for i in indices.flat)),
        unique_native_training_connections=len(np.unique(indices)), no_development_rows=True,
        preserved_source_oe_slots='same source OE schedule[:, :48]', native_oe_slots='48:64',
        source_oe_draws=4800, native_oe_draws=1600, services_excluded=['bing'])


def train_d(output, config, initial, data, native_known, native_outside, draws, oe_draws, seeds, identity, control, control_history):
    """Seed-independent D: same C known inputs; replace last16 source OE slots."""
    folder = output / 'D'
    folder.mkdir(exist_ok=False)
    model = base.teacher.make_model(config)
    model.load_state_dict(initial, strict=True)
    initial_digest = base.state_digest(initial)
    assert base.state_digest(model.state_dict()) == control['initial_state_sha256'] == initial_digest
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 897641
    bn = {name: value.clone() for name, value in model.named_buffers()
          if name.endswith(('running_mean', 'running_var', 'num_batches_tracked'))}
    model.train()
    assert all(not m.training for m in model.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=1e-4, betas=(.9, .999), eps=1e-8)
    base.write(folder / 'config.json', config)
    torch.manual_seed(seeds['known_dropout'])
    history = []
    started = time.monotonic()
    for step in range(100):
        step_start = time.monotonic()
        x = torch.cat([data['source'][draws['common_source'][step]], native_known[draws['native'][step]]])
        y = torch.from_numpy(np.concatenate([draws['common_labels'][step], draws['native_labels'][step]]))
        before = base.ARRAY_SHA(torch.get_rng_state().numpy(), 'uint8')
        known = F.cross_entropy(model(x), y)
        after = torch.get_rng_state().clone()
        after_sha = base.ARRAY_SHA(after.numpy(), 'uint8')
        assert before == control_history[step]['known_rng_before_sha256']
        assert after_sha == control_history[step]['known_rng_after_sha256']
        if step == 0:
            assert float(known.detach()) == control_history[0]['known_ce']
        ox = torch.cat([data['outside'][draws['outside'][step, :48]], native_outside[oe_draws['indices'][step]]])
        assert x.shape == ox.shape == (64, 3, 30)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seeds['outside_dropout_base'] + step)
            outside = base.uniform_loss(model(ox))
        assert torch.equal(torch.get_rng_state(), after)
        loss = known + .1 * outside
        assert torch.isfinite(loss)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float('inf'), error_if_nonfinite=True)
        optimizer.step()
        history.append(dict(step=step + 1, known_ce=float(known.detach()), outside_uniform_ce=float(outside.detach()),
            objective=float(loss.detach()), gradient_norm=float(norm), seconds=time.monotonic() - step_start,
            known_rng_before_sha256=before, known_rng_after_sha256=after_sha))
        if step == 0 or (step + 1) % 10 == 0:
            base.write(folder / 'history.json', history)
            base.write(output / 'progress.json', dict(status='training', seed=config['seed'], arm='D', step=step + 1,
                completed_arms=['B', 'C'], updated_utc=base.NOW()))
            print('NATIVE_OE_CONFIRMATION_STEP', json.dumps(dict(seed=config['seed'], arm='D', step=step + 1,
                known_ce=history[-1]['known_ce'], outside_ce=history[-1]['outside_uniform_ce'])), flush=True)
    state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
    assert all(torch.isfinite(value).all() for value in state.values())
    assert all(torch.equal(dict(model.named_buffers())[name], value) for name, value in bn.items())
    delta = {name: dict(changed_elements=int(torch.count_nonzero(state[name] != original)),
        max_abs_delta=float((state[name] - original).abs().max()))
        for name, original in initial.items() if original.is_floating_point()}
    assert any(value['changed_elements'] for value in delta.values())
    torch.save(state, folder / 'last.pt.tmp')
    (folder / 'last.pt.tmp').replace(folder / 'last.pt')
    base.write(folder / 'history.json', history)
    base.write(folder / 'parameter_changes.json', delta)
    metrics = dict(status='complete', arm='D', seed=config['seed'], config=config, steps=100, identity=identity,
        checkpoint_path=str((folder / 'last.pt').relative_to(ROOT)), checkpoint_sha256=base.SHA(folder / 'last.pt'),
        history_sha256=base.SHA(folder / 'history.json'), parameter_changes_sha256=base.SHA(folder / 'parameter_changes.json'),
        initial_state_sha256=initial_digest, final_state_sha256=base.state_digest(state),
        bn_buffers_unchanged=True, finite_state=True, paired_known_rng_exact=True, first_step_known_loss_exact=True,
        trainable_parameters=897641, optimization_seconds=time.monotonic() - started,
        known_draws=6400, native_draws=1600, native_known_draws=1600, outside_draws=6400,
        source_oe_draws=4800, native_oe_draws=1600, selection='Last100; no neural evaluation or checkpoint selection')
    base.write(folder / 'metrics.json', metrics)
    return metrics, history


def main(plan_path):
    plan_path = plan_path.resolve()
    plan = base.READ(plan_path)
    assert plan['status'] == 'registered_before_training' and plan['steps'] == 100 and plan['seeds'] == [43, 44]
    path = lambda name: ROOT / plan['paths'][name]
    assert path('trainer').resolve() == Path(__file__).resolve()
    for rel, digest in plan['sources_sha256'].items():
        base.verified(ROOT / rel, digest)
    required = [Path(__file__), Path(base.__file__), path('protocol'), path('original_design'),
                path('original_plan'), path('old_inputs'), path('old_manifest'), path('new_inputs'),
                path('new_manifest'), path('readiness'), path('pilot_readout'), path('evaluator')]
    assert all(str(p.relative_to(ROOT)) in plan['sources_sha256'] for p in required)
    design, protocol, readiness = base.READ(path('original_design')), base.READ(path('protocol')), base.READ(path('readiness'))
    assert readiness['status'] == 'ready_for_execution_registration'
    assert not any(readiness['train_development_collisions'].values())
    assert not any(readiness['contradictory_training_inputs'].values())
    base.r.runner.legacy.CLASSES = protocol['class_order']
    old_manifest, new_manifest = base.READ(path('old_manifest')), base.READ(path('new_manifest'))
    assert old_manifest['class_order'] == new_manifest['class_order'] == protocol['class_order']
    assert old_manifest['status'] == new_manifest['status'] == 'complete'
    assert base.SHA(path('old_inputs')) == old_manifest['inputs_sha256']
    assert base.SHA(path('new_inputs')) == new_manifest['inputs_sha256']
    old_data, new_data = arrays(path('old_inputs')), arrays(path('new_inputs'))
    old_rows, new_rows = old_manifest['rows'], new_manifest['rows']
    for data, rows in [(old_data, old_rows), (new_data, new_rows)]:
        assert data['X'].shape == (len(rows), 3, 30) and data['X'].dtype == np.int32
        assert np.array_equal(data['y'], [row['y'] for row in rows])
        assert set(row['split'] for row in rows) <= {'train', 'development'}
    native_known = torch.from_numpy(base.r.runner.clip(old_data['X']))
    native_outside = torch.from_numpy(base.r.runner.clip(new_data['X']))
    combined_rows = old_rows + new_rows
    leakage = base.leakage_check(np.concatenate([old_data['X'], new_data['X']]),
        np.concatenate([native_known.numpy(), native_outside.numpy()]), combined_rows)
    # Check conflicting training targets independently of the saved admission receipt.
    labels_by_hash = defaultdict(set)
    for row, digest in zip(combined_rows, leakage['row_normalized_sha256']):
        if row['split'] == 'train':
            labels_by_hash[digest].add(row['y'])
    assert all(len(labels) == 1 for labels in labels_by_hash.values()), 'Contradictory training labels for identical normalized input'
    classes = sorted(protocol['class_order'].index(name) for name in ['youtube', 'snapchat', 'instagram', 'spotify'])
    assert all(len({row['capture_id'] for row in old_rows if row['split'] == 'train' and row['y'] == label}) == 4 for label in classes)
    assert set(row['y'] for row in old_rows if row['split'] == 'train') == set(classes)
    assert plan['output_dir'] == 'runs'
    output = HERE / plan['output_dir']
    assert not output.exists(), 'Existing run: inspect its live process/results instead of restarting'
    output.mkdir()
    summaries = {}
    for seed in plan['seeds']:
        entry = plan['per_seed'][str(seed)]
        initial_info = protocol['seeds'][str(seed)]['models']['original']
        assert entry['initial_model'] == initial_info
        initial_path = ROOT / initial_info['checkpoint_path']
        base.verified(initial_path, initial_info['checkpoint_sha256'])
        offset = 1000 * (seed - 42)
        seeds = entry['rng_seeds']
        assert seeds == {key: value + offset for key, value in design['paired_schedule']['suggested_seeds'].items()}
        assert entry['outside_service_seed'] == 2026100311 + offset
        assert entry['outside_session_seed'] == 2026100312 + offset
        config = entry['config']
        expected = dict(seed=seed, model='M2', tap='refined', freeze='none', bn_freeze=True,
            bn_affine_freeze=False, lr=1e-5, batch=64, weight_decay=1e-4, oe_weight=.1,
            lr_mult=1., l2sp=0., ldifs=0., schedule='constant', warmup_epochs=0.,
            train_input='500ms', optimizer_steps=100, drop=None,
            continuation_checkpoint_sha256=initial_info['checkpoint_sha256'])
        assert all(config.get(key) == value for key, value in expected.items()), 'Changed confirmation recipe'
        assert base.teacher.settings(config) == config
        data = source_data(seed, entry, design, protocol['class_order'], plan['sources_sha256'])
        draws = base.schedule(data['y'].numpy(), old_rows, classes, len(data['outside']), seeds)
        identical = np.all(data['source'].numpy()[draws['substitute_source']] == native_known.numpy()[draws['native']], axis=(2, 3))
        assert not identical.any(), 'Native known replacement did not change the model input'
        oe_draws, oe_receipt = native_oe_schedule(new_rows, new_data['y'], entry['outside_service_seed'], entry['outside_session_seed'])
        unchanged_oe = np.all(data['outside'].numpy()[draws['outside'][:, 48:]] == native_outside.numpy()[oe_draws['indices']], axis=(2, 3))
        assert not unchanged_oe.any(), 'Native outside replacement did not change the model input'
        folder = output / f'seed{seed}'
        folder.mkdir()
        np.savez_compressed(folder / 'schedule.npz', **draws)
        np.savez_compressed(folder / 'native_oe_schedule.npz', **oe_draws)
        base.write(folder / 'native_oe_schedule_manifest.json', oe_receipt)
        initial = torch.load(initial_path, map_location='cpu', weights_only=True)
        identity = dict(plan_sha256=base.SHA(plan_path), trainer_sha256=base.SHA(Path(__file__)), seed=seed,
            base_trainer_sha256=base.SHA(Path(base.__file__)), schedule_sha256=base.SHA(folder / 'schedule.npz'),
            native_oe_schedule_sha256=base.SHA(folder / 'native_oe_schedule.npz'),
            old_inputs_sha256=base.SHA(path('old_inputs')), new_inputs_sha256=base.SHA(path('new_inputs')))
        register = dict(status='registered_before_optimizer_execution', registered_utc=base.NOW(), identity=identity,
            seed=seed, config=config, initial_checkpoint=str(initial_path.relative_to(ROOT)),
            initial_checkpoint_sha256=base.SHA(initial_path), initial_state_sha256=base.state_digest(initial),
            source_equivalence=data['equivalence'], native_split_check=leakage,
            common_source_class_counts=np.bincount(draws['common_labels'].ravel(), minlength=20).tolist(),
            native_known_session_draws=dict(Counter(old_rows[int(i)]['capture_id'] for i in draws['native'].flat)),
            native_oe_schedule_manifest_sha256=base.SHA(folder / 'native_oe_schedule_manifest.json'),
            same_paired_labels=True, identical_source_oe_B_C=True, identical_first48_source_oe_C_D=True,
            runtime=dict(torch=torch.__version__, device='cpu', dtype='float32', threads=1, interop_threads=1,
                nnpack=False, deterministic_algorithms=True), new_neural_fits=3, evaluations_performed=0,
            selection='Last100 per arm, no checkpoint search/calibration/development scoring')
        base.write(folder / 'training_register.json', register)
        identity['training_register_sha256'] = base.SHA(folder / 'training_register.json')
        base.write(output / 'progress.json', dict(status='training', seed=seed, completed_seeds=list(summaries), updated_utc=base.NOW()))
        records, histories = {}, {}
        for arm in ['B', 'C']:
            records[arm], histories[arm] = base.train_arm(arm, folder, config, initial, data, native_known, draws, seeds, identity)
        records['D'], histories['D'] = train_d(folder, config, initial, data, native_known, native_outside,
            draws, oe_draws, seeds, identity, records['C'], histories['C'])
        assert all(histories['B'][step][key] == histories['C'][step][key] == histories['D'][step][key]
                   for step in range(100) for key in ['known_rng_before_sha256', 'known_rng_after_sha256'])
        assert len({record['initial_state_sha256'] for record in records.values()}) == 1
        for rel, digest in plan['sources_sha256'].items():
            base.verified(ROOT / rel, digest)
        summary = dict(status='complete', seed=seed, completed_utc=base.NOW(), identity=identity, config=config,
            initial_checkpoint=str(initial_path.relative_to(ROOT)), initial_checkpoint_sha256=base.SHA(initial_path),
            arms=records, new_neural_fits=3, total_optimizer_steps=300, evaluations_performed=0,
            paired_known_dropout_rng_exact=True, first_C_D_known_loss_exact=True,
            source_oe_B_C_identical=True, source_oe_first48_C_D_identical=True,
            native_oe_dropout_shape_and_rng_identical=True, selection='Last100 per arm')
        base.write(folder / 'summary.json', summary)
        base.write(folder / 'progress.json', dict(status='complete', seed=seed, completed_arms=['B', 'C', 'D'], total_steps=300))
        summaries[str(seed)] = summary
    for rel, digest in plan['sources_sha256'].items():
        base.verified(ROOT / rel, digest)
    base.write(output / 'summary.json', dict(status='complete', completed_utc=base.NOW(),
        plan_sha256=base.SHA(plan_path), trainer_sha256=base.SHA(Path(__file__)), seeds=summaries,
        new_neural_fits=6, total_optimizer_steps=600, evaluations_performed=0,
        calibration_fits=0, development_selection=False, sources_unchanged=True))
    base.write(output / 'progress.json', dict(status='complete', completed_seeds=[43, 44], new_neural_fits=6, total_steps=600))
    print('NATIVE_OE_CONFIRMATION_TRAINING_COMPLETE', output / 'summary.json', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, default=HERE / 'plan.json')
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    with torch.backends.nnpack.flags(enabled=False):
        main(args.plan)
