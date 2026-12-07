"""Train G from a registered expanded native pool; no evaluation or capture."""
from collections import Counter, defaultdict
from pathlib import Path
import argparse
import importlib.util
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

CONFIRMATION_PATH = HERE.parent / '2026-10-04_native_oe_confirmation/train.py'
_spec = importlib.util.spec_from_file_location('native_diversity_confirmation_training', CONFIRMATION_PATH)
confirmation = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(confirmation)
MODES = ['fullpage', 'document_only']
KNOWN = ['youtube', 'instagram', 'spotify', 'snapchat']
OUTSIDE = ['cloudflare', 'discord', 'python']


def verify_sources(plan):
    for rel, digest in plan['sources_sha256'].items():
        base.verified(ROOT / rel, digest)


def modes_from_registered_plans(manifest, hashes):
    """Use capture-plan identity, never infer a page's mode from model output."""
    cases = defaultdict(list)
    for rel, expected in manifest['source_sha256'].items():
        if Path(rel).name != 'plan.json':
            continue
        raw = base.READ(ROOT / rel)
        if not isinstance(raw.get('sessions'), list):
            continue
        assert hashes.get(rel) == expected, f'Capture plan absent/changed in execution registration: {rel}'
        base.verified(ROOT / rel, expected)
        for case in raw['sessions']:
            cases[case['id']].append((case, rel))
    result = {}
    for row in manifest['rows']:
        matches = [(case, path) for case, path in cases[row['capture_id']]
                   if case['service'] == row['service'] and case['split'] == row['split']]
        assert matches, f'No registered capture mode for {row["capture_id"]}'
        values = {case.get('mode', 'fullpage') for case, _ in matches}
        assert len(values) == 1 and values <= set(MODES)
        mode, = values
        expected_from_workload = 'fullpage' if row['workload'] in ['homepage', 'video'] else 'document_only'
        assert row['workload'] in ['homepage', 'video', 'document_only', 'document']
        assert mode == expected_from_workload, f'Mode/workload conflict: {row["capture_id"]}'
        assert row.get('mode', mode) == mode
        assert all(case['workload'] == row['workload'] for case, _ in matches)
        result[row['id']] = dict(mode=mode, capture_plan_paths=sorted({path for _, path in matches}))
    return result


def prepare_pool(plan, protocol):
    path = lambda name: ROOT / plan['paths'][name]
    all_rows, all_arrays, pool_rows, pool_arrays = [], [], [], []
    counts = {}
    for source, prefix in [('old_known', 'old'), ('old_outside', 'new'), ('expanded', 'expanded')]:
        manifest = base.READ(path(prefix + '_manifest'))
        assert manifest['status'] == 'complete' and manifest['class_order'] == protocol['class_order']
        assert base.SHA(path(prefix + '_inputs')) == manifest['inputs_sha256']
        data = confirmation.arrays(path(prefix + '_inputs'))
        assert data['X'].shape == (len(manifest['rows']), 3, 30) and data['X'].dtype == np.int32
        assert np.array_equal(data['y'], [row['y'] for row in manifest['rows']])
        assert set(row['split'] for row in manifest['rows']) <= {'train', 'development'}
        if source == 'expanded':
            assert all(row['split'] == 'train' for row in manifest['rows']), 'Fresh development may not enter this trainer'
        modes = modes_from_registered_plans(manifest, plan['sources_sha256'])
        selected = []
        for index, row in enumerate(manifest['rows']):
            assert row['known'] == (row['y'] >= 0)
            if row['known']:
                assert protocol['class_order'][row['y']] == row['service']
            enriched = dict(row, **modes[row['id']], pool_source=source,
                source_manifest=plan['paths'][prefix + '_manifest'], source_manifest_index=index)
            all_rows.append(enriched)
            all_arrays.append(data['X'][index])
            if row['split'] != 'train':
                continue
            if source == 'old_known':
                assert row['known'] and row['service'] in KNOWN
            elif source == 'old_outside':
                assert not row['known'] and row['service'] in OUTSIDE
            else:
                assert row['role'] == 'main_document' and row['workload'] != 'video'
                assert row['service'] in (KNOWN if row['known'] else OUTSIDE)
            selected.append(enriched)
            pool_rows.append(enriched)
            pool_arrays.append(data['X'][index])
        counts[source] = dict(connections=len(selected), sessions=len({row['capture_id'] for row in selected}))
        if source == 'expanded':
            cells = {(service, mode): {row['capture_id'] for row in selected if row['service'] == service and row['mode'] == mode}
                     for service in KNOWN + OUTSIDE for mode in MODES}
            missing = {service + '/' + mode: len(ids) for (service, mode), ids in cells.items() if len(ids) < 2}
            assert not missing, 'Incomplete expanded training cells; no silent omission: ' + json.dumps(missing)
            assert len(selected) == len({row['capture_id'] for row in selected}) == 28
    assert counts == dict(old_known=dict(connections=18, sessions=16), old_outside=dict(connections=12, sessions=12),
                          expanded=dict(connections=28, sessions=28))
    assert len({row['id'] for row in pool_rows}) == len(pool_rows) == 58
    assert len({row['capture_id'] for row in pool_rows}) == 56
    all_x = np.stack(all_arrays).astype(np.int32)
    normalized = base.r.runner.clip(all_x)
    leakage = base.leakage_check(all_x, normalized, all_rows)
    training_labels = defaultdict(set)
    for row, digest in zip(all_rows, leakage['row_normalized_sha256']):
        if row['split'] == 'train':
            training_labels[digest].add(row['y'])
    assert all(len(labels) == 1 for labels in training_labels.values()), 'Conflicting labels for identical training model input'
    raw = np.stack(pool_arrays).astype(np.int32)
    return raw, pool_rows, dict(counts=counts, rows=pool_rows, train_development_check=leakage,
        contradictory_training_inputs=0, native_connections=58, capture_sessions=56,
        new_development_loaded=False, old_development_in_training=False,
        role_policy='Old video connections retain capture-session grouping; new captures use one main endpoint only')


def expanded_schedule(rows, known_labels, outside_service_labels, seeds):
    """Keep D class/service slots; change only native pool and mode sampling."""
    pools = defaultdict(lambda: defaultdict(list))
    for index, row in enumerate(rows):
        assert row['split'] == 'train'
        pools[(row['service'], row['mode'])][row['capture_id']].append(index)
    assert all(pools[(service, mode)] for service in KNOWN + OUTSIDE for mode in MODES)
    class_to_service = {row['y']: row['service'] for row in rows if row['known']}
    known_modes = np.empty((100, 16), np.int64)
    mode_rng = np.random.default_rng(seeds['known_mode'])
    for step in range(100):
        for label in sorted(class_to_service):
            slots = np.flatnonzero(known_labels[step] == label)
            assert len(slots) == 4
            values = np.array([0, 0, 1, 1], dtype=np.int64)
            mode_rng.shuffle(values)
            known_modes[step, slots] = values
    outside_modes = np.empty((100, 16), np.int64)
    mode_rng = np.random.default_rng(seeds['outside_mode'])
    for service_index in range(3):
        slots = np.flatnonzero(outside_service_labels.ravel() == service_index)
        values = np.arange(len(slots), dtype=np.int64) % 2
        mode_rng.shuffle(values)
        outside_modes.ravel()[slots] = values
        assert abs(int((values == 0).sum()) - int((values == 1).sum())) <= 1

    def sample(services, modes, seed):
        rng = np.random.default_rng(seed)
        output = np.empty((100, 16), np.int64)
        for index in np.ndindex(output.shape):
            candidates = pools[(services[index], MODES[int(modes[index])])]
            sessions = sorted(candidates)
            session = sessions[int(rng.integers(len(sessions)))]
            output[index] = rng.choice(candidates[session])
        return output

    known_services = np.vectorize(class_to_service.__getitem__)(known_labels)
    outside_services = np.asarray(OUTSIDE)[outside_service_labels]
    known = sample(known_services, known_modes, seeds['known_session'])
    outside = sample(outside_services, outside_modes, seeds['outside_session'])
    assert np.array_equal(np.asarray([row['y'] for row in rows])[known], known_labels)
    assert all(rows[int(index)]['y'] == -1 for index in outside.flat)
    assert all(rows[int(outside[index])]['service'] == outside_services[index] for index in np.ndindex(outside.shape))
    result = dict(known_indices=known, outside_indices=outside, known_modes=known_modes, outside_modes=outside_modes,
                  known_labels=known_labels.copy(), outside_service_labels=outside_service_labels.copy())
    receipts = {}
    for name, indices in [('known', known), ('outside', outside)]:
        receipts[name] = dict(service_mode_draws=dict(Counter(rows[int(i)]['service'] + '/' + rows[int(i)]['mode'] for i in indices.flat)),
            capture_session_draws=dict(Counter(rows[int(i)]['capture_id'] for i in indices.flat)),
            connection_draws=dict(Counter(rows[int(i)]['id'] for i in indices.flat)),
            unique_sampled_sessions=len({rows[int(i)]['capture_id'] for i in indices.flat}),
            unique_sampled_connections=len(np.unique(indices)))
    return result, dict(seeds=seeds, draws=receipts, known_mode_balance='2 per mode per class per step',
        outside_mode_balance='Per service fullpage/document_only total counts differ by at most1',
        source_and_class_service_slots_unchanged=True, session_then_connection_uniform=True)


def train_g(folder, config, initial, data, pool_x, draws, native, seeds, identity, d_history):
    model = base.teacher.make_model(config)
    model.load_state_dict(initial, strict=True)
    initial_digest = base.state_digest(initial)
    assert base.state_digest(model.state_dict()) == initial_digest
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 897641
    buffers = {name: value.clone() for name, value in model.named_buffers()
               if name.endswith(('running_mean', 'running_var', 'num_batches_tracked'))}
    model.train()
    assert all(not module.training for module in model.modules() if isinstance(module, torch.nn.modules.batchnorm._BatchNorm))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=1e-4, betas=(.9, .999), eps=1e-8)
    torch.manual_seed(seeds['known_dropout'])
    history = []
    started = time.monotonic()
    for step in range(100):
        step_started = time.monotonic()
        x = torch.cat([data['source'][draws['common_source'][step]], pool_x[native['known_indices'][step]]])
        y = torch.from_numpy(np.concatenate([draws['common_labels'][step], draws['native_labels'][step]]))
        before = base.ARRAY_SHA(torch.get_rng_state().numpy(), 'uint8')
        known_loss = F.cross_entropy(model(x), y)
        after = torch.get_rng_state().clone()
        after_sha = base.ARRAY_SHA(after.numpy(), 'uint8')
        assert before == d_history[step]['known_rng_before_sha256']
        assert after_sha == d_history[step]['known_rng_after_sha256']
        ox = torch.cat([data['outside'][draws['outside'][step, :48]], pool_x[native['outside_indices'][step]]])
        assert x.shape == ox.shape == (64, 3, 30)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seeds['outside_dropout_base'] + step)
            outside_loss = base.uniform_loss(model(ox))
        assert torch.equal(torch.get_rng_state(), after)
        loss = known_loss + .1 * outside_loss
        assert torch.isfinite(loss)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float('inf'), error_if_nonfinite=True)
        optimizer.step()
        history.append(dict(step=step + 1, known_ce=float(known_loss.detach()), outside_uniform_ce=float(outside_loss.detach()),
            objective=float(loss.detach()), gradient_norm=float(norm), seconds=time.monotonic() - step_started,
            known_rng_before_sha256=before, known_rng_after_sha256=after_sha))
        if step == 0 or (step + 1) % 10 == 0:
            base.write(folder / 'history.json', history)
            base.write(folder / 'progress.json', dict(status='training', seed=config['seed'], arm='G', step=step + 1))
            print('NATIVE_DIVERSITY_STEP', json.dumps(dict(seed=config['seed'], step=step + 1, known_ce=history[-1]['known_ce'])), flush=True)
    state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
    assert all(torch.isfinite(value).all() for value in state.values())
    assert all(torch.equal(dict(model.named_buffers())[name], value) for name, value in buffers.items())
    delta = {name: dict(changed_elements=int(torch.count_nonzero(state[name] != original)),
        max_abs_delta=float((state[name] - original).abs().max()))
        for name, original in initial.items() if original.is_floating_point()}
    assert any(value['changed_elements'] for value in delta.values())
    torch.save(state, folder / 'last.pt.tmp')
    (folder / 'last.pt.tmp').replace(folder / 'last.pt')
    base.write(folder / 'history.json', history)
    base.write(folder / 'parameter_changes.json', delta)
    metrics = dict(status='complete', seed=config['seed'], arm='G', config=config, steps=100, identity=identity,
        checkpoint_path=str((folder / 'last.pt').relative_to(ROOT)), checkpoint_sha256=base.SHA(folder / 'last.pt'),
        history_sha256=base.SHA(folder / 'history.json'), parameter_changes_sha256=base.SHA(folder / 'parameter_changes.json'),
        initial_state_sha256=initial_digest, final_state_sha256=base.state_digest(state),
        bn_buffers_unchanged=True, finite_state=True, trainable_parameters=897641, paired_known_rng_exact=True,
        first_step_known_loss_comparison='Not required: G native inputs differ from D',
        optimization_seconds=time.monotonic() - started, known_draws=6400, native_known_draws=1600,
        source_oe_draws=4800, native_oe_draws=1600, source_consistency_loss_used=False,
        training_student_forward_batches=200, training_student_forward_rows=12800,
        training_target_forward_rows=0, development_forward_rows=0, evaluations_performed=0, calibration_fits=0,
        selection='Last100; no model evaluation, target inference or development selection')
    base.write(folder / 'metrics.json', metrics)
    return metrics


def main(plan_path):
    plan_path = plan_path.resolve()
    plan = base.READ(plan_path)
    assert plan['status'] == 'registered_before_training' and plan['seeds'] == [42, 43, 44] and plan['steps'] == 100
    path = lambda name: ROOT / plan['paths'][name]
    assert path('trainer').resolve() == Path(__file__).resolve()
    required = [Path(__file__), Path(base.__file__), CONFIRMATION_PATH] + [path(name) for name in plan['paths']]
    assert all(str(p.relative_to(ROOT)) in plan['sources_sha256'] for p in required), 'Pending execution sources not registered'
    verify_sources(plan)
    design, original_design, protocol = base.READ(path('design')), base.READ(path('original_design')), base.READ(path('protocol'))
    assert design['arm'] == 'G' and design['seeds'] == plan['seeds']
    readiness = base.READ(path('readiness'))
    assert readiness['status'] == 'ready_for_execution_registration'
    assert not any(readiness['native_split_check']['collisions'].values())
    assert not any(readiness['contradictory_training_inputs'].values())
    base.r.runner.legacy.CLASSES = protocol['class_order']
    raw_pool, rows, pool_receipt = prepare_pool(plan, protocol)
    pool_x = torch.from_numpy(base.r.runner.clip(raw_pool))
    assert plan['output_dir'] == 'runs'
    output = HERE / 'runs'
    assert not output.exists(), 'Existing run: inspect its live process/results instead of restarting'
    output.mkdir()
    np.savez_compressed(output / 'native_pool.npz', X=raw_pool, y=np.asarray([row['y'] for row in rows], dtype=np.int64))
    pool_receipt.update(status='complete', native_pool_sha256=base.SHA(output / 'native_pool.npz'),
                        inputs_sha256=base.SHA(output / 'native_pool.npz'))
    base.write(output / 'native_pool_manifest.json', pool_receipt)
    summaries = {}
    for seed in plan['seeds']:
        entry = plan['per_seed'][str(seed)]
        for key in ['base_training_summary', 'base_schedule', 'native_oe_schedule', 'control_B_metrics', 'control_D_metrics']:
            assert entry[key] in plan['sources_sha256']
        initial_info = protocol['seeds'][str(seed)]['models']['original']
        assert entry['initial_model'] == initial_info
        initial_path = ROOT / initial_info['checkpoint_path']
        base.verified(initial_path, initial_info['checkpoint_sha256'])
        control_d = base.READ(ROOT / entry['control_D_metrics'])
        assert control_d['status'] == 'complete' and control_d['steps'] == 100
        base.verified(ROOT / control_d['checkpoint_path'], control_d['checkpoint_sha256'])
        history_path = (ROOT / entry['control_D_metrics']).parent / 'history.json'
        base.verified(history_path, control_d['history_sha256'])
        d_history = base.READ(history_path)
        assert [row['step'] for row in d_history] == list(range(1, 101))
        config = entry['config']
        assert config == control_d['config']
        expected = dict(seed=seed, model='M2', tap='refined', freeze='none', bn_freeze=True, bn_affine_freeze=False,
            lr=1e-5, batch=64, weight_decay=1e-4, oe_weight=.1, lr_mult=1., l2sp=0., ldifs=0.,
            schedule='constant', warmup_epochs=0., train_input='500ms', optimizer_steps=100, drop=None,
            continuation_checkpoint_sha256=initial_info['checkpoint_sha256'])
        assert all(config.get(key) == value for key, value in expected.items())
        offset = 1000 * (seed - 42)
        seeds = entry['rng_seeds']
        assert seeds == {key: value + offset for key, value in original_design['paired_schedule']['suggested_seeds'].items()}
        assert entry['outside_service_seed'] == 2026100311 + offset and entry['outside_session_seed'] == 2026100312 + offset
        assert entry['native_sampling_seeds'] == dict(known_mode=2026100411 + offset, known_session=2026100412 + offset,
            outside_mode=2026100413 + offset, outside_session=2026100414 + offset)
        data = base.load_sources(original_design) if seed == 42 else confirmation.source_data(seed, entry, original_design, protocol['class_order'], plan['sources_sha256'])
        old_rows = base.READ(path('old_manifest'))['rows']
        classes = sorted(protocol['class_order'].index(name) for name in KNOWN)
        draws = confirmation.arrays(ROOT / entry['base_schedule'])
        expected_draws = base.schedule(data['y'].numpy(), old_rows, classes, len(data['outside']), seeds)
        assert set(draws) == set(expected_draws) and all(np.array_equal(draws[key], expected_draws[key]) for key in draws)
        old_outside = confirmation.arrays(path('new_inputs'))
        outside_rows = base.READ(path('new_manifest'))['rows']
        old_oe = confirmation.arrays(ROOT / entry['native_oe_schedule'])
        expected_oe, _ = confirmation.native_oe_schedule(outside_rows, old_outside['y'], entry['outside_service_seed'], entry['outside_session_seed'])
        assert set(old_oe) == set(expected_oe) and all(np.array_equal(old_oe[key], expected_oe[key]) for key in old_oe)
        schedule_sha = base.SHA(ROOT / entry['base_schedule'])
        oe_sha = base.SHA(ROOT / entry['native_oe_schedule'])
        assert schedule_sha == control_d['identity'].get('schedule_sha256', control_d['identity'].get('original_schedule_sha256'))
        assert oe_sha == control_d['identity']['native_oe_schedule_sha256']
        native, native_receipt = expanded_schedule(rows, draws['native_labels'], old_oe['service_indices'], entry['native_sampling_seeds'])
        folder = output / f'seed{seed}'
        folder.mkdir()
        np.savez_compressed(folder / 'native_schedule.npz', **native)
        base.write(folder / 'native_schedule_manifest.json', native_receipt)
        initial = torch.load(initial_path, map_location='cpu', weights_only=True)
        assert base.state_digest(initial) == control_d['initial_state_sha256']
        identity = dict(plan_sha256=base.SHA(plan_path), trainer_sha256=base.SHA(Path(__file__)), seed=seed,
            base_schedule_sha256=schedule_sha, native_oe_schedule_sha256=oe_sha,
            expanded_native_schedule_sha256=base.SHA(folder / 'native_schedule.npz'),
            native_pool_sha256=base.SHA(output / 'native_pool.npz'), native_pool_manifest_sha256=base.SHA(output / 'native_pool_manifest.json'),
            control_D_checkpoint_sha256=control_d['checkpoint_sha256'])
        register = dict(status='registered_before_optimizer_execution', registered_utc=base.NOW(), identity=identity,
            seed=seed, config=config, initial_checkpoint=str(initial_path.relative_to(ROOT)),
            initial_checkpoint_sha256=base.SHA(initial_path), initial_state_sha256=base.state_digest(initial),
            source_equivalence=data['equivalence'], native_sampling=native_receipt,
            known_labels_sha256=base.ARRAY_SHA(np.concatenate([draws['common_labels'], draws['native_labels']], axis=1), '<i8'),
            source_known_indices_sha256=base.ARRAY_SHA(draws['common_source'], '<i8'),
            source_outside_indices_sha256=base.ARRAY_SHA(draws['outside'][:, :48], '<i8'),
            native_service_indices_sha256=base.ARRAY_SHA(old_oe['service_indices'], '<i8'),
            source_slots_and_class_service_slots_exact_D=True, native_pool_and_mode_sampling_changed=True,
            runtime=dict(torch=torch.__version__, device='cpu', dtype='float32', threads=1, interop_threads=1,
                nnpack=False, deterministic_algorithms=True), new_neural_fits=1, evaluations_performed=0,
            first_known_loss_may_differ=True, fresh_development_loaded=False,
            selection='Last100; CE64+.1uniformOE64; no consistency targets or scoring')
        base.write(folder / 'training_register.json', register)
        identity['training_register_sha256'] = base.SHA(folder / 'training_register.json')
        base.write(folder / 'config.json', config)
        base.write(output / 'progress.json', dict(status='training', seed=seed, completed_seeds=list(summaries)))
        metrics = train_g(folder, config, initial, data, pool_x, draws, native, seeds, identity, d_history)
        verify_sources(plan)
        summary = dict(status='complete', seed=seed, completed_utc=base.NOW(), identity=identity, config=config,
            initial_checkpoint=str(initial_path.relative_to(ROOT)), initial_checkpoint_sha256=base.SHA(initial_path),
            arms={'G': metrics}, new_neural_fits=1, total_optimizer_steps=100, evaluations_performed=0,
            calibration_fits=0, paired_known_dropout_rng_exact=True, source_slots_and_class_service_slots_exact_D=True,
            fresh_development_loaded=False, selection='Last100')
        base.write(folder / 'summary.json', summary)
        base.write(folder / 'progress.json', dict(status='complete', seed=seed, arm='G', step=100))
        summaries[str(seed)] = summary
    verify_sources(plan)
    base.write(output / 'summary.json', dict(status='complete', completed_utc=base.NOW(),
        plan_sha256=base.SHA(plan_path), trainer_sha256=base.SHA(Path(__file__)), seeds=summaries,
        new_neural_fits=3, total_optimizer_steps=300, training_target_forward_rows=0,
        development_forward_rows=0, evaluations_performed=0, calibration_fits=0,
        fresh_development_loaded=False, development_selection=False, sources_unchanged=True,
        native_pool_manifest_sha256=base.SHA(output / 'native_pool_manifest.json')))
    base.write(output / 'progress.json', dict(status='complete', completed_seeds=[42, 43, 44], total_steps=300))
    print('NATIVE_DIVERSITY_TRAINING_COMPLETE', output / 'summary.json', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, default=HERE / 'training_plan.json')
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    with torch.backends.nnpack.flags(enabled=False):
        main(args.plan)
