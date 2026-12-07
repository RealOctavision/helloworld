"""Train F known-only source consistency; reuse E targets without new forwards."""
from pathlib import Path
import argparse
import importlib.util
import json
import shutil
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / '2026-10-03_domain_adaptation'))
import train_pilot as base

# Avoid collisions with the other experiment files also named train.py.
CONFIRMATION_PATH = HERE.parent / '2026-10-04_native_oe_confirmation/train.py'
_spec = importlib.util.spec_from_file_location('source_consistency_confirmation_training', CONFIRMATION_PATH)
confirmation = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(confirmation)


def verify_sources(plan):
    for rel, digest in plan['sources_sha256'].items():
        base.verified(ROOT / rel, digest)


def control_record(path):
    record = base.READ(path)
    assert record['status'] == 'complete' and record['steps'] == 100
    assert record['bn_buffers_unchanged'] and record['finite_state'] and record['trainable_parameters'] == 897641
    base.verified(ROOT / record['checkpoint_path'], record['checkpoint_sha256'])
    base.verified(path.parent / 'history.json', record['history_sha256'])
    history = base.READ(path.parent / 'history.json')
    assert [row['step'] for row in history] == list(range(1, 101))
    return record, history


def reuse_targets(folder, entry, control, draws):
    """Reuse hash-bound E teacher logits; only known48 can enter F loss."""
    cached_path = ROOT / entry['cached_targets_path']
    expected_sha = entry['cached_targets_sha256']
    base.verified(cached_path, expected_sha)
    cached_metrics = base.READ(ROOT / entry['cached_target_metrics_path'])
    assert cached_metrics['status'] == 'complete' and cached_metrics['arm'] == 'E'
    assert cached_metrics['steps'] == 100 and cached_metrics['config']['seed'] == entry['config']['seed']
    assert cached_metrics['identity']['source_targets_sha256'] == expected_sha
    assert cached_metrics['identity']['control_B_checkpoint_sha256'] == control['checkpoint_sha256']
    receipt = cached_metrics['target_receipt']
    assert receipt['checkpoint_path'] == control['checkpoint_path']
    assert receipt['checkpoint_sha256'] == control['checkpoint_sha256']
    assert receipt['state_sha256'] == control['final_state_sha256']
    assert receipt['target_file_sha256'] == expected_sha
    assert receipt['teacher_state_unchanged'] and receipt['target_forward_rng_unchanged']
    values = confirmation.arrays(cached_path)
    logits = values['logits']
    assert logits.shape == (100, 96, 20) and logits.dtype == np.float32 and np.isfinite(logits).all()
    assert base.ARRAY_SHA(logits, '<f4') == receipt['logits_array_sha256']
    assert np.array_equal(values['source_known_indices'], draws['common_source'])
    assert np.array_equal(values['source_outside_indices'], draws['outside'][:, :48])
    shutil.copyfile(cached_path, folder / 'source_targets.npz')
    base.verified(folder / 'source_targets.npz', expected_sha)
    return torch.from_numpy(logits), dict(checkpoint_path=control['checkpoint_path'],
        checkpoint_sha256=control['checkpoint_sha256'], state_sha256=control['final_state_sha256'],
        target_file_sha256=expected_sha, logits_array_sha256=receipt['logits_array_sha256'],
        shape=[100, 96, 20], used_shape=[100, 48, 20], dtype='float32',
        cached_source_path=entry['cached_targets_path'], cached_source_sha256=expected_sha,
        cached_target_metrics_path=entry['cached_target_metrics_path'],
        cached_target_metrics_sha256=base.SHA(ROOT / entry['cached_target_metrics_path']),
        targets_reused_byte_identically=True, source_known_target_rows=4800, source_outside_target_rows=0,
        cached_outside_logits_used=False, target_forward_batches=0, target_forward_rows=0,
        prior_teacher_state_verified=True, native_targets=0, development_forward_rows=0,
        limitation='Reuse frozen B eval targets from E; B may be wrong. F uses only cached known48; outside48 ignored')


def fit(folder, config, initial, data, native_known, native_outside, draws, oe_draws, targets, seeds, identity, control_d, d_history, target_receipt):
    model = base.teacher.make_model(config)
    model.load_state_dict(initial, strict=True)
    initial_digest = base.state_digest(initial)
    assert base.state_digest(model.state_dict()) == control_d['initial_state_sha256'] == initial_digest
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 897641
    buffers = {name: value.clone() for name, value in model.named_buffers()
               if name.endswith(('running_mean', 'running_var', 'num_batches_tracked'))}
    model.train()
    assert all(not m.training for m in model.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=1e-4, betas=(.9, .999), eps=1e-8)
    temperature = 2.
    target_probabilities = F.softmax(targets[:, :48] / temperature, dim=2)
    assert not target_probabilities.requires_grad
    torch.manual_seed(seeds['known_dropout'])
    history = []
    started = time.monotonic()
    for step in range(100):
        step_started = time.monotonic()
        x = torch.cat([data['source'][draws['common_source'][step]], native_known[draws['native'][step]]])
        y = torch.from_numpy(np.concatenate([draws['common_labels'][step], draws['native_labels'][step]]))
        before = base.ARRAY_SHA(torch.get_rng_state().numpy(), 'uint8')
        known_logits = model(x)
        known_loss = F.cross_entropy(known_logits, y)
        after = torch.get_rng_state().clone()
        after_sha = base.ARRAY_SHA(after.numpy(), 'uint8')
        assert before == d_history[step]['known_rng_before_sha256']
        assert after_sha == d_history[step]['known_rng_after_sha256']
        if step == 0:
            assert float(known_loss.detach()) == d_history[0]['known_ce']
        ox = torch.cat([data['outside'][draws['outside'][step, :48]], native_outside[oe_draws['indices'][step]]])
        assert x.shape == ox.shape == (64, 3, 30)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seeds['outside_dropout_base'] + step)
            outside_logits = model(ox)
            outside_loss = base.uniform_loss(outside_logits)
        assert torch.equal(torch.get_rng_state(), after)
        # E weighted each48-row component by0.5; remove only its outside term.
        source_logits = known_logits[:48]
        assert source_logits.shape == (48, 20)
        divergence = F.kl_div(F.log_softmax(source_logits / temperature, dim=1),
                              target_probabilities[step], reduction='batchmean')
        consistency = .5 * temperature ** 2 * divergence
        loss = known_loss + .1 * outside_loss + consistency
        assert torch.isfinite(loss) and torch.isfinite(divergence)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float('inf'), error_if_nonfinite=True)
        optimizer.step()
        history.append(dict(step=step + 1, known_ce=float(known_loss.detach()),
            outside_uniform_ce=float(outside_loss.detach()), source_kl_unscaled=float(divergence.detach()),
            source_consistency_loss=float(consistency.detach()), objective=float(loss.detach()),
            gradient_norm=float(norm), seconds=time.monotonic() - step_started,
            known_rng_before_sha256=before, known_rng_after_sha256=after_sha))
        if step == 0 or (step + 1) % 10 == 0:
            base.write(folder / 'history.json', history)
            base.write(folder / 'progress.json', dict(status='training', seed=config['seed'], arm='F',
                step=step + 1, updated_utc=base.NOW()))
            print('KNOWN_CONSISTENCY_STEP', json.dumps(dict(seed=config['seed'], arm='F', step=step + 1,
                known_ce=history[-1]['known_ce'], source_consistency=history[-1]['source_consistency_loss'])), flush=True)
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
    metrics = dict(status='complete', seed=config['seed'], arm='F', config=config, steps=100, identity=identity,
        checkpoint_path=str((folder / 'last.pt').relative_to(ROOT)), checkpoint_sha256=base.SHA(folder / 'last.pt'),
        history_sha256=base.SHA(folder / 'history.json'), parameter_changes_sha256=base.SHA(folder / 'parameter_changes.json'),
        initial_state_sha256=initial_digest, final_state_sha256=base.state_digest(state),
        bn_buffers_unchanged=True, finite_state=True, paired_known_rng_exact=True, first_step_known_loss_exact=True,
        trainable_parameters=897641, optimization_seconds=time.monotonic() - started,
        known_draws=6400, native_known_draws=1600, source_oe_draws=4800, native_oe_draws=1600,
        consistency=dict(coefficient=.5, temperature=2., source_known_rows=48, source_outside_rows=0,
            reduction='batchmean over48 known; KL(B || F), multiplied by0.5*T squared', student_forwards_reused=True, outside_consistency_removed=True, known_component_scale_preserved=True),
        target_receipt=target_receipt, training_student_forward_batches=200, training_student_forward_rows=12800,
        training_target_forward_batches=0, training_target_forward_rows=0, reused_training_target_rows=4800, native_target_rows=0,
        development_forward_rows=0, evaluations_performed=0, calibration_fits=0,
        selection='Last100, no development checkpoint or gate selection')
    base.write(folder / 'metrics.json', metrics)
    return metrics


def main(plan_path):
    plan_path = plan_path.resolve()
    plan = base.READ(plan_path)
    assert plan['status'] == 'registered_before_training' and plan['seeds'] == [42, 43, 44] and plan['steps'] == 100
    assert plan['consistency'] == dict(coefficient=.5, temperature=2., source_known_rows=48, source_outside_rows=0)
    path = lambda name: ROOT / plan['paths'][name]
    assert path('trainer').resolve() == Path(__file__).resolve()
    required = [Path(__file__), Path(base.__file__), CONFIRMATION_PATH] + [path(name) for name in plan['paths']]
    assert all(str(p.relative_to(ROOT)) in plan['sources_sha256'] for p in required)
    verify_sources(plan)
    design, protocol, readiness = base.READ(path('original_design')), base.READ(path('protocol')), base.READ(path('readiness'))
    assert readiness['status'] == 'ready_for_execution_registration'
    assert not any(readiness['train_development_collisions'].values())
    assert not any(readiness['contradictory_training_inputs'].values())
    base.r.runner.legacy.CLASSES = protocol['class_order']
    old_manifest, new_manifest = base.READ(path('old_manifest')), base.READ(path('new_manifest'))
    assert old_manifest['status'] == new_manifest['status'] == 'complete'
    assert old_manifest['class_order'] == new_manifest['class_order'] == protocol['class_order']
    assert base.SHA(path('old_inputs')) == old_manifest['inputs_sha256']
    assert base.SHA(path('new_inputs')) == new_manifest['inputs_sha256']
    old, new = confirmation.arrays(path('old_inputs')), confirmation.arrays(path('new_inputs'))
    for data, manifest in [(old, old_manifest), (new, new_manifest)]:
        assert data['X'].shape == (len(manifest['rows']), 3, 30) and data['X'].dtype == np.int32
        assert np.array_equal(data['y'], [row['y'] for row in manifest['rows']])
        assert set(row['split'] for row in manifest['rows']) <= {'train', 'development'}
    native_known = torch.from_numpy(base.r.runner.clip(old['X']))
    native_outside = torch.from_numpy(base.r.runner.clip(new['X']))
    classes = sorted(protocol['class_order'].index(name) for name in ['youtube', 'snapchat', 'instagram', 'spotify'])
    assert plan['output_dir'] == 'runs'
    output = HERE / 'runs'
    assert not output.exists(), 'Existing run; inspect live process/results instead of restarting'
    output.mkdir()
    summaries = {}
    for seed in plan['seeds']:
        entry = plan['per_seed'][str(seed)]
        initial_info = protocol['seeds'][str(seed)]['models']['original']
        assert entry['initial_model'] == initial_info
        initial_path = ROOT / initial_info['checkpoint_path']
        base.verified(initial_path, initial_info['checkpoint_sha256'])
        for key in ['base_training_summary', 'base_schedule', 'native_oe_schedule', 'control_B_metrics', 'control_D_metrics', 'cached_targets_path', 'cached_target_metrics_path']:
            assert entry[key] in plan['sources_sha256']
        control_b, _ = control_record(ROOT / entry['control_B_metrics'])
        control_d, d_history = control_record(ROOT / entry['control_D_metrics'])
        base_summary = base.READ(ROOT / entry['base_training_summary'])
        assert base_summary['status'] == 'complete' and base_summary['arms']['D'] == control_d
        config = entry['config']
        assert config == control_d['config'] == control_b['config']
        expected = dict(seed=seed, model='M2', tap='refined', freeze='none', bn_freeze=True, bn_affine_freeze=False,
            lr=1e-5, batch=64, weight_decay=1e-4, oe_weight=.1, lr_mult=1., l2sp=0., ldifs=0.,
            schedule='constant', warmup_epochs=0., train_input='500ms', optimizer_steps=100, drop=None,
            continuation_checkpoint_sha256=initial_info['checkpoint_sha256'])
        assert all(config.get(key) == value for key, value in expected.items())
        assert base.teacher.settings(config) == config
        seeds = entry['rng_seeds']
        offset = 1000 * (seed - 42)
        assert seeds == {key: value + offset for key, value in design['paired_schedule']['suggested_seeds'].items()}
        assert entry['outside_service_seed'] == 2026100311 + offset and entry['outside_session_seed'] == 2026100312 + offset
        data = base.load_sources(design) if seed == 42 else confirmation.source_data(seed, entry, design, protocol['class_order'], plan['sources_sha256'])
        draws = confirmation.arrays(ROOT / entry['base_schedule'])
        expected_draws = base.schedule(data['y'].numpy(), old_manifest['rows'], classes, len(data['outside']), seeds)
        assert set(draws) == set(expected_draws) and all(np.array_equal(draws[key], expected_draws[key]) for key in draws)
        oe_draws = confirmation.arrays(ROOT / entry['native_oe_schedule'])
        expected_oe, _ = confirmation.native_oe_schedule(new_manifest['rows'], new['y'], entry['outside_service_seed'], entry['outside_session_seed'])
        assert set(oe_draws) == set(expected_oe) and all(np.array_equal(oe_draws[key], expected_oe[key]) for key in oe_draws)
        schedule_sha = base.SHA(ROOT / entry['base_schedule'])
        oe_sha = base.SHA(ROOT / entry['native_oe_schedule'])
        assert schedule_sha == control_d['identity'].get('schedule_sha256', control_d['identity'].get('original_schedule_sha256'))
        assert oe_sha == control_d['identity']['native_oe_schedule_sha256']
        initial = torch.load(initial_path, map_location='cpu', weights_only=True)
        assert base.state_digest(initial) == control_b['initial_state_sha256'] == control_d['initial_state_sha256']
        folder = output / f'seed{seed}'
        folder.mkdir()
        base.write(output / 'progress.json', dict(status='loading_cached_training_targets', seed=seed,
            completed_seeds=list(summaries), updated_utc=base.NOW()))
        targets, target_receipt = reuse_targets(folder, entry, control_b, draws)
        identity = dict(plan_sha256=base.SHA(plan_path), trainer_sha256=base.SHA(Path(__file__)), seed=seed,
            base_trainer_sha256=base.SHA(Path(base.__file__)), confirmation_trainer_sha256=base.SHA(CONFIRMATION_PATH),
            schedule_sha256=schedule_sha, base_schedule_sha256=schedule_sha, native_oe_schedule_sha256=oe_sha,
            source_targets_sha256=base.SHA(folder / 'source_targets.npz'),
            cached_targets_path=entry['cached_targets_path'], cached_targets_sha256=entry['cached_targets_sha256'],
            control_B_checkpoint_sha256=control_b['checkpoint_sha256'], control_D_checkpoint_sha256=control_d['checkpoint_sha256'],
            old_inputs_sha256=base.SHA(path('old_inputs')), new_inputs_sha256=base.SHA(path('new_inputs')))
        register = dict(status='registered_before_optimizer_execution', registered_utc=base.NOW(), identity=identity,
            seed=seed, config=config, initial_checkpoint=str(initial_path.relative_to(ROOT)),
            initial_checkpoint_sha256=base.SHA(initial_path), initial_state_sha256=base.state_digest(initial),
            source_equivalence=data['equivalence'], targets=target_receipt, consistency=plan['consistency'],
            known_and_oe_schedules_exact_D=True, native_rows_unanchored=True,
            runtime=dict(torch=torch.__version__, device='cpu', dtype='float32', threads=1, interop_threads=1,
                nnpack=False, deterministic_algorithms=True), new_neural_fits=1, evaluations_performed=0,
            selection='Last100; E targets reused before optimizer; no new target inference or evaluation or checkpoint search')
        base.write(folder / 'training_register.json', register)
        identity['training_register_sha256'] = base.SHA(folder / 'training_register.json')
        base.write(folder / 'config.json', config)
        metrics = fit(folder, config, initial, data, native_known, native_outside, draws, oe_draws,
                      targets, seeds, identity, control_d, d_history, target_receipt)
        verify_sources(plan)
        summary = dict(status='complete', seed=seed, completed_utc=base.NOW(), identity=identity, config=config,
            initial_checkpoint=str(initial_path.relative_to(ROOT)), initial_checkpoint_sha256=base.SHA(initial_path),
            arms={'F': metrics}, new_neural_fits=1, total_optimizer_steps=100, evaluations_performed=0,
            training_target_forward_batches=0, training_target_forward_rows=0, reused_training_target_rows=4800, development_forward_rows=0,
            calibration_fits=0, paired_known_dropout_rng_exact=True, first_D_F_known_loss_exact=True,
            known_and_oe_schedules_exact_D=True, selection='Last100')
        base.write(folder / 'summary.json', summary)
        base.write(folder / 'progress.json', dict(status='complete', seed=seed, arm='F', step=100))
        summaries[str(seed)] = summary
    verify_sources(plan)
    base.write(output / 'summary.json', dict(status='complete', completed_utc=base.NOW(),
        plan_sha256=base.SHA(plan_path), trainer_sha256=base.SHA(Path(__file__)), seeds=summaries,
        new_neural_fits=3, total_optimizer_steps=300, training_target_forward_batches=0,
        training_target_forward_rows=0, reused_training_target_rows=14400, development_forward_rows=0, evaluations_performed=0,
        calibration_fits=0, development_selection=False, sources_unchanged=True))
    base.write(output / 'progress.json', dict(status='complete', completed_seeds=[42, 43, 44], new_neural_fits=3, total_steps=300))
    print('KNOWN_CONSISTENCY_TRAINING_COMPLETE', output / 'summary.json', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, default=HERE / 'plan.json')
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    with torch.backends.nnpack.flags(enabled=False):
        main(args.plan)
