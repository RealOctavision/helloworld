"""Registered H: only classifier gradients change relative to frozen G recipe."""
from pathlib import Path
import argparse
import importlib.util
import json
import time

import numpy as np
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
G_PATH = HERE.parent / '2026-10-04_native_diversity/train_expanded.py'
_spec = importlib.util.spec_from_file_location('head_only_native_diversity_helpers', G_PATH)
g = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(g)
base = g.base
HEAD = {'backbone.classifier.weight', 'backbone.classifier.bias'}
DESIGN_SHA = 'c195908544c3f2822fde4258e90c54038a82be83f025eacbe05eeba9a2b05832'


def apply_head_mask(model):
    """Keep Teacher.train modes unchanged; mask parameters, never set freeze=head."""
    assert model.options['freeze'] == 'none'
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name in HEAD)
    assert {name for name, parameter in model.named_parameters() if parameter.requires_grad} == HEAD
    assert sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad) == 8980
    assert sum(parameter.numel() for parameter in model.parameters()) == 897641
    model.train()
    assert all(not module.training for module in model.modules() if isinstance(module, torch.nn.modules.batchnorm._BatchNorm))
    assert all(module.training for module in model.modules() if isinstance(module, torch.nn.Dropout))
    assert model.backbone.training and model.backbone.classifier.training


def fit(folder, config, initial, data, pool_x, draws, native, seeds, identity, g_history):
    model = base.teacher.make_model(config)
    model.load_state_dict(initial, strict=True)
    initial_digest = base.state_digest(initial)
    assert base.state_digest(model.state_dict()) == initial_digest
    apply_head_mask(model)
    optimizer = torch.optim.AdamW([parameter for parameter in model.parameters() if parameter.requires_grad],
                                  lr=1e-5, weight_decay=1e-4, betas=(.9, .999), eps=1e-8)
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
        assert before == g_history[step]['known_rng_before_sha256']
        assert after_sha == g_history[step]['known_rng_after_sha256']
        ox = torch.cat([data['outside'][draws['outside'][step, :48]], pool_x[native['outside_indices'][step]]])
        assert x.shape == ox.shape == (64, 3, 30)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seeds['outside_dropout_base'] + step)
            outside_loss = base.uniform_loss(model(ox))
        assert torch.equal(torch.get_rng_state(), after)
        if step == 0:
            assert float(known_loss.detach()) == g_history[0]['known_ce'], 'First known CE differs from G'
            assert float(outside_loss.detach()) == g_history[0]['outside_uniform_ce'], 'First OE CE differs from G'
        loss = known_loss + .1 * outside_loss
        assert torch.isfinite(loss)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        assert all(parameter.grad is None for name, parameter in model.named_parameters() if name not in HEAD)
        norm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], float('inf'), error_if_nonfinite=True)
        optimizer.step()
        history.append(dict(step=step + 1, known_ce=float(known_loss.detach()), outside_uniform_ce=float(outside_loss.detach()),
            objective=float(loss.detach()), gradient_norm=float(norm), seconds=time.monotonic() - step_started,
            known_rng_before_sha256=before, known_rng_after_sha256=after_sha))
        if step == 0 or (step + 1) % 10 == 0:
            base.write(folder / 'history.json', history)
            base.write(folder / 'progress.json', dict(status='training', seed=config['seed'], arm='H', step=step + 1))
            print('HEAD_ONLY_STEP', json.dumps(dict(seed=config['seed'], step=step + 1, known_ce=history[-1]['known_ce'])), flush=True)
    state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
    assert all(torch.isfinite(value).all() for value in state.values())
    assert all(torch.equal(state[name], value) for name, value in initial.items() if name not in HEAD)
    assert all(not torch.equal(state[name], initial[name]) for name in HEAD), 'Classifier weights/bias did not both change'
    delta = {name: dict(changed_elements=int(torch.count_nonzero(state[name] != value)),
        max_abs_delta=float((state[name] - value).abs().max()))
        for name, value in initial.items() if value.is_floating_point()}
    torch.save(state, folder / 'last.pt.tmp')
    (folder / 'last.pt.tmp').replace(folder / 'last.pt')
    base.write(folder / 'history.json', history)
    base.write(folder / 'parameter_changes.json', delta)
    metrics = dict(status='complete', seed=config['seed'], arm='H', config=config, steps=100, identity=identity,
        checkpoint_path=str((folder / 'last.pt').relative_to(ROOT)), checkpoint_sha256=base.SHA(folder / 'last.pt'),
        history_sha256=base.SHA(folder / 'history.json'), parameter_changes_sha256=base.SHA(folder / 'parameter_changes.json'),
        initial_state_sha256=initial_digest, final_state_sha256=base.state_digest(state),
        total_parameters=897641, trainable_parameters=8980, trainable_parameter_names=sorted(HEAD),
        frozen_nonclassifier_state_exact=True, bn_buffers_unchanged=True, classifier_changed=True, finite_state=True,
        first_step_known_loss_exact=True, first_step_outside_loss_exact=True, paired_known_rng_exact=True,
        train_and_dropout_modes_equal_G=True, known_source_native_OE_inputs_equal_G=True,
        optimization_seconds=time.monotonic() - started, known_draws=6400, native_known_draws=1600,
        source_oe_draws=4800, native_oe_draws=1600, source_consistency_loss_used=False,
        training_student_forward_batches=200, training_student_forward_rows=12800,
        training_target_forward_rows=0, development_forward_rows=0, evaluations_performed=0, calibration_fits=0,
        selection='Last100; same G recipe, only classifier requires_grad mask differs')
    base.write(folder / 'metrics.json', metrics)
    return metrics


def main(plan_path):
    plan_path = plan_path.resolve()
    plan = base.READ(plan_path)
    assert plan['status'] == 'registered_before_training' and plan['seeds'] == [42, 43, 44] and plan['steps'] == 100
    assert plan['trainable_parameter_names'] == sorted(HEAD) and plan['trainable_parameters'] == 8980
    path = lambda name: ROOT / plan['paths'][name]
    assert path('trainer').resolve() == Path(__file__).resolve()
    assert all(str(p.relative_to(ROOT)) in plan['sources_sha256'] for p in [Path(__file__), G_PATH, Path(base.__file__)] + [path(n) for n in plan['paths']])
    g.verify_sources(plan)
    base.verified(path('design'), DESIGN_SHA)
    design, protocol, original = base.READ(path('design')), base.READ(path('protocol')), base.READ(path('original_design'))
    assert design['arm'] == 'H' and design['seeds'] == plan['seeds']
    baseline_plan = base.READ(path('baseline_training_plan'))
    baseline_summary = base.READ(path('baseline_training_summary'))
    assert baseline_summary['status'] == 'complete'
    assert baseline_summary['plan_sha256'] == base.SHA(path('baseline_training_plan'))
    assert baseline_summary['trainer_sha256'] == base.SHA(G_PATH)
    base.r.runner.legacy.CLASSES = protocol['class_order']
    pool = g.confirmation.arrays(path('native_pool'))
    pool_manifest = base.READ(path('native_pool_manifest'))
    assert pool_manifest['status'] == 'complete' and pool_manifest['native_pool_sha256'] == base.SHA(path('native_pool'))
    assert baseline_summary['native_pool_manifest_sha256'] == base.SHA(path('native_pool_manifest'))
    assert pool['X'].shape == (58, 3, 30) and pool['X'].dtype == np.int32
    assert np.array_equal(pool['y'], [row['y'] for row in pool_manifest['rows']])
    assert all(row['split'] == 'train' for row in pool_manifest['rows'])
    pool_x = torch.from_numpy(base.r.runner.clip(pool['X']))
    assert plan['output_dir'] == 'runs'
    output = HERE / 'runs'
    assert not output.exists(), 'Existing run; inspect live process/results before recovery'
    output.mkdir()
    summaries = {}
    for seed in plan['seeds']:
        entry = plan['per_seed'][str(seed)]
        for key in ['control_G_metrics', 'control_G_register', 'control_G_summary', 'native_schedule', 'base_schedule']:
            assert entry[key] in plan['sources_sha256']
        control = base.READ(ROOT / entry['control_G_metrics'])
        seed_summary = base.READ(ROOT / entry['control_G_summary'])
        register = base.READ(ROOT / entry['control_G_register'])
        assert baseline_summary['seeds'][str(seed)] == seed_summary and seed_summary['arms']['G'] == control
        assert control['status'] == 'complete' and control['steps'] == 100 and control['trainable_parameters'] == 897641
        base.verified(ROOT / control['checkpoint_path'], control['checkpoint_sha256'])
        assert base.SHA(ROOT / entry['control_G_register']) == control['identity']['training_register_sha256']
        history_path = (ROOT / entry['control_G_metrics']).parent / 'history.json'
        base.verified(history_path, control['history_sha256'])
        g_history = base.READ(history_path)
        assert [row['step'] for row in g_history] == list(range(1, 101))
        assert entry['initial_model'] == protocol['seeds'][str(seed)]['models']['original']
        initial_path = ROOT / entry['initial_model']['checkpoint_path']
        base.verified(initial_path, entry['initial_model']['checkpoint_sha256'])
        assert entry['config'] == control['config'] == seed_summary['config'] == register['config']
        config = entry['config']
        expected = dict(seed=seed, model='M2', tap='refined', freeze='none', bn_freeze=True, bn_affine_freeze=False,
            lr=1e-5, batch=64, weight_decay=1e-4, oe_weight=.1, lr_mult=1., l2sp=0., ldifs=0.,
            schedule='constant', warmup_epochs=0., train_input='500ms', optimizer_steps=100, drop=None,
            continuation_checkpoint_sha256=entry['initial_model']['checkpoint_sha256'])
        assert all(config.get(key) == value for key, value in expected.items())
        assert entry['rng_seeds'] == baseline_plan['per_seed'][str(seed)]['rng_seeds']
        data = base.load_sources(original) if seed == 42 else g.confirmation.source_data(seed, entry, original, protocol['class_order'], plan['sources_sha256'])
        assert data['equivalence'] == register['source_equivalence']
        draws, native = g.confirmation.arrays(ROOT / entry['base_schedule']), g.confirmation.arrays(ROOT / entry['native_schedule'])
        assert base.SHA(ROOT / entry['base_schedule']) == control['identity']['base_schedule_sha256']
        assert base.SHA(ROOT / entry['native_schedule']) == control['identity']['expanded_native_schedule_sha256']
        assert base.SHA(path('native_pool')) == control['identity']['native_pool_sha256']
        assert base.SHA(path('native_pool_manifest')) == control['identity']['native_pool_manifest_sha256']
        assert np.array_equal(data['y'].numpy()[draws['common_source']], draws['common_labels'])
        assert np.array_equal(pool['y'][native['known_indices']], draws['native_labels'])
        assert np.array_equal(native['known_labels'], draws['native_labels'])
        assert (pool['y'][native['outside_indices']] == -1).all()
        assert base.ARRAY_SHA(draws['common_source'], '<i8') == register['source_known_indices_sha256']
        assert base.ARRAY_SHA(draws['outside'][:, :48], '<i8') == register['source_outside_indices_sha256']
        assert base.ARRAY_SHA(np.concatenate([draws['common_labels'], draws['native_labels']], axis=1), '<i8') == register['known_labels_sha256']
        initial = torch.load(initial_path, map_location='cpu', weights_only=True)
        assert base.state_digest(initial) == control['initial_state_sha256']
        folder = output / f'seed{seed}'
        folder.mkdir()
        identity = dict(plan_sha256=base.SHA(plan_path), trainer_sha256=base.SHA(Path(__file__)), seed=seed,
            baseline_G_trainer_sha256=base.SHA(G_PATH), control_G_checkpoint_sha256=control['checkpoint_sha256'],
            control_G_register_sha256=base.SHA(ROOT / entry['control_G_register']),
            base_schedule_sha256=base.SHA(ROOT / entry['base_schedule']), expanded_native_schedule_sha256=base.SHA(ROOT / entry['native_schedule']),
            native_pool_sha256=base.SHA(path('native_pool')), native_pool_manifest_sha256=base.SHA(path('native_pool_manifest')))
        current_register = dict(status='registered_before_optimizer_execution', registered_utc=base.NOW(), identity=identity,
            seed=seed, config=config, initial_checkpoint=str(initial_path.relative_to(ROOT)), initial_checkpoint_sha256=base.SHA(initial_path),
            initial_state_sha256=base.state_digest(initial), source_equivalence=data['equivalence'],
            trainable_parameter_names=sorted(HEAD), trainable_parameters=8980, total_parameters=897641,
            backbone_train_mode_preserved=True, inputs_and_schedules_equal_G=True,
            runtime=dict(torch=torch.__version__, device='cpu', dtype='float32', threads=1, interop_threads=1,
                nnpack=False, deterministic_algorithms=True), new_neural_fits=1, evaluations_performed=0,
            selection='Last100; only requires_grad classifier mask differs from G')
        base.write(folder / 'training_register.json', current_register)
        identity['training_register_sha256'] = base.SHA(folder / 'training_register.json')
        base.write(folder / 'config.json', config)
        base.write(output / 'progress.json', dict(status='training', seed=seed, completed_seeds=list(summaries)))
        metrics = fit(folder, config, initial, data, pool_x, draws, native, entry['rng_seeds'], identity, g_history)
        g.verify_sources(plan)
        summary = dict(status='complete', seed=seed, completed_utc=base.NOW(), identity=identity, config=config,
            initial_checkpoint=str(initial_path.relative_to(ROOT)), initial_checkpoint_sha256=base.SHA(initial_path),
            arms={'H': metrics}, new_neural_fits=1, total_optimizer_steps=100, evaluations_performed=0,
            calibration_fits=0, paired_known_dropout_rng_exact=True, frozen_nonclassifier_state_exact=True,
            first_G_H_known_loss_exact=True, first_G_H_outside_loss_exact=True, inputs_and_schedules_equal_G=True, selection='Last100')
        base.write(folder / 'summary.json', summary)
        base.write(folder / 'progress.json', dict(status='complete', seed=seed, arm='H', step=100))
        summaries[str(seed)] = summary
    g.verify_sources(plan)
    base.write(output / 'summary.json', dict(status='complete', completed_utc=base.NOW(),
        plan_sha256=base.SHA(plan_path), trainer_sha256=base.SHA(Path(__file__)), seeds=summaries,
        new_neural_fits=3, total_optimizer_steps=300, training_target_forward_rows=0,
        development_forward_rows=0, evaluations_performed=0, calibration_fits=0,
        development_selection=False, sources_unchanged=True))
    base.write(output / 'progress.json', dict(status='complete', completed_seeds=[42, 43, 44], total_steps=300))
    print('HEAD_ONLY_TRAINING_COMPLETE', output / 'summary.json', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, default=HERE / 'training_plan.json')
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    with torch.backends.nnpack.flags(enabled=False):
        main(args.plan)
