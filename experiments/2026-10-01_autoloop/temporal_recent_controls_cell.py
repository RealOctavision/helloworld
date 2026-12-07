"""Run after the active research launcher: three fresh January-only controls."""
import json, pathlib, shutil, sys, time
import torch

root = pathlib.Path('/content/quic_autoloop_20261001')
sys.path.insert(0, str(root / 'code'))
import runner, teacher_lab, run_temporal_sampling

read = lambda p: json.loads(p.read_text())
teacher_work, mixed_work = root / 'teacher', root / 'temporal_sampling'
mixed_summary = read(mixed_work / 'temporal_sampling_summary.json')
assert mixed_summary['status'] == 'stage_complete'
assert read(root / 'runtime_resume_queue.json')['status'] in ['failed', 'stage_complete']
assert read(root / 'size_augmentation/summary.json')['status'] == 'stage_complete'
environment = read(root / 'runtime_resume_environment.json')
assert environment['torch'] == torch.__version__
assert torch.cuda.is_available() and 'A100' in torch.cuda.get_device_name(0)
torch.set_num_threads(2)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

work = mixed_work / 'current_runtime_recent'
work.mkdir(exist_ok=True)
selected = read(teacher_work / 'teacher_summary.json')['selected']['config']
configs = [teacher_lab.settings(dict(selected, seed=seed, name=selected['name'] + '_CurrentRuntimeRecent'))
           for seed in run_temporal_sampling.SEEDS]
for name in ['data_manifest.json', 'validation.npz'] + [f'train_seed{s}.npz' for s in run_temporal_sampling.SEEDS]:
    source, destination = teacher_work / name, work / name
    if not destination.exists():
        shutil.copyfile(source, destination)
    assert runner.legacy.digest(destination) == runner.legacy.digest(source)
runner.legacy.CLASSES = read(work / 'data_manifest.json')['classes']
runner.legacy.CHECKPOINT = teacher_work / '30pktTCNET_256_CESNET_QUIC22_Week46_Domains.pth'
assert runner.legacy.digest(runner.legacy.CHECKPOINT) == teacher_lab.PUBLIC_SHA256
runner.atomic_json(work / 'plan.json', dict(configs=configs, runtime_environment=environment,
    mixed_summary_sha256=runner.legacy.digest(mixed_work / 'temporal_sampling_summary.json'),
    purpose='Recompute only the January controls after observed runtime-to-runtime training variation; same VM as the completed temporal-mixture runs.'))

rows = []
for config, mixed_row in zip(configs, sorted(mixed_summary['rows'], key=lambda r: r['seed'])):
    seed = config['seed']
    assert seed == mixed_row['seed']
    mixed_dir = pathlib.Path(mixed_row['run_dir'])
    mixed = read(mixed_dir / 'metrics.json')
    assert mixed['status'] == 'complete'
    assert runner.legacy.digest(mixed_dir / 'best.pt') == mixed['checkpoint_sha256']
    assert {k:v for k,v in mixed['config'].items() if k != 'name'} == {k:v for k,v in config.items() if k != 'name'}
    for key, path in [('teacher_lab', teacher_lab.__file__), ('runner', runner.__file__), ('legacy', runner.legacy.__file__), ('validation', work / 'validation.npz')]:
        assert mixed['source_hashes'][key] == runner.legacy.digest(path), key
    runner.atomic_json(work / 'progress.json', dict(status='running', seed=seed, completed=len(rows), updated_unix=time.time()))
    recent = teacher_lab.train_one(work, config)
    assert recent['initial_sha256'] == mixed['initial_sha256']
    assert recent['source_hashes']['train'] == read(pathlib.Path(mixed_row['baseline']['run_dir']) / 'metrics.json')['source_hashes']['train']
    rows.append(dict(seed=seed, recent_val_macro_f1=recent['val']['macro_f1'],
        mixed_val_macro_f1=mixed['val']['macro_f1'], old_recent_val_macro_f1=mixed_row['recent_val_macro_f1'],
        recent_checkpoint_sha256=recent['checkpoint_sha256'], mixed_checkpoint_sha256=mixed['checkpoint_sha256'],
        recent_run_dir=str(runner.output_dir(work, config)), mixed_run_dir=str(mixed_dir)))
    print('FRESH_TEMPORAL_CONTROL', json.dumps(rows[-1]), flush=True)
summary = run_temporal_sampling.summarize(rows)
summary.update(runtime_environment=environment, comparison='Fresh current-VM January controls versus current-VM temporal-mixture runs; original controls retained.',
               limitation='Sequential fits in one VM; no claim that training kernels are bitwise deterministic.')
runner.atomic_json(work / 'summary.json', summary)
runner.atomic_json(work / 'progress.json', dict(status='stage_complete', completed=3))
print('FRESH_TEMPORAL_CONTROLS_COMPLETE', json.dumps(summary), flush=True)
