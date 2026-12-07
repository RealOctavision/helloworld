"""Matched clean and two SIZE jitter probes for the selected domain teacher.

Checkpoint selection uses clean February only. February SIZE stress and the
already-observed March reference diagnose tradeoffs, without selecting a run.
"""
import argparse
import csv
import hashlib
import importlib.metadata
import json
from pathlib import Path
import shutil
import time

import numpy as np

VARIANTS = ['baseline', 'size0.95', 'size1.05']
AUGMENTATION_SEED = 20261001


def scale_flows(raw, factors):
    """Round raw SIZE in FP32 before official clipping; retain every other byte."""
    raw, factors = np.asarray(raw), np.asarray(factors, dtype=np.float32)
    if (raw.ndim != 3 or raw.shape[1:] != (3, 30) or
            not np.issubdtype(raw.dtype, np.integer) or not np.isfinite(raw).all()):
        raise ValueError('Expected integer raw PPI (N,3,30)')
    valid = raw[:, 1] != 0
    if not np.isin(raw[:, 1], [-1, 0, 1]).all() or np.any(raw.transpose(0, 2, 1)[~valid]):
        raise ValueError('Invalid DIR or nonzero padding')
    if (factors.shape != (len(raw),) or not np.isfinite(factors).all() or
            (factors < np.float32(.95)).any() or (factors > np.float32(1.05)).any()):
        raise ValueError('Require one finite factor per flow in [0.95,1.05]')
    rounded = np.rint(raw[:, 2].astype(np.float32) * factors[:, None])
    if (rounded[valid] < 1).any() or (rounded > np.iinfo(raw.dtype).max).any():
        raise ValueError('Augmented SIZE exceeds raw integer bounds')
    result = raw.copy()
    result[:, 2] = np.where(valid, rounded, raw[:, 2]).astype(raw.dtype)
    return result


def prepare(work, source, raw, manifest, strength, runner):
    work.mkdir(parents=True, exist_ok=True)
    factors = np.random.default_rng(AUGMENTATION_SEED).uniform(
        1 - strength, 1 + strength, len(raw['X'])).astype(np.float32)
    augmented = {key: value.copy() for key, value in raw.items()}
    augmented['X'] = scale_flows(raw['X'], factors)
    assert np.array_equal(augmented['X'][:, :2], raw['X'][:, :2])
    assert all(np.array_equal(augmented[key], raw[key]) for key in raw if key != 'X')
    selected = np.concatenate([np.flatnonzero(raw['y'] == c)[:200]
                               for c in range(len(manifest['classes']))])
    assert np.array_equal(np.bincount(raw['y'][selected]), [200] * len(manifest['classes']))
    valid = raw['X'][:, 1] != 0
    description = dict(strength=strength, distribution=('one independent uniform factor per flow' if strength else 'unmodified raw source'),
        interval=[1 - strength, 1 + strength], seed=AUGMENTATION_SEED,
        factors_sha256=hashlib.sha256(factors.astype('<f4').tobytes()).hexdigest(),
        factor_min=float(factors.min()), factor_max=float(factors.max()),
        factor_mean=float(factors.mean(dtype=np.float64)), factor_sd=float(factors.std(dtype=np.float64)),
        source_rows=len(factors), trained_rows=len(selected), added_rows=0,
        changed_valid_packets=int(((augmented['X'][:, 2] != raw['X'][:, 2]) & valid).sum()),
        changed_trained_packets=int(((augmented['X'][selected, 2] != raw['X'][selected, 2]) & valid[selected]).sum()),
        raw_sizes_above_1500=int(((augmented['X'][:, 2] > 1500) & valid).sum()),
        preprocessing='FP32 multiply and np.rint; official clipping is applied later by unchanged runner.clip',
        limitation='One fixed jittered copy per flow, reused every epoch; no clean copies added and no online augmentation')
    train_path = work / 'train_seed42.npz'
    if train_path.exists():
        with np.load(train_path, allow_pickle=False) as saved:
            assert set(saved.files) == set(augmented)
            assert all(np.array_equal(saved[k], v) for k, v in augmented.items()), 'Augmented data changed'
    else:
        if strength:
            np.savez_compressed(train_path, **augmented)
        else:
            shutil.copyfile(source / train_path.name, train_path)
    if not strength:
        assert runner.legacy.digest(train_path) == runner.legacy.digest(source / train_path.name)
    validation = work / 'validation.npz'
    if not validation.exists():
        shutil.copyfile(source / validation.name, validation)
    assert runner.legacy.digest(validation) == runner.legacy.digest(source / validation.name)
    derived = dict(classes=manifest['classes'], codes=manifest['codes'],
        original_manifest_sha256=runner.legacy.digest(source / 'data_manifest.json'),
        original_train_sha256=runner.legacy.digest(source / train_path.name),
        artifacts={p.name: runner.legacy.digest(p) for p in [train_path, validation]},
        train_month='202501', validation_month='202502', augmentation=description)
    path = work / 'data_manifest.json'
    if path.exists():
        assert json.loads(path.read_text()) == derived, 'Augmentation manifest changed'
    else:
        runner.atomic_json(path, derived)
    return derived


def main(root):
    import torch
    import runner
    import teacher_lab
    import generalization_lab
    import pretrain_lab
    from run_pretrain_followup import finite_numbers

    root = root.resolve()
    source, work = root / 'expanded', root / 'size_augmentation'
    read = lambda p: json.loads(p.read_text())
    for name in ['scale_confirmation_summary', 'student_followup_summary']:
        assert read(source / (name + '.json'))['status'] == 'stage_complete', 'Complete runtime recovery stages first'
    assert read(root / 'temporal_sampling/temporal_sampling_summary.json')['status'] == 'stage_complete'
    selected_path = source / 'student_teacher_selection.json'
    selected = read(selected_path)['selected']
    config = teacher_lab.settings(selected['config'])
    assert Path(selected['work']) == source
    expected = dict(name='Transfer_P_domain_public', model='M2', seed=42, budget=200,
                    tap='pooled', batch=256, lr=.001, bn_freeze=True, bn_affine_freeze=False,
                    schedule='cosine', freeze='none', drop=None,
                    encoder_path=str(source / 'pretraining/P_domain_public/encoder.pt'))
    assert all(config[k] == v for k, v in expected.items()), 'Selected domain-teacher contract changed'
    manifest = read(source / 'data_manifest.json')
    runner.legacy.CLASSES = manifest['classes']
    runner.legacy.CHECKPOINT = source / '30pktTCNET_256_CESNET_QUIC22_Week46_Domains.pth'
    assert runner.legacy.digest(runner.legacy.CHECKPOINT) == teacher_lab.PUBLIC_SHA256
    for name in ['train_seed42.npz', 'validation.npz']:
        assert runner.legacy.digest(source / name) == manifest['artifacts'][name]
    prior_dir = runner.output_dir(source, config)
    assert (prior_dir / 'best.pt').exists() and (prior_dir / 'metrics.json').exists()
    # train_one's immutable-cache checks validate exact config, sources and checkpoint.
    prior = teacher_lab.train_one(source, config)
    assert selected['runs']['42']['sha256'] == prior['checkpoint_sha256']
    assert torch.cuda.is_available() and 'A100' in torch.cuda.get_device_name(0)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    with np.load(source / 'train_seed42.npz', allow_pickle=False) as archive:
        raw = dict(archive)
    with np.load(source / 'validation.npz', allow_pickle=False) as archive:
        validation = dict(archive)
    assert np.char.startswith(raw['date'], '202501').all()
    assert np.char.startswith(validation['date'], '202502').all()
    assert not set(raw['id'].tolist()) & set(validation['id'].tolist())
    work.mkdir(parents=True, exist_ok=True)
    probes = []
    for name, strength in [('clean', 0.), ('jitter2', .02), ('jitter5', .05)]:
        path = work / name
        derived = prepare(path, source, raw, manifest, strength, runner)
        new_config = dict(config, name='SIZE_' + name + '_' + config['name'])
        initial_model = teacher_lab.make_model(dict(new_config, work=str(path)), pretrained=True)
        initial_sha = hashlib.sha256(b''.join(p.detach().cpu().numpy().tobytes()
                                             for p in initial_model.parameters())).hexdigest()
        assert initial_sha == prior['initial_sha256'], 'Augmentation initialization differs'
        del initial_model
        probes.append(dict(role=name, work=str(path), config=new_config, data=derived,
                           initial_sha256=initial_sha))
    march = root / 'evaluation/evaluation_202503.npz'
    plan = dict(prior_runtime_reference=dict(work=str(source), config=config,
        checkpoint_sha256=prior['checkpoint_sha256'], initial_sha256=prior['initial_sha256'],
        source_hashes=prior['source_hashes'], february=prior['val']), probes=probes,
        primary_comparison='Current-runtime freshly trained clean versus jitter2/jitter5; same initialization/settings/source rows',
        variants=VARIANTS, checkpoint_selection='clean February macro-F1, tie break CE; unchanged training helper',
        stress_selection='None; predeclared February and March SIZE0.95/SIZE1.05 are diagnostics only',
        reference='March already observed; no independent-test or causality claim; one seed (42)',
        code_sha256={Path(p).name: runner.legacy.digest(p) for p in
            [__file__, runner.__file__, runner.legacy.__file__, teacher_lab.__file__, generalization_lab.__file__,
             pretrain_lab.__file__, __import__('run_pretrain_followup').__file__]},
        selection_sha256=runner.legacy.digest(selected_path), march_sha256=runner.legacy.digest(march),
        versions={name: importlib.metadata.version(name) for name in ['torch', 'numpy', 'cesnet-models']},
        cuda_version=torch.version.cuda, cudnn_version=torch.backends.cudnn.version(),
        gpu=torch.cuda.get_device_name(0), precision='FP32, TF32 disabled',
        runtime_concern='Prior runtime loss; recovered same-source scale runs differed numerically. Prior teacher is an identity anchor, not the primary clean control.')
    path = work / 'plan.json'
    if path.exists():
        assert read(path) == plan, 'SIZE experiment identity changed'
    else:
        runner.atomic_json(path, plan)
    rows, current = [], None

    def save(status, **extra):
        runner.atomic_json(work / 'summary.json', dict(status=status, rows=rows, **extra))
        runner.atomic_json(work / 'progress.json', dict(status=status, current=current,
                           completed=len(rows), updated_unix=time.time()))

    try:
        for item in probes:
            current = item['config']
            save('running')
            run_work = Path(item['work'])
            record = teacher_lab.train_one(run_work, item['config'])
            assert record['initial_sha256'] == prior['initial_sha256']
            finite_numbers(record)
            out = runner.output_dir(run_work, item['config'])
            with (out / 'history.csv').open(newline='') as stream:
                finite_numbers([{k: float(v) for k, v in row.items()} for row in csv.DictReader(stream)])
            pretrain_lab.finite_state(torch.load(out / 'best.pt', weights_only=True, map_location='cpu'))
            model, actual_config, _ = generalization_lab.load_run(run_work, out, 'cuda')
            february = {variant: runner.metrics(validation['y'], generalization_lab.scores(
                model, validation['X'], actual_config, 'cuda', variant).argmax(1).numpy()) for variant in VARIANTS}
            assert abs(february['baseline']['macro_f1'] - record['val']['macro_f1']) < 1e-12
            del model
            torch.cuda.empty_cache()
            reference = generalization_lab.evaluate(run_work, out, march, variants=VARIANTS,
                                                     save_predictions=False)
            row = dict(role=item['role'], config=record['config'], checkpoint_sha256=record['checkpoint_sha256'],
                initial_sha256=record['initial_sha256'], source_hashes=record['source_hashes'],
                selected_epoch=record['selected_epoch'], february=february,
                march_reference={v: reference[v]['metrics']['natural'] for v in VARIANTS})
            finite_numbers(row)
            rows.append(row)
            save('running')
        for row in rows[1:]:
            row['february_change_pp'] = {v: 100 * (row['february'][v]['macro_f1'] - rows[0]['february'][v]['macro_f1']) for v in VARIANTS}
            row['march_reference_change_pp'] = {v: 100 * (row['march_reference'][v]['macro_f1'] - rows[0]['march_reference'][v]['macro_f1']) for v in VARIANTS}
        current = None
        save('stage_complete', maximum_clean_f1_loss_pp=max(0., *[-r['february_change_pp']['baseline'] for r in rows[1:]]),
             current_clean_minus_prior_clean_pp=100 * (rows[0]['february']['baseline']['macro_f1'] - prior['val']['macro_f1']),
             checkpoint_selection=plan['checkpoint_selection'], limits=plan['reference'],
             augmentation_limit='Fixed once per flow; no added clean rows or online augmentation', next_stage_automatic=False)
        print('SIZE_AUGMENTATION_STAGE_COMPLETE', json.dumps(read(work / 'summary.json')), flush=True)
    except Exception as error:
        save('failed', error_type=type(error).__name__, error=str(error))
        raise


def self_check():
    x = np.zeros((3, 3, 30), dtype=np.int32)
    x[:, 0, :3] = [0, 17, 100]
    x[:, 1, :3] = [1, -1, 1]
    x[:, 2, :3] = [10, 30, 1600]
    original = x.copy()
    factors = np.asarray([.95, 1., 1.05], dtype=np.float32)
    changed = scale_flows(x, factors)
    assert np.array_equal(x, original) and not np.shares_memory(x, changed)
    assert np.array_equal(changed[:, :2], original[:, :2])
    assert not changed[:, :, 3:].any()
    assert changed[0, 2, :3].tolist() == [10, 28, 1520]  # np.rint uses ties-to-even.
    assert changed[2, 2, :3].tolist() == [10, 31, 1680]  # FP32 matches the existing stress path.
    assert changed[2, 2, 2] > 1500  # Clipping occurs later, not in augmentation.
    raw = dict(X=x, y=np.asarray([0, 1, 2]), id=np.asarray([100, 101, 102]), date=np.full(3, '20250101'))
    copied = {key: value.copy() for key, value in raw.items()}
    copied['X'] = changed
    assert all(np.array_equal(copied[k], raw[k]) and not np.shares_memory(copied[k], raw[k]) for k in ['y', 'id', 'date'])
    sampled = np.random.default_rng(AUGMENTATION_SEED).uniform(.98, 1.02, len(x)).astype(np.float32)
    assert np.array_equal(scale_flows(x, sampled), scale_flows(x, sampled.copy()))
    for bad in [np.asarray([np.nan, 1., 1.]), np.asarray([.94, 1., 1.]), np.ones(2)]:
        try:
            scale_flows(x, bad)
        except ValueError:
            pass
        else:
            raise AssertionError('Invalid factors accepted')
    x[0, 0, -1] = 1
    try:
        scale_flows(x, factors)
    except ValueError:
        pass
    else:
        raise AssertionError('Nonzero padding accepted')
    print('PASS: flow factors, FP32 rounding, raw bounds, unchanged IPT/DIR/padding/labels/IDs/dates and copied arrays')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path)
    parser.add_argument('--self-check', action='store_true')
    args = parser.parse_args()
    if args.self_check:
        self_check()
    elif args.root is None:
        parser.error('--root is required unless --self-check is used')
    else:
        main(args.root)
