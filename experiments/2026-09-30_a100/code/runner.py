"""Personal QUIC exploration: January train, February validation, frozen April/May evaluation.

Reuses the existing teacher, student, KD loss, quality filter and metrics.
Run on Colab: python runner.py --work /content/quic_explore_20260930
"""
import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
import sys
sys.path[:0] = [str(HERE), str(HERE.parents[1] / 'pilot')]
try:
    import pilot_train as legacy
except ModuleNotFoundError as error:
    if error.name != 'pilot_train':
        raise
    import train as legacy

SEEDS = [42, 43, 44]
BUDGETS = [50, 200, 1000]
FEATURE_NAMES = ['IPT', 'DIR', 'SIZE']


class FeatureStudent(legacy.Student):
    def __init__(self, classes, drop=None):
        super().__init__(classes)
        self.drop = drop

    def forward(self, ppi):
        mask = ppi[:, 1:2] != 0
        x = torch.stack([torch.log1p(ppi[:, 0]) / np.log1p(65000),
                         ppi[:, 1], ppi[:, 2] / 1500], dim=1)
        if self.drop is not None:
            x[:, self.drop] = 0  # Keep the original valid-packet mask, including DIR ablation.
        for layer in self.blocks:
            x = F.relu(layer(x)) * mask
        return self.head(legacy.masked_mean(x, mask))


def nested_indices(labels, count, seed):
    rng = np.random.default_rng(seed)
    selected = []
    for label in range(int(labels.max()) + 1):
        rows = np.flatnonzero(labels == label)
        if len(rows) < count:
            raise ValueError(f'Class {label}: {len(rows)} valid rows, need {count}')
        selected.extend(rng.permutation(rows)[:count])
    return np.asarray(selected, dtype=np.int64)


def statistics(ppi):
    mask = ppi[:, 1] != 0
    features = [mask.sum(1), (ppi[:, 1] == 1).sum(1), (ppi[:, 1] == -1).sum(1),
                ((ppi[:, 1, 1:] != ppi[:, 1, :-1]) & mask[:, 1:]).sum(1)]
    names = ['packet_count', 'forward_count', 'reverse_count', 'direction_changes']
    for channel, name in [(0, 'ipt'), (2, 'size')]:
        values = np.where(mask, ppi[:, channel].astype(float), np.nan)
        for stat, fn in [('mean', np.nanmean), ('std', np.nanstd), ('min', np.nanmin),
                         ('max', np.nanmax), ('sum', np.nansum), ('median', np.nanmedian)]:
            features.append(fn(values, axis=1))
            names.append(f'{name}_{stat}')
    return np.column_stack(features).astype(np.float32), names


def log(stage, **values):
    print(json.dumps(dict(stage=stage, **values), ensure_ascii=False), flush=True)


def atomic_json(path, value):
    temporary = Path(str(path) + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    temporary.replace(path)


def raw_month(h5_path, month, codes=None):
    import tables
    arrays = {key: [] for key in ['X', 'app', 'id', 'date']}
    quality_counts = {}
    with tables.open_file(h5_path, 'r') as h5:
        for table in sorted(h5.root.flows._f_iter_nodes(), key=lambda node: node._v_name):
            day = table._v_name.removeprefix('D')
            if not day.startswith(month):
                continue
            app = table.col('APP')
            positions = np.flatnonzero(~np.isin(app, [0, 51, 52]) if codes is None else np.isin(app, codes))
            x = table.read_coordinates(positions, field='PPI')
            valid, reasons = preparation.quality(x)
            quality_counts[day] = dict(candidates=len(x), accepted=int(valid.sum()),
                                      reasons={name: int(value.sum()) for name, value in reasons.items()})
            positions, x = positions[valid], x[valid]
            arrays['X'].append(x)
            arrays['app'].append(app[positions])
            arrays['id'].append(table.read_coordinates(positions, field='ID'))
            arrays['date'].append(np.full(len(x), day))
    result = {key: np.concatenate(value) for key, value in arrays.items()}
    assert len(np.unique(result['id'])) == len(result['id']), 'Repeated official source ID'
    return result, quality_counts


def clip(raw):
    # The new design observes up to 30 packets; the old pilot's 1-second crop is not applied.
    transform = legacy.Model_30pktTCNET_256_Weights.DEFAULT.transforms['ppi_transform']
    return np.ascontiguousarray(transform(raw.copy()), dtype=np.float32)


def split_hashes(x):
    return np.asarray([hashlib.sha256(row.astype('<i4').tobytes()).hexdigest() for row in x])


def prepare(work):
    manifest_path = work / 'data_manifest.json'
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        for name, sha in manifest['artifacts'].items():
            assert legacy.digest(work / name) == sha, f'Prepared data changed: {name}'
        legacy.CLASSES = manifest['classes']
        return manifest
    source = work / 'CESNET-QUICEXT-25-XS.h5'
    import tables
    with tables.open_file(source, 'r') as h5:
        app_enum = {name: int(code) for name, code in dict(h5.get_node('/flows/D20250101').get_enum('APP')).items()}
    january, january_quality = raw_month(source, '202501')
    frequencies = {name: int((january['app'] == code).sum()) for name, code in app_enum.items()}
    classes = sorted([name for name, count in frequencies.items()
                      if count >= 1000 and name not in ['default-background', 'google-background', 'facebook-background']],
                     key=lambda name: (-frequencies[name], name))[:20]
    codes = [app_enum[name] for name in classes]
    assert len(classes) >= 2
    selected = np.isin(january['app'], codes)
    january = {key: value[selected] for key, value in january.items()}
    january['y'] = np.asarray([codes.index(int(code)) for code in january['app']], dtype=np.int64)
    february, february_quality = raw_month(source, '202502', codes)
    february['y'] = np.asarray([codes.index(int(code)) for code in february['app']], dtype=np.int64)
    counts = np.bincount(february['y'], minlength=len(classes))
    validation_count = min(200, int(counts.min()))
    if validation_count < 1:
        raise ValueError('A January-selected class is absent in February; keep selection and report the blocker')
    val_indices = nested_indices(february['y'], validation_count, 20260930)
    val = {key: value[val_indices] for key, value in february.items()}
    assert not set(january['id']) & set(val['id']), 'Source ID crosses train/validation'
    val_hashes = split_hashes(val['X'])
    np.savez_compressed(work / 'validation.npz', **val)
    overlap = {}
    for seed in SEEDS:
        train_indices = nested_indices(january['y'], 1000, seed)
        train = {key: value[train_indices] for key, value in january.items()}
        assert np.array_equal(np.bincount(train['y']), [1000] * len(classes))
        assert np.char.startswith(train['date'], '202501').all()
        hashes = split_hashes(train['X'])
        overlap[str(seed)] = dict(shared_feature_hashes=len(set(hashes) & set(val_hashes)),
                                 validation_matches=int(np.isin(val_hashes, hashes).sum()))
        np.savez_compressed(work / f'train_seed{seed}.npz', **train)
    manifest = dict(classes=classes, codes=codes, january_eligible_counts=frequencies,
                    validation_per_class=validation_count, validation_source_counts=counts.tolist(),
                    quality_january=january_quality, quality_february=february_quality,
                    feature_collision_report=overlap, duplicate_policy='Retain PPI feature collisions; source IDs must be unique and disjoint',
                    source_sha256='6b323c4c53b7c9d0ec9011f895b3c5ba6b35247576e41ef19fe84ab8632810ab',
                    artifacts={path.name: legacy.digest(path) for path in sorted(work.glob('*.npz'))})
    atomic_json(manifest_path, manifest)
    legacy.CLASSES = classes
    log('DATA_READY', classes=classes, validation_per_class=validation_count, overlap=overlap)
    return manifest


def experiment_configs():
    configs = []
    for seed in SEEDS:
        for budget in BUDGETS:
            for model in ['M0', 'M1', 'M2', 'M3', 'M4', 'M5', 'FrozenLinear']:
                configs.append(dict(name=model, model=model, seed=seed, budget=budget, lr=None,
                                    alpha=.5, tau=2., drop=None))
        for channel in range(3):
            configs.append(dict(name='M3_without_' + FEATURE_NAMES[channel], model='M3', seed=seed,
                                budget=200, lr=None, alpha=.5, tau=2., drop=channel))
        for alpha, tau in [(.3, 1.), (.7, 4.)]:
            configs.append(dict(name=f'M5_alpha{alpha}_tau{tau}', model='M5', seed=seed,
                                budget=200, lr=None, alpha=alpha, tau=tau, drop=None))
        for model in ['M3', 'M5']:
            configs.append(dict(name=model + '_lr0.003', model=model, seed=seed, budget=200,
                                lr=.003, alpha=.5, tau=2., drop=None))
    assert len(configs) == 84
    return configs


def output_dir(work, config):
    return work / 'runs' / f"seed{config['seed']}_n{config['budget']}" / config['name']


def model_for(config, pretrained=False):
    if config['model'] in ['M1', 'M2', 'FrozenLinear']:
        return legacy.Teacher(pretrained=pretrained and config['model'] != 'M1',
                              frozen=config['model'] == 'FrozenLinear')
    return FeatureStudent(len(legacy.CLASSES), config['drop'])


@torch.inference_mode()
def logits(model, x, batch=1024):
    model.eval()
    return torch.cat([model(part).cpu() for part in x.split(batch)])


def metrics(labels, predictions):
    return legacy.classification_metrics(np.asarray(labels), np.asarray(predictions), len(legacy.CLASSES))


def training_data(work, seed, budget, device):
    with np.load(work / f'train_seed{seed}.npz', allow_pickle=False) as archive:
        train = dict(archive)
    indices = np.concatenate([np.flatnonzero(train['y'] == c)[:budget] for c in range(len(legacy.CLASSES))])
    train = {key: value[indices] for key, value in train.items()}
    with np.load(work / 'validation.npz', allow_pickle=False) as archive:
        val = dict(archive)
    tx = torch.from_numpy(clip(train['X'])).to(device)
    vx = torch.from_numpy(clip(val['X'])).to(device)
    ty = torch.from_numpy(train['y']).to(device)
    vy = torch.from_numpy(val['y']).to(device)
    return train, val, tx, vx, ty, vy


def train_one(work, config):
    out = output_dir(work, config)
    if (out / 'metrics.json').exists():
        return json.loads((out / 'metrics.json').read_text())
    out.mkdir(parents=True, exist_ok=True)
    atomic_json(out / 'config.json', config)
    train, val, tx, vx, ty, vy = training_data(work, config['seed'], config['budget'], 'cuda')
    targets, teacher_hash = None, None
    if config['model'] in ['M4', 'M5']:
        teacher_config = dict(config, name='M1' if config['model'] == 'M4' else 'M2',
                              model='M1' if config['model'] == 'M4' else 'M2')
        teacher_path = output_dir(work, teacher_config) / 'best.pt'
        teacher = model_for(teacher_config).cuda().eval()
        teacher.load_state_dict(torch.load(teacher_path, weights_only=True, map_location='cpu'), strict=True)
        targets = logits(teacher, tx).cuda()
        teacher_hash = legacy.digest(teacher_path)
        del teacher
    torch.manual_seed(config['seed'])
    np.random.seed(config['seed'])
    started = time.perf_counter()
    if config['model'] == 'M0':
        import lightgbm as lgb
        features, names = statistics(tx.cpu().numpy())
        validation_features, _ = statistics(vx.cpu().numpy())
        model = lgb.LGBMClassifier(n_estimators=500, learning_rate=.05, num_leaves=15,
                                  min_child_samples=20, reg_lambda=1., n_jobs=2,
                                  random_state=config['seed'], verbosity=-1, deterministic=True, force_col_wise=True)
        model.fit(features, train['y'], eval_set=[(validation_features, val['y'])],
                  callbacks=[lgb.early_stopping(30, verbose=False)])
        model.booster_.save_model(str(out / 'best.txt'))
        train_result = metrics(train['y'], model.predict(features))
        val_result = metrics(val['y'], model.predict(validation_features))
        record = dict(status='complete', config=config, train=train_result, val=val_result,
                      optimization_seconds=time.perf_counter() - started, feature_names=names,
                      selected_epoch=int(model.best_iteration_), parameters=None,
                      initial_sha256=None, checkpoint_sha256=legacy.digest(out / 'best.txt'))
    else:
        model = model_for(config, pretrained=True).cuda()
        initial_hash = hashlib.sha256(b''.join(p.detach().cpu().numpy().tobytes() for p in model.parameters())).hexdigest()
        frozen = config['model'] == 'FrozenLinear'
        inputs_train, inputs_val, training_model = tx, vx, model
        if frozen:
            model.eval()
            with torch.no_grad():
                inputs_train = torch.cat([model.backbone.forward_features(part, None) for part in tx.split(1024)])
                inputs_val = torch.cat([model.backbone.forward_features(part, None) for part in vx.split(1024)])
            training_model = model.backbone.classifier
        lr = config['lr'] or (.0001 if config['model'] in ['M1', 'M2'] else .001)
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=.0001)
        shuffle = torch.Generator().manual_seed(config['seed'])
        best, stale, history = (-1., float('-inf')), 0, []
        for epoch in range(1, 121):
            training_model.train()
            order = torch.randperm(len(ty), generator=shuffle)
            losses = []
            for batch_indices in order.split(128):
                batch_indices = batch_indices.cuda()
                scores = training_model(inputs_train[batch_indices])
                loss = legacy.loss_fn(scores, ty[batch_indices], None if targets is None else targets[batch_indices],
                                      config['alpha'], config['tau'])
                if not torch.isfinite(loss):
                    raise RuntimeError('Nonfinite training objective')
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                losses.append(float(loss.detach()))
            validation_logits = logits(training_model, inputs_val)
            validation_metrics = metrics(val['y'], validation_logits.argmax(1).numpy())
            val_ce = float(F.cross_entropy(validation_logits, vy.cpu()))
            key = (validation_metrics['macro_f1'], -val_ce)
            history.append(dict(epoch=epoch, train_objective=float(np.mean(losses)), val_macro_f1=key[0], val_ce=val_ce))
            if key > best:
                best, selected_epoch, stale = key, epoch, 0
                torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, out / 'best.tmp')
                (out / 'best.tmp').replace(out / 'best.pt')
            else:
                stale += 1
            if epoch % 20 == 0:
                log('EPOCH', name=config['name'], seed=config['seed'], budget=config['budget'], epoch=epoch, val_f1=key[0])
            if stale >= 20:
                break
        model.load_state_dict(torch.load(out / 'best.pt', weights_only=True, map_location='cpu'), strict=True)
        if frozen:
            torch.testing.assert_close(logits(model, vx), logits(training_model, inputs_val), atol=1e-5, rtol=1e-4)
        torch.cuda.synchronize()
        seconds = time.perf_counter() - started
        record = dict(status='complete', config=config, selected_epoch=selected_epoch, epochs_run=len(history),
                      train=metrics(train['y'], logits(model, tx).argmax(1).numpy()),
                      val=metrics(val['y'], logits(model, vx).argmax(1).numpy()),
                      optimization_seconds=seconds, parameters=sum(p.numel() for p in model.parameters()),
                      initial_sha256=initial_hash, teacher_sha256=teacher_hash,
                      checkpoint_sha256=legacy.digest(out / 'best.pt'))
        with (out / 'history.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(history[0]))
            writer.writeheader()
            writer.writerows(history)
        np.savez_compressed(out / 'validation_predictions.npz', y=val['y'], pred=logits(model, vx).argmax(1).numpy())
        del model
    atomic_json(out / 'metrics.json', record)
    log('RUN_COMPLETE', name=config['name'], seed=config['seed'], budget=config['budget'],
        train_f1=record['train']['macro_f1'], val_f1=record['val']['macro_f1'], seconds=record['optimization_seconds'])
    return record


def evaluate_frozen(work, configs, data_manifest):
    # This file is written before reading April/May PPI or producing any test predictions.
    frozen = dict(configs=configs, classes=legacy.CLASSES, data_manifest_sha256=legacy.digest(work / 'data_manifest.json'),
                  checkpoints={str(output_dir(work, c).relative_to(work)): json.loads((output_dir(work, c) / 'metrics.json').read_text())['checkpoint_sha256'] for c in configs},
                  selection_closed=True, warning='Personal exploratory evaluation; repeated future tuning would invalidate independent-test claims')
    freeze_path = work / 'evaluation_freeze.json'
    if freeze_path.exists():
        assert json.loads(freeze_path.read_text()) == frozen, 'Evaluation settings/checkpoints changed after freeze'
    else:
        atomic_json(freeze_path, frozen)
    for month in ['202504', '202505']:
        marker = work / f'evaluation_{month}_complete.json'
        if marker.exists():
            continue
        prepared = work / f'evaluation_{month}.npz'
        if prepared.exists():
            assert legacy.digest(prepared) == data_manifest['evaluation_artifacts'][prepared.name]
            with np.load(prepared, allow_pickle=False) as archive:
                raw = dict(archive)
            quality_counts = json.loads((work / f'evaluation_{month}_quality.json').read_text())
        else:
            raw, quality_counts = raw_month(work / 'CESNET-QUICEXT-25-XS.h5', month, data_manifest['codes'])
        y = np.asarray([data_manifest['codes'].index(int(c)) for c in raw['app']], dtype=np.int64)
        x = torch.from_numpy(clip(raw['X'])).cuda()
        development_ids = set()
        for path in [work / 'validation.npz', *[work / f'train_seed{s}.npz' for s in SEEDS]]:
            with np.load(path, allow_pickle=False) as archive:
                development_ids.update(archive['id'])
        assert not set(raw['id']) & development_ids
        np.savez_compressed(work / f'evaluation_{month}_ids.npz', id=raw['id'], date=raw['date'], y=y)
        stats, _ = statistics(x.cpu().numpy())
        test_hashes = split_hashes(raw['X'])
        training_hashes = {}
        for seed in SEEDS:
            with np.load(work / f'train_seed{seed}.npz', allow_pickle=False) as archive:
                for budget in BUDGETS:
                    indices = np.concatenate([np.flatnonzero(archive['y'] == c)[:budget] for c in range(len(legacy.CLASSES))])
                    training_hashes[(seed, budget)] = split_hashes(archive['X'][indices])
        log('EVALUATION_MONTH', month=month, rows=len(y), support=np.bincount(y, minlength=len(legacy.CLASSES)).tolist())
        for config in configs:
            out = output_dir(work, config)
            target = out / f'test_{month}.json'
            if target.exists():
                continue
            if config['model'] == 'M0':
                import lightgbm as lgb
                model = lgb.Booster(model_file=str(out / 'best.txt'))
                pred = model.predict(stats).argmax(1)
            else:
                model = model_for(config).cuda().eval()
                model.load_state_dict(torch.load(out / 'best.pt', weights_only=True, map_location='cpu'), strict=True)
                pred = logits(model, x).argmax(1).numpy()
            result = metrics(y, pred)
            unseen = ~np.isin(test_hashes, training_hashes[(config['seed'], config['budget'])])
            result['feature_unseen_rows'] = int(unseen.sum())
            result['feature_unseen'] = metrics(y[unseen], pred[unseen]) if unseen.any() else None
            atomic_json(target, result)
            np.savez_compressed(out / f'predictions_{month}.npz', pred=pred.astype(np.int16))
            del model
        atomic_json(marker, dict(rows=len(y), support=np.bincount(y, minlength=len(legacy.CLASSES)).tolist(), quality=quality_counts))
        del x, raw, stats


def summarize(work, configs):
    rows = []
    for c in configs:
        out = output_dir(work, c)
        record = json.loads((out / 'metrics.json').read_text())
        row = dict(name=c['name'], model=c['model'], seed=c['seed'], labels_per_class=c['budget'],
                   train_f1=record['train']['macro_f1'], val_f1=record['val']['macro_f1'],
                   parameters=record.get('parameters'), seconds=record['optimization_seconds'])
        for month in ['202504', '202505']:
            row['f1_' + month] = json.loads((out / f'test_{month}.json').read_text())['macro_f1']
        rows.append(row)
    with (work / 'comparison.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    aggregates = []
    for name, budget in sorted({(r['name'], r['labels_per_class']) for r in rows}):
        group = [r for r in rows if r['name'] == name and r['labels_per_class'] == budget]
        aggregate = dict(name=name, labels_per_class=budget, repeats=len(group))
        for metric in ['train_f1', 'val_f1', 'f1_202504', 'f1_202505', 'seconds']:
            aggregate[metric + '_mean'] = float(np.mean([r[metric] for r in group]))
            aggregate[metric + '_std'] = float(np.std([r[metric] for r in group], ddof=1))
        aggregates.append(aggregate)
    paired = []
    for budget in BUDGETS:
        for reference in ['M3', 'M4', 'M2']:
            item = dict(labels_per_class=budget, comparison='M5-' + reference)
            for metric in ['val_f1', 'f1_202504', 'f1_202505']:
                differences = [next(r[metric] for r in rows if r['name'] == 'M5' and r['seed'] == seed and r['labels_per_class'] == budget)
                               - next(r[metric] for r in rows if r['name'] == reference and r['seed'] == seed and r['labels_per_class'] == budget) for seed in SEEDS]
                item[metric] = dict(mean=float(np.mean(differences)), std=float(np.std(differences, ddof=1)), repeats=differences)
            paired.append(item)
    result = dict(status='complete', runs=len(rows), aggregates=aggregates, paired_differences=paired)
    atomic_json(work / 'summary.json', result)
    log('ALL_COMPLETE', runs=len(rows), primary=[r for r in aggregates if r['labels_per_class'] == 200 and r['name'] in ['M0', 'M1', 'M2', 'M3', 'M4', 'M5', 'FrozenLinear']])


def main():
    global preparation
    try:
        import pilot_prepare as preparation
    except ModuleNotFoundError as error:
        if error.name != 'pilot_prepare':
            raise
        import prepare_data as preparation
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, required=True)
    args = parser.parse_args()
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    assert torch.cuda.is_available() and 'A100' in torch.cuda.get_device_name(0)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    legacy.CHECKPOINT = work / '30pktTCNET_256_CESNET_QUIC22_Week46_Domains.pth'
    assert legacy.digest(legacy.CHECKPOINT) == 'dc4b3333388239ac25b8c028c922965e2333cc151dd5fad951950099e86fabc4'
    configs = experiment_configs()
    atomic_json(work / 'experiment_plan.json', dict(purpose='personal_exploration', configs=configs, train_month='202501',
                validation_month='202502', test_months=['202504', '202505'], seeds=SEEDS, budgets=BUDGETS,
                max_epochs=120, patience=20, batch_size=128, precision='FP32, TF32 disabled',
                student_encoding='log1p(IPT)/log1p(65000), DIR unchanged, SIZE/1500; no fitted statistics',
                model_selection='max February macro-F1, tie min cross-entropy; LightGBM early stopping uses February logloss',
                source_hashes={path.name: legacy.digest(path) for path in [HERE / 'runner.py', Path(legacy.__file__), Path(preparation.__file__)]},
                hardware=dict(gpu=torch.cuda.get_device_name(0), python=platform.python_version(), platform=platform.platform()),
                versions={name: importlib.metadata.version(name) for name in ['torch', 'numpy', 'tables', 'cesnet-models', 'scikit-learn', 'lightgbm']}))
    data_manifest = prepare(work)
    for index, config in enumerate(configs):
        log('RUN_START', index=index + 1, total=len(configs), **config)
        train_one(work, config)
    for seed in SEEDS:
        for budget in BUDGETS:
            hashes = [json.loads((output_dir(work, dict(seed=seed, budget=budget, name=name)) / 'metrics.json').read_text())['initial_sha256'] for name in ['M3', 'M4', 'M5']]
            assert len(set(hashes)) == 1, 'Paired student initial weights differ'
    evaluate_frozen(work, configs, data_manifest)
    summarize(work, configs)


if __name__ == '__main__':
    main()
