"""Historical 2024 domain classification or masked-PPI reconstruction pretraining.

Masked reconstruction predicts clipped log-IPT and packet size at hidden valid
positions from the official 448-dimensional flow encoder. DIR remains context.
This is a flow-level reconstruction baseline, not a reproduction of packet MAE.
"""
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import runner


def encoder_state(model):
    return {key: value.detach().cpu().clone() for key, value in model.backbone.state_dict().items()
            if not key.startswith('classifier.')}


def state_sha(state):
    digest = hashlib.sha256()
    for key, value in sorted(state.items()):
        digest.update(key.encode())
        digest.update(str(value.dtype).encode())
        digest.update(np.asarray(value.shape, dtype='<i8').tobytes())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def finite_state(state):
    assert torch.stack([torch.isfinite(value).all() for value in state.values()]).all(), 'Nonfinite model state'


def source_stats(data):
    ids = data['id'].astype(str)
    dates = data['date'].astype(str)
    unique_dates, date_counts = np.unique(dates, return_counts=True)
    result = dict(rows=len(ids), unique_source_ids=len(np.unique(ids)),
                  source_ids_sha256=hashlib.sha256('\n'.join(sorted(ids.tolist())).encode()).hexdigest(),
                  first_date=str(unique_dates[0]), last_date=str(unique_dates[-1]),
                  date_counts=dict(zip(unique_dates.tolist(), date_counts.tolist())))
    for key in ['app', 'y_domain']:
        if key in data:
            labels, counts = np.unique(data[key], return_counts=True)
            result[key + '_counts'] = {str(label): int(count) for label, count in zip(labels, counts)}
    return result


def load_source(path, labeled=False):
    with np.load(path, allow_pickle=False) as archive:
        data = {key: archive[key].copy() for key in archive.files if key in ['X', 'id', 'date', 'app', 'y_domain', 'y']}
    assert all(key in data for key in ['X', 'id', 'date']), f'Missing source provenance: {path}'
    x = data['X']
    assert x.ndim == 3 and x.shape[1:] == (3, 30) and len(x) >= 1
    assert np.issubdtype(x.dtype, np.integer) and np.isfinite(x).all()
    assert np.isin(x[:, 1], [-1, 0, 1]).all(), 'Invalid packet direction'
    assert (x[:, [0, 2]] >= 0).all(), 'Negative IPT or packet size'
    assert len(data['id']) == len(data['date']) == len(x)
    assert len(np.unique(data['id'])) == len(x), 'Repeated official source ID'
    dates = np.char.replace(data['date'].astype(str), '-', '')
    assert np.char.startswith(dates, '2024').all(), 'Pretraining permits 2024 only'
    assert ((dates >= '20240101') & (dates <= '20241231')).all()
    if labeled:
        data['y_domain'] = data.get('y_domain', data.get('y'))
        labels = data['y_domain']
        assert labels is not None and labels.shape == (len(x),)
        assert np.issubdtype(labels.dtype, np.integer) and (labels >= 0).all()
    return data


def mask_packets(clean, ratio, generator, mask=None):
    """Hide IPT/SIZE after clipping; keep DIR and at least one visible packet."""
    valid = clean[:, 1].ne(0).cpu()
    assert (valid.sum(1) >= 2).all(), 'Reconstruction needs two valid packets per flow'
    if mask is None:
        noise = torch.rand(valid.shape, generator=generator)
        mask = (noise < ratio) & valid
        visible = noise.masked_fill(~valid, 2).argmin(1)
        mask[torch.arange(len(mask)), visible] = False
        missing = ~mask.any(1)
        if missing.any():
            candidates = noise.masked_fill(~valid, -1)
            candidates[torch.arange(len(mask)), visible] = -1
            hidden = candidates.argmax(1)
            mask[torch.arange(len(mask))[missing], hidden[missing]] = True
    assert mask.shape == valid.shape and not (mask & ~valid).any()
    assert mask.any(1).all() and (valid & ~mask).any(1).all()
    mask = mask.to(clean.device)
    corrupted = clean.clone()
    corrupted[:, 0].masked_fill_(mask, 0)
    corrupted[:, 2].masked_fill_(mask, 0)
    return corrupted, mask


def reconstruction_loss(features, decoder, clean, mask):
    target = torch.stack([torch.log1p(clean[:, 0]) / np.log1p(65000), clean[:, 2] / 1500], dim=-1)
    prediction = decoder(features).reshape(-1, 30, 2)
    return F.mse_loss(prediction[mask], target[mask])


def training_batches(count, batch, generator):
    chunks = list(torch.randperm(count, generator=generator).split(batch))
    # Keep every source row while avoiding a singleton BatchNorm training batch.
    if len(chunks) > 1 and len(chunks[-1]) == 1:
        tail = chunks.pop()
        chunks[-1] = torch.cat([chunks[-1], tail])
    return chunks


def pretrain(work, config):
    """Return metrics and a classifier-free backbone checkpoint for downstream use."""
    import teacher_lab

    work = Path(work).resolve()
    config = dict(config)
    config.setdefault('tap', 'pooled')
    config.setdefault('device', 'cuda' if torch.cuda.is_available() else 'cpu')
    config.setdefault('mask_ratio', .5)
    config.setdefault('weight_decay', .0001)
    config.setdefault('bn', 'update')
    config.setdefault('bn_freeze', False)
    config.setdefault('bn_affine_freeze', False)
    config.setdefault('freeze', 'none')
    config.setdefault('model', 'M2' if config['init'] == 'public' else 'M1')
    assert config['objective'] in ['domain', 'masked'] and config['init'] in ['public', 'random']
    assert config['init'] != 'public' or config['model'] == 'M2', 'Public init must load public weights'
    assert not config.get('encoder_path'), 'Use a fresh public/random initialization for this comparison'
    assert config['bn'] == 'update', 'Pretraining updates BatchNorm statistics'
    assert not config['bn_freeze'] and not config['bn_affine_freeze'] and config['freeze'] == 'none'
    assert config['epochs'] >= 1 and config['batch'] >= 2 and config['lr'] > 0
    assert 0 < config['mask_ratio'] < 1
    name = config['name']
    assert name and Path(name).name == name and name not in ['.', '..']
    out = work / 'pretraining' / name
    files = (['domain_pretrain_train.npz', 'domain_pretrain_validation.npz']
             if config['objective'] == 'domain' else ['pretrain_2024.npz'])
    paths = [work / 'data' / file if (work / 'data' / file).exists() else work / file for file in files]
    fingerprint = dict(config=config, data_sha256={path.name: runner.legacy.digest(path) for path in paths},
                       source_sha256={Path(path).name: runner.legacy.digest(path)
                                      for path in [__file__, teacher_lab.__file__, runner.__file__, runner.legacy.__file__]},
                       public_checkpoint_sha256=(runner.legacy.digest(runner.legacy.CHECKPOINT)
                                                 if config['init'] == 'public' else None))
    if (out / 'metrics.json').exists():
        record = json.loads((out / 'metrics.json').read_text())
        assert record['fingerprint'] == fingerprint, f'Pretraining cache config/data/source changed: {out}'
        assert record['encoder_sha256'] == runner.legacy.digest(out / 'encoder.pt'), 'Encoder artifact changed'
        state = torch.load(out / 'encoder.pt', weights_only=True, map_location='cpu')
        assert not any(key.startswith('classifier.') for key in state)
        finite_state(state)
        assert record['final_encoder_state_sha256'] == state_sha(state)
        return record
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'config.json').exists():
        assert json.loads((out / 'config.json').read_text()) == fingerprint, f'Incomplete cache changed: {out}'
    runner.atomic_json(out / 'config.json', fingerprint)
    if config['objective'] == 'domain':
        train, val = [load_source(path, labeled=True) for path in paths]
        labels = np.unique(train['y_domain'])
        assert np.array_equal(labels, np.arange(len(labels))) and len(labels) >= 2
        assert np.isin(val['y_domain'], labels).all()
        classes = len(labels)
    else:
        all_data = load_source(paths[0])
        assert len(all_data['X']) >= 3
        # Sorting IDs makes the fixed split independent of NPZ row order and initialization seed.
        ids = all_data['id'].astype(str)
        order = np.argsort(ids, kind='stable')
        order = order[np.random.default_rng(20241001).permutation(len(order))]
        validation_count = max(1, round(len(order) * .1))
        train = {key: value[order[validation_count:]] for key, value in all_data.items()}
        val = {key: value[order[:validation_count]] for key, value in all_data.items()}
        classes = None
    assert len(train['X']) >= 2 and len(val['X']) >= 1
    assert not set(train['id'].astype(str)) & set(val['id'].astype(str)), 'Pretraining IDs cross splits'
    source = dict(train=source_stats(train), validation=source_stats(val), shared_source_ids=0,
                  validation_use='historical pretraining objective only; no downstream labels or validation')
    tx = torch.from_numpy(runner.clip(train['X']))
    vx = torch.from_numpy(runner.clip(val['X']))
    assert torch.isfinite(tx).all() and torch.isfinite(vx).all()
    device = torch.device(config['device'])
    torch.manual_seed(config['seed'])
    model = teacher_lab.make_model(config, pretrained=config['init'] == 'public').to(device)
    model.backbone.save_psizes_hist = False
    initial = encoder_state(model)
    finite_state(model.state_dict())
    initial_parameter_sha = state_sha({key: value.detach() for key, value in model.backbone.named_parameters()
                                       if not key.startswith('classifier.')})
    if classes is not None:
        model.backbone.classifier = nn.Linear(448, classes).to(device)
        decoder = None
        ty = torch.as_tensor(train['y_domain'], dtype=torch.long)
        vy = torch.as_tensor(val['y_domain'], dtype=torch.long)
    else:
        model.backbone.classifier = nn.Identity()
        decoder = nn.Linear(448, 60).to(device)
        _, fixed_mask = mask_packets(vx, config['mask_ratio'], torch.Generator().manual_seed(20241002))
    parameters = list(model.parameters()) + ([] if decoder is None else list(decoder.parameters()))
    optimizer = torch.optim.AdamW(parameters, lr=config['lr'], weight_decay=config['weight_decay'])
    shuffle = torch.Generator().manual_seed(config['seed'])
    masks = torch.Generator().manual_seed(config['seed'] + 1000)

    @torch.inference_mode()
    def validate():
        model.eval()
        if decoder is not None:
            decoder.eval()
        total, weight, correct = 0., 0, 0
        for indices in torch.arange(len(vx)).split(config['batch']):
            clean = vx[indices]
            if decoder is None:
                features = teacher_lab.extract_features(model, clean.to(device))
                scores = model.backbone.classifier(features)
                labels = vy[indices].to(device)
                loss = F.cross_entropy(scores, labels)
                count = len(indices)
                correct += int((scores.argmax(1) == labels).sum())
            else:
                corrupted, mask = mask_packets(clean, config['mask_ratio'], masks, fixed_mask[indices])
                features = teacher_lab.extract_features(model, corrupted.to(device))
                loss = reconstruction_loss(features, decoder, clean.to(device), mask.to(device))
                count = int(mask.sum()) * 2
            assert torch.isfinite(loss), 'Nonfinite validation objective'
            total += float(loss) * count
            weight += count
        result = dict(objective=total / weight)
        if decoder is None:
            result['accuracy'] = correct / len(vx)
        return result

    started = time.perf_counter()
    initial_validation = validate()
    best, history, selected_epoch = float('inf'), [], None
    for epoch in range(1, config['epochs'] + 1):
        model.train()
        if decoder is not None:
            decoder.train()
        total, weight = 0., 0
        for indices in training_batches(len(tx), config['batch'], shuffle):
            clean = tx[indices]
            if decoder is None:
                features = teacher_lab.extract_features(model, clean.to(device))
                loss = F.cross_entropy(model.backbone.classifier(features), ty[indices].to(device))
                count = len(indices)
            else:
                corrupted, mask = mask_packets(clean, config['mask_ratio'], masks)
                features = teacher_lab.extract_features(model, corrupted.to(device))
                loss = reconstruction_loss(features, decoder, clean.to(device), mask.to(device))
                count = int(mask.sum()) * 2
            assert torch.isfinite(loss), 'Nonfinite pretraining objective'
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            assert torch.stack([torch.isfinite(parameter.grad).all() for parameter in parameters
                                if parameter.grad is not None]).all(), 'Nonfinite training gradient'
            optimizer.step()
            total += float(loss.detach()) * count
            weight += count
        finite_state(model.state_dict())
        if decoder is not None:
            finite_state(decoder.state_dict())
        validation = validate()
        row = dict(epoch=epoch, train_objective=total / weight, validation=validation)
        history.append(row)
        runner.log('PRETRAIN_EPOCH', name=name, **row)
        if validation['objective'] < best:
            best, selected_epoch = validation['objective'], epoch
            state = encoder_state(model)
            finite_state(state)
            torch.save(state, out / 'encoder.tmp')
            (out / 'encoder.tmp').replace(out / 'encoder.pt')
        runner.atomic_json(out / 'history.json', history)
    final_state = torch.load(out / 'encoder.pt', weights_only=True, map_location='cpu')
    finite_state(final_state)
    initial_sha, final_sha = state_sha(initial), state_sha(final_state)
    assert initial_sha != final_sha, 'Pretraining failed to update the encoder'
    final_parameter_sha = state_sha({key: final_state[key] for key, _ in model.backbone.named_parameters()
                                    if not key.startswith('classifier.')})
    assert initial_parameter_sha != final_parameter_sha, 'Only buffers changed; encoder parameters did not train'
    record = dict(status='complete', fingerprint=fingerprint, config=config, source=source,
                  objective=('supervised domain cross-entropy' if decoder is None else
                             'flow-level masked log-IPT/SIZE reconstruction MSE; DIR observed; not exact packet MAE'),
                  selection='minimum historical validation objective, fixed masks for reconstruction',
                  initial_validation=initial_validation, best_validation=history[selected_epoch - 1]['validation'],
                  selected_epoch=selected_epoch, epochs_run=len(history),
                  initial_encoder_state_sha256=initial_sha, final_encoder_state_sha256=final_sha,
                  initial_encoder_parameter_sha256=initial_parameter_sha,
                  final_encoder_parameter_sha256=final_parameter_sha,
                  encoder_path=str(out / 'encoder.pt'), encoder_sha256=runner.legacy.digest(out / 'encoder.pt'),
                  encoder_parameter_count=sum(parameter.numel() for key, parameter in model.backbone.named_parameters()
                                              if not key.startswith('classifier.')),
                  training_parameter_count=sum(parameter.numel() for parameter in parameters),
                  domain_classes=classes, optimization_seconds=time.perf_counter() - started,
                  downstream_validation_used=False)
    runner.atomic_json(out / 'metrics.json', record)
    return record
