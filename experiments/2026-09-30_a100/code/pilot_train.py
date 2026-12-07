"""Seed-42, 200-label development pilot. Reads only the prepared June split.

Use --model student, teacher, kd in that order; teacher_scratch/teacher_frozen
are the fixed pretraining controls. --benchmark runs one saved model
in a fresh CPU process. This is not the final temporal/generalization experiment.
"""
import argparse
import csv
import hashlib
import importlib.metadata
import json
import platform
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from cesnet_models.models import Model_30pktTCNET_256_Weights, model_30pktTCNET_256

ROOT = Path(__file__).resolve().parent
SUPPORT = ROOT.parent / 'research/2026-09-22_plan_support'
sys.path.insert(0, str(SUPPORT / 'checks'))
from check_teacher import observation_window

CLASSES = ['youtube', 'instagram', 'tiktok', 'snapchat', 'spotify', 'discord']
MODEL_KINDS = ['student', 'teacher', 'kd', 'teacher_scratch', 'teacher_frozen']
CHECKPOINT = SUPPORT / 'models/30pktTCNET_256_CESNET_QUIC22_Week46_Domains.pth'
CONFIG = dict(seed=42, batch_size=64, max_epochs=60, patience=12,
              student_lr=.001, teacher_lr=.0001, weight_decay=.0001,
              alpha=.5, tau=2., threads=2)


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def prepare_inputs(raw):
    observed = observation_window(raw)
    transform = Model_30pktTCNET_256_Weights.DEFAULT.transforms['ppi_transform']
    return torch.from_numpy(np.ascontiguousarray(transform(observed.copy()))).float()


def masked_mean(features, mask):
    return (features * mask).sum(-1) / mask.sum(-1).clamp_min(1)


class Student(nn.Module):
    def __init__(self, classes=6):
        super().__init__()
        self.blocks = nn.ModuleList([nn.Conv1d(3, 32, 5, padding=2),
                                    nn.Conv1d(32, 64, 3, padding=1),
                                    nn.Conv1d(64, 64, 3, padding=1)])
        self.head = nn.Linear(64, classes)

    def forward(self, ppi):
        mask = ppi[:, 1:2] != 0
        # Fixed encodings use no additional labeled/unlabeled fit data.
        x = torch.stack([torch.log1p(ppi[:, 0]) / np.log1p(1000),
                         ppi[:, 1], ppi[:, 2] / 1500], dim=1)
        for layer in self.blocks:
            x = F.relu(layer(x)) * mask
        return self.head(masked_mean(x, mask))


class Teacher(nn.Module):
    def __init__(self, pretrained=False, frozen=False):
        super().__init__()
        wrapper = model_30pktTCNET_256()
        if pretrained:
            assert digest(CHECKPOINT) == 'dc4b3333388239ac25b8c028c922965e2333cc151dd5fad951950099e86fabc4'
            state = torch.load(CHECKPOINT, map_location='cpu', weights_only=True)
            state.pop('arcface_module.W', None)
            wrapper.load_state_dict(state, strict=True)
        self.backbone = wrapper.backbone_model
        self.backbone.save_psizes_hist = False  # Disable unused histogram bookkeeping.
        self.backbone.classifier = nn.Linear(448, len(CLASSES))
        self.frozen = frozen
        if frozen:
            self.backbone.requires_grad_(False)
            self.backbone.classifier.requires_grad_(True)
            self.train()

    def train(self, mode=True):
        super().train(mode)
        if self.frozen:
            self.backbone.eval()  # Freeze BatchNorm buffers and disable encoder dropout.
            self.backbone.classifier.train(mode)
        return self

    def forward(self, ppi):
        return self.backbone(ppi, None)


def make_model(kind, pretrained=False):
    if kind not in MODEL_KINDS:
        raise ValueError(f'Unknown model: {kind}')
    if kind in ['teacher', 'teacher_scratch', 'teacher_frozen']:
        return Teacher(pretrained=pretrained and kind != 'teacher_scratch', frozen=kind == 'teacher_frozen')
    return Student()


def encoder_digest(model):
    state = model.backbone.state_dict()
    return hashlib.sha256(b''.join(name.encode() + value.numpy().tobytes()
                                  for name, value in state.items()
                                  if not name.startswith('classifier.'))).hexdigest()


@torch.no_grad()
def cache_embeddings(model, data, path):
    model.eval()
    features, saved = {}, {}
    for split in ['train', 'val']:
        features['X_' + split] = torch.cat([model.backbone.forward_features(batch, None)
                                            for batch in data['X_' + split].split(128)])
        assert features['X_' + split].shape == (len(data['y_' + split]), 448)
        assert torch.isfinite(features['X_' + split]).all()
        saved['embedding_' + split] = features['X_' + split].numpy()
        for key in ['identity_', 'date_', 'y_']:
            saved[key + split] = np.asarray(data[key + split])
    saved.update(representation=np.asarray('original public backbone forward_features, 448 dimensions'),
                 normalized=np.asarray(False), encoder_state_sha256=np.asarray(encoder_digest(model)),
                 public_checkpoint_sha256=np.asarray(digest(CHECKPOINT)))
    np.savez_compressed(path, **saved)
    return features


def loss_fn(student_logits, labels, teacher_logits=None, alpha=.5, tau=2.):
    ce = F.cross_entropy(student_logits, labels)
    if teacher_logits is None:
        return ce
    return (1 - alpha) * ce + alpha * tau**2 * F.kl_div(
        F.log_softmax(student_logits / tau, dim=1),
        F.softmax(teacher_logits.detach() / tau, dim=1), reduction='batchmean')


def classification_metrics(y, pred, classes=6):
    p, r, f, support = precision_recall_fscore_support(
        y, pred, labels=list(range(classes)), zero_division=0)
    return dict(accuracy=float(accuracy_score(y, pred)), macro_f1=float(f.mean()),
                precision=p.tolist(), recall=r.tolist(), f1=f.tolist(),
                support=support.tolist(),
                confusion_matrix=confusion_matrix(y, pred, labels=list(range(classes))).tolist())


def load_split():
    path = ROOT / 'data/split_seed42.npz'
    mapping = json.loads((ROOT / 'data/class_to_index.json').read_text())
    assert mapping == dict(zip(CLASSES, range(len(CLASSES)))), 'Different class output order'
    with np.load(path, allow_pickle=False) as f:
        data = {k: f[k].copy() for k in f.files}
    for split, count, first, last in [('train', 160, '20240601', '20240614'),
                                     ('val', 40, '20240615', '20240620')]:
        y = data['y_' + split]
        dates = np.char.replace(data['date_' + split].astype(str), '-', '')
        assert ((dates >= first) & (dates <= last)).all(), 'Forbidden date in development split'
        assert np.array_equal(np.bincount(y, minlength=6), [count] * 6)
        assert len(set(data['identity_' + split].tolist())) == len(y)
        data['X_' + split] = prepare_inputs(data['X_' + split])
        data['y_' + split] = torch.from_numpy(y.astype(np.int64))
    assert not set(data['identity_train']) & set(data['identity_val'])
    return data, digest(path)


@torch.inference_mode()
def predict(model, x):
    model.eval()
    return torch.cat([model(batch) for batch in x.split(128)])


def prediction_csv(path, split, data, logits):
    probs = logits.softmax(1).numpy()
    with path.open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['identity', 'date', 'true_index', 'pred_index'] + ['p_' + c for c in CLASSES])
        for identity, date, y, p in zip(data['identity_' + split], data['date_' + split],
                                        data['y_' + split].tolist(), probs):
            writer.writerow([identity, date, y, int(p.argmax()), *map(float, p)])


def peak_rss_mib():
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return value / (1024**2 if sys.platform == 'darwin' else 1024)


def train(kind, run_dir):
    data, split_hash = load_split()
    out = run_dir / kind
    out.mkdir(parents=True, exist_ok=False)
    frozen = kind == 'teacher_frozen'
    lr = CONFIG['teacher_lr'] if kind in ['teacher', 'teacher_scratch'] else CONFIG['student_lr']
    settings = dict(CONFIG, model=kind, classes=CLASSES, split_sha256=split_hash,
                    script_sha256=digest(__file__), stage='development_validation_only',
                    selection='max validation macro-F1; ties use min validation cross-entropy',
                    preprocessing='raw cumulative IPT<=1000ms, official clip; student fixed log-time/size scaling',
                    teacher_finetuning=('encoder frozen including BatchNorm/dropout; only new head updated' if frozen
                                        else 'all backbone/head parameters and BatchNorm statistics updated'),
                    effective_lr=lr,
                    device='cpu', precision='float32', platform=platform.platform(),
                    versions={n: importlib.metadata.version(n) for n in ['torch', 'cesnet-models', 'numpy', 'scikit-learn']})
    if kind in ['teacher', 'teacher_frozen']:
        settings['public_pretrained_checkpoint_sha256'] = digest(CHECKPOINT)
    if frozen:
        settings.update(learning_rate_note='1e-3 is a fixed head-only starting configuration, not tuned; differs from full-teacher 1e-4',
                        embedding_dimension=448, embedding_source='original public backbone forward_features',
                        embeddings_normalized=False, fit_split='train only; validation used for selection')
    elif kind == 'teacher_scratch':
        settings['initialization'] = 'random; identical Teacher architecture and full-teacher optimization configuration'
    write_json(out / 'config.json', settings)
    teacher_logits, target_seconds = None, 0.
    if kind == 'kd':
        target_start = time.perf_counter()
        teacher_dir = run_dir / 'teacher'
        teacher_config = json.loads((teacher_dir / 'config.json').read_text())
        assert teacher_config['split_sha256'] == split_hash and teacher_config['classes'] == CLASSES
        teacher = Teacher()
        teacher.load_state_dict(torch.load(teacher_dir / 'best.pt', map_location='cpu', weights_only=True), strict=True)
        teacher.requires_grad_(False)
        teacher_logits = predict(teacher, data['X_train']).clone()
        assert not teacher_logits.requires_grad and torch.isfinite(teacher_logits).all()
        np.save(out / 'teacher_train_logits.npy', teacher_logits.numpy())
        settings['teacher_checkpoint_sha256'] = digest(teacher_dir / 'best.pt')
        del teacher
        target_seconds = time.perf_counter() - target_start
        write_json(out / 'config.json', settings)
    # Reset AFTER teacher loading so both students start identically and see the same shuffle.
    torch.manual_seed(CONFIG['seed'])
    model = make_model(kind, pretrained=True)
    initial = hashlib.sha256(b''.join(p.detach().numpy().tobytes() for p in model.parameters())).hexdigest()
    inputs, training_model, extraction_seconds = data, model, 0.
    if frozen:
        encoder_before = encoder_digest(model)
        extraction_start = time.perf_counter()
        inputs = cache_embeddings(model, data, out / 'embeddings.npz')
        extraction_seconds = time.perf_counter() - extraction_start
        training_model = model.backbone.classifier
        settings.update(encoder_state_sha256=encoder_before, embeddings_sha256=digest(out / 'embeddings.npz'))
        write_json(out / 'config.json', settings)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr,
                                 weight_decay=CONFIG['weight_decay'])
    shuffle = torch.Generator().manual_seed(CONFIG['seed'])
    best_key, best_epoch, stale = (-1., float('-inf')), 0, 0
    history = []
    start = time.perf_counter()
    for epoch in range(1, CONFIG['max_epochs'] + 1):
        epoch_start = time.perf_counter()
        training_model.train()
        order = torch.randperm(len(data['y_train']), generator=shuffle)
        total_loss = 0.
        for indexes in order.split(CONFIG['batch_size']):
            scores = training_model(inputs['X_train'][indexes])
            loss = loss_fn(scores, data['y_train'][indexes],
                           None if teacher_logits is None else teacher_logits[indexes],
                           CONFIG['alpha'], CONFIG['tau'])
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite training loss; run remains incomplete')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(indexes)
        val_logits = predict(training_model, inputs['X_val'])
        val_loss = F.cross_entropy(val_logits, data['y_val']).item()
        metrics = classification_metrics(data['y_val'].numpy(), val_logits.argmax(1).numpy())
        key = (metrics['macro_f1'], -val_loss)
        if key > best_key:
            best_key, best_epoch, stale = key, epoch, 0
            temporary = out / 'best.tmp'
            torch.save(model.state_dict(), temporary)
            temporary.replace(out / 'best.pt')
        else:
            stale += 1
        row = dict(epoch=epoch, train_objective=total_loss / len(order), val_ce=val_loss,
                   val_macro_f1=metrics['macro_f1'], val_accuracy=metrics['accuracy'],
                   seconds=time.perf_counter() - epoch_start)
        history.append(row)
        print(json.dumps(dict(model=kind, **row)), flush=True)
        if stale >= CONFIG['patience']:
            break
    seconds = time.perf_counter() - start
    model.load_state_dict(torch.load(out / 'best.pt', map_location='cpu', weights_only=True), strict=True)
    result = dict(status='complete', model=kind, selected_epoch=best_epoch, epochs_run=len(history),
                  initial_parameter_sha256=initial, split_sha256=split_hash,
                  parameter_count=sum(p.numel() for p in model.parameters()),
                  trainable_parameter_count=sum(p.numel() for p in model.parameters() if p.requires_grad),
                  parameter_bytes=sum(p.numel() * p.element_size() for p in model.parameters()),
                  checkpoint_bytes=(out / 'best.pt').stat().st_size,
                  checkpoint_sha256=digest(out / 'best.pt'), optimization_seconds=seconds,
                  embedding_extraction_seconds=extraction_seconds,
                  teacher_target_seconds=target_seconds, process_peak_rss_mib=peak_rss_mib(),
                  independent_test_evaluated=False)
    if frozen:
        encoder_after = encoder_digest(model)
        assert encoder_before == encoder_after, 'Frozen encoder parameters or buffers changed'
        result.update(encoder_state_sha256_before=encoder_before, encoder_state_sha256_after=encoder_after,
                      encoder_unchanged=True, embeddings_sha256=digest(out / 'embeddings.npz'),
                      cached_head_max_abs_error={})
    for split in ['train', 'val']:
        logits = predict(model, data['X_' + split])
        if frozen:
            cached_logits = predict(training_model, inputs['X_' + split])
            torch.testing.assert_close(logits, cached_logits, atol=1e-6, rtol=1e-5)
            result['cached_head_max_abs_error'][split] = float((logits - cached_logits).abs().max())
        probabilities = logits.softmax(1)
        result[split] = classification_metrics(data['y_' + split].numpy(), logits.argmax(1).numpy())
        result[split]['cross_entropy'] = F.cross_entropy(logits, data['y_' + split]).item()
        result[split]['mean_entropy_nats'] = float((-(probabilities * probabilities.clamp_min(1e-12).log()).sum(1)).mean())
        prediction_csv(out / (split + '_predictions.csv'), split, data, logits)
    with (out / 'history.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    write_json(out / 'metrics.json', result)
    print(json.dumps(result, ensure_ascii=False), flush=True)


def benchmark(kind, run_dir):
    # One invocation per model: process memory never includes a second loaded model.
    out = run_dir / kind
    config = json.loads((out / 'config.json').read_text())
    split_path = ROOT / 'data/split_seed42.npz'
    assert config['split_sha256'] == digest(split_path)
    with np.load(split_path, allow_pickle=False) as f:
        x = prepare_inputs(f['X_val'])
    model = make_model(kind)
    model.load_state_dict(torch.load(out / 'best.pt', map_location='cpu', weights_only=True), strict=True)
    model.eval()
    torch.set_num_threads(1)
    with torch.inference_mode():
        for i in range(100):
            model(x[i % len(x): i % len(x) + 1])
        elapsed = []
        for i in range(1000):
            one = x[i % len(x): i % len(x) + 1]
            start = time.perf_counter_ns()
            model(one)
            elapsed.append((time.perf_counter_ns() - start) / 1e6)
    result = dict(model=kind, cpu_forward_only=True, engine='PyTorch eager', precision='float32',
                  batch_size=1, threads=1, warmup=100, repetitions=1000,
                  platform=platform.platform(), cpu_model=platform.processor(),
                  p50_ms=float(np.percentile(elapsed, 50)), p95_ms=float(np.percentile(elapsed, 95)),
                  process_peak_rss_mib=peak_rss_mib(),
                  note='Includes model-internal encoding; excludes observation, common clipping, capture, queue and policy.',
                  checkpoint_sha256=digest(out / 'best.pt'))
    write_json(out / 'benchmark.json', result)
    np.savetxt(out / 'forward_latency_ms.csv', elapsed, delimiter=',', header='ms', comments='')
    print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=MODEL_KINDS, required=True)
    parser.add_argument('--run-dir', type=Path, default=ROOT / 'runs/seed42')
    parser.add_argument('--benchmark', action='store_true')
    args = parser.parse_args()
    torch.manual_seed(CONFIG['seed'])
    np.random.seed(CONFIG['seed'])
    torch.set_num_threads(CONFIG['threads'])
    torch.use_deterministic_algorithms(True)
    if args.benchmark:
        benchmark(args.model, args.run_dir)
    else:
        train(args.model, args.run_dir)


if __name__ == '__main__':
    main()
