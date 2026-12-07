"""Local matched retraining ablations; writes only within this experiment directory."""
import sys
sys.dont_write_bytecode = True
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCE = HERE.parent / '2026-11-02_student_followup'
sys.path.insert(0, str(SOURCE))

import argparse
import csv
import fcntl
import json
import math
import os
import platform
import subprocess
import time
from datetime import datetime, timezone

import numpy as np
import torch
from torch.nn import functional as F
from followup_models import Student
from campaign import (digest, dump, state_digest, score, selection_key, fit_schedule,
                      lr_factor, save_weights)
from evaluate import load_source, metrics, array_digest, save_npz

SEEDS = list(range(201, 206))
VARIANTS = {'full': None, 'no_ipt': 0, 'no_dir': 1, 'no_size': 2}
MONTHS = ['202501', '202504', '202505']
COHORT = 'google_only20'


def utc():
    return datetime.now(timezone.utc).isoformat()


class AblatedStudent(Student):
    def __init__(self, variant):
        super().__init__(20, 'baseline')
        self.removed_channel = VARIANTS[variant]

    def forward(self, ppi, stats=None):
        # Preserve packet occupancy even when DIR values are removed.
        mask = ppi[:, 1:2] != 0
        x = torch.stack([torch.log1p(ppi[:, 0]) / math.log1p(65000),
                         ppi[:, 1], ppi[:, 2] / 1500], dim=1)
        if self.removed_channel is not None:
            x[:, self.removed_channel] = 0
        for block in self.blocks:
            x = F.relu(block(x)) * mask
        return self.head(x.sum(-1) / mask.sum(-1).clamp_min(1))


class ResourceGuard:
    """Yield this side experiment if another local ML evaluation is running."""
    def __init__(self):
        self.last_check = 0.
        self.paused_seconds = 0.
        self.events = []

    def check(self, force=False):
        if not force and time.monotonic() - self.last_check < 1.:
            return
        started = None
        while True:
            rows = subprocess.check_output(['ps', '-axo', 'pid=,comm=,args='], text=True)
            blockers = []
            for row in rows.splitlines():
                fields = row.split(None, 2)
                if len(fields) != 3 or int(fields[0]) == os.getpid():
                    continue
                pid, command, args = fields
                if 'python' not in command.lower():
                    continue
                if any(name in args for name in ['postprocess.py', 'postprocess_local.py',
                                                  'evaluate.py', 'benchmark.py']):
                    blockers.append(dict(pid=int(pid), command=args))
            if not blockers:
                if started is not None:
                    seconds = time.monotonic() - started
                    self.paused_seconds += seconds
                    self.events.append(dict(resumed_utc=utc(), paused_seconds=seconds))
                    dump(HERE / 'resource_yield.json', self.events)
                    print(json.dumps(dict(resource_resumed=True, seconds=seconds)), flush=True)
                self.last_check = time.monotonic()
                return
            if started is None:
                torch.mps.synchronize()
                started = time.monotonic()
                self.events.append(dict(paused_utc=utc(), blockers=blockers))
                dump(HERE / 'resource_yield.json', self.events)
                print(json.dumps(dict(resource_paused=True, blockers=blockers)), flush=True)
            time.sleep(2)


def initial_model(seed, variant, index):
    entry = index[COHORT][str(seed)]['baseline']
    path = SOURCE / entry['file']
    assert digest(path) == entry['file_sha256']
    model = AblatedStudent(variant)
    payload = torch.load(path, map_location='cpu', weights_only=True)
    model.load_state_dict(payload['model'], strict=True)
    assert state_digest(model) == entry['state_sha256']
    return model, entry


def source_data(name, manifest):
    path = SOURCE / 'inputs' / name
    assert digest(path) == manifest[f'inputs/{name}']
    with np.load(path, allow_pickle=False) as f:
        data = {key: f[key] for key in ['X', 'y', 'id']}
    assert data['X'].shape == (len(data['y']), 3, 30)
    assert np.isfinite(data['X']).all()
    return data


def focused_checks(index, train):
    x = torch.tensor(train['X'][:32], dtype=torch.float32)
    record = {}
    for variant, old_variant in [('full', 'baseline'), ('no_size', 'no_size')]:
        model, _ = initial_model(201, variant, index)
        reference = Student(20, old_variant)
        reference.load_state_dict(model.state_dict())
        with torch.no_grad():
            error = float((model(x) - reference(x)).abs().max())
        assert error == 0., (variant, error)
        record[f'{variant}_original_forward_max_abs_error'] = error
    for variant, channel in list(VARIANTS.items())[1:]:
        model, _ = initial_model(201, variant, index)
        changed = x.clone()
        if channel == 1:
            changed[:, 1] *= -1  # Retains occupancy, reverses every direction.
        else:
            changed[:, channel] = changed[:, channel] + 123
        with torch.no_grad():
            a, b = model(x), model(changed)
        assert torch.equal(a, b), variant
        record[f'{variant}_excluded_values_have_no_effect'] = True
    # DIR ablation still propagates packet information and gradients.
    model, _ = initial_model(201, 'no_dir', index)
    model(x).sum().backward()
    assert model.blocks[0].weight.grad[:, [0, 2]].abs().sum() > 0
    assert model.blocks[0].weight.grad[:, 1].abs().sum() == 0
    record['no_dir_valid_packets_and_other_channel_gradients_preserved'] = True
    model, _ = initial_model(201, 'full', index)
    with torch.no_grad():
        cpu = model(x)
        gpu = model.to('mps')(x.to('mps')).cpu()
    error = float((cpu - gpu).abs().max())
    assert error < .002, error
    record['mps_cpu_initial_logits_max_abs_error'] = error
    dump(HERE / 'focused_checks.json', record)


@torch.inference_mode()
def predict(model, x, guard):
    model.eval()
    parts = []
    for i in range(0, len(x), 512):
        guard.check()
        logits = model(x[i:i+512]).cpu()
        assert torch.isfinite(logits).all()
        parts.append(logits)
    return torch.cat(parts)


def fit(seed, variant, train, validation, index, protocol, guard):
    out = HERE / 'fits' / f'{variant}_s{seed}'
    if out.exists():
        raise FileExistsError(f'Refuse overwriting a fit: {out}')
    out.mkdir(parents=True)
    schedule = protocol['schedule']
    model, entry = initial_model(seed, variant, index)
    meta = dict(seed=seed, variant=variant, cohort=COHORT,
                protocol_sha256=digest(HERE / 'protocol.json'),
                initial_state_sha256=entry['state_sha256'],
                input_sha256=protocol['source_hashes'][f'inputs/{COHORT}_s{seed}.npz'],
                validation_input_sha256=protocol['source_hashes'][f'inputs/{COHORT}_validation.npz'],
                parameters=sum(p.numel() for p in model.parameters()), device='mps')
    model.to('mps')
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.0001)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda t: lr_factor(t, schedule['warmup_updates'], schedule['total_updates']))
    x = torch.tensor(train['X'], dtype=torch.float32, device='mps')
    y = torch.tensor(train['y'], dtype=torch.long, device='mps')
    vx = torch.tensor(validation['X'], dtype=torch.float32, device='mps')
    torch.manual_seed(seed + 30000)
    start, pause_start = time.perf_counter(), guard.paused_seconds
    history, best_key, updates = [], None, 0
    for epoch in range(50):
        guard.check(force=True)
        permutation = torch.randperm(len(y), generator=torch.Generator().manual_seed(
            seed * 100000 + epoch)).to('mps')
        model.train()
        total_loss = 0.
        for ii in permutation.split(128):
            guard.check()
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x[ii]), y[ii])
            assert torch.isfinite(loss), 'Nonfinite loss'
            loss.backward()
            assert torch.stack([torch.isfinite(p.grad).all() for p in model.parameters()]).all()
            optimizer.step()
            scheduler.step()
            updates += 1
            total_loss += float(loss.detach()) * len(ii)
        validation_score = score(validation['y'], predict(model, vx, guard), 20)
        history.append(dict(epoch=epoch+1, updates=updates, train_loss=total_loss/len(y),
                            validation=validation_score))
        key = selection_key(validation_score, epoch+1)
        if best_key is None or key > best_key:
            best_key = key
            save_weights(out / 'best.pt', model, meta, epoch+1, updates)
        dump(out / 'history.json', history)
        status = dict(state='training', seed=seed, variant=variant, epoch=epoch+1,
                      completed_fits=len(list((HERE / 'fits').glob('*/metrics.json'))),
                      elapsed_fit_seconds=time.perf_counter()-start,
                      validation_macro_f1=validation_score['macro_f1'], observed_utc=utc())
        dump(HERE / 'status.json', status)
        if epoch == 0 or (epoch+1) % 10 == 0:
            print(json.dumps(status), flush=True)
    save_weights(out / 'last.pt', model, meta, 50, updates)
    payload = torch.load(out / 'best.pt', map_location='cpu', weights_only=True)
    model.load_state_dict(payload['model'])
    validation_logits = predict(model, vx, guard)
    training_logits = predict(model, x, guard)
    save_npz(out / 'validation_predictions.npz', id=validation['id'], y=validation['y'],
             logits=validation_logits.numpy())
    result = dict(**meta, completed=True, selected_epoch=payload['epoch'],
                  completed_updates=updates, examples_seen=50*len(y),
                  validation=score(validation['y'], validation_logits, 20),
                  training=score(train['y'], training_logits, 20),
                  elapsed_seconds=time.perf_counter()-start,
                  paused_seconds=guard.paused_seconds-pause_start,
                  best_sha256=digest(out / 'best.pt'), last_sha256=digest(out / 'last.pt'),
                  history_sha256=digest(out / 'history.json'))
    assert updates == 1600
    dump(out / 'metrics.json', result)
    print(json.dumps(dict(fit_completed=f'{variant}_s{seed}', seconds=result['elapsed_seconds'],
                         selected_epoch=result['selected_epoch'])), flush=True)


def evaluate_months(index, guard):
    for month in MONTHS:
        guard.check(force=True)
        data, provenance = load_source(COHORT, month)
        for seed in SEEDS:
            for variant in VARIANTS:
                guard.check(force=True)
                fit_dir = HERE / 'fits' / f'{variant}_s{seed}'
                fit_record = json.loads((fit_dir / 'metrics.json').read_text())
                assert digest(fit_dir / 'best.pt') == fit_record['best_sha256']
                payload = torch.load(fit_dir / 'best.pt', map_location='cpu', weights_only=True)
                model, _ = initial_model(seed, variant, index)
                model.load_state_dict(payload['model'], strict=True)
                model.to('mps').eval()
                pred, true_logp = [], []
                with torch.inference_mode():
                    for i in range(0, len(data['y']), 512):
                        guard.check()
                        x = torch.tensor(data['X'][i:i+512], dtype=torch.float32, device='mps')
                        logits = model(x).cpu()
                        assert torch.isfinite(logits).all()
                        pred.append(logits.argmax(1).numpy())
                        labels = torch.tensor(data['y'][i:i+512], dtype=torch.long)
                        true_logp.append(logits.log_softmax(1).gather(1, labels[:, None])[:, 0].numpy())
                pred = np.concatenate(pred)
                out = HERE / 'evaluation' / month / f'{variant}_s{seed}'
                out.mkdir(parents=True)
                save_npz(out / 'predictions.npz', id=data['id'], y=data['y'], pred=pred)
                result = dict(month=month, seed=seed, variant=variant, **provenance,
                              checkpoint_sha256=fit_record['best_sha256'],
                              selected_epoch=payload['epoch'], metrics=metrics(data['y'], pred, 20),
                              cross_entropy=float(-np.concatenate(true_logp).mean()))
                dump(out / 'metrics.json', result)
                dump(HERE / 'status.json', dict(state='evaluating', month=month, seed=seed,
                                                variant=variant, observed_utc=utc()))
                print(json.dumps(dict(evaluated=f'{variant}_s{seed}', month=month,
                                      uniform_macro_f1=result['metrics']['uniform_macro_f1'])), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    lock = (HERE / '.run.lock').open('a+')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    torch.set_num_threads(1)
    assert torch.backends.mps.is_available(), 'MPS required; no CPU training fallback'
    manifest = json.loads((SOURCE / 'input_hashes.json').read_text())
    for name in ['protocol.json', 'campaign.py', 'followup_models.py']:
        assert digest(SOURCE / name) == manifest[name], name
    original = json.loads((SOURCE / 'protocol.json').read_text())
    index = json.loads((SOURCE / 'initial_states/index.json').read_text())
    train = {s: source_data(f'{COHORT}_s{s}.npz', manifest) for s in SEEDS}
    validation = source_data(f'{COHORT}_validation.npz', manifest)
    for data in train.values():
        assert len(data['y']) == 4000
        assert np.array_equal(np.bincount(data['y']), np.full(20, 200))
        assert not len(np.intersect1d(data['id'], validation['id']))
    guard = ResourceGuard()
    guard.check(force=True)
    focused_checks(index, train[201])
    if args.check_only:
        print((HERE / 'focused_checks.json').read_text())
        return
    protocol = dict(created_utc=utc(), purpose='Matched leave-one-channel-out student CE retraining',
                    source_experiment=str(SOURCE), source_hashes={k:v for k,v in manifest.items()
                    if k in ['protocol.json', 'campaign.py', 'followup_models.py'] or
                    k.startswith('inputs/google_only20')},
                    runner_sha256=digest(__file__), classes=original['cohorts'][COHORT]['classes'],
                    seeds=SEEDS, variants=VARIANTS, training_month='202501', validation_month='202502',
                    evaluation_months=MONTHS, evaluation_selection=False,
                    schedule=fit_schedule(4000, original['variants']['baseline'], original['training']),
                    training={**original['training'], 'device':'mps'}, train_rows_per_seed=4000,
                    original_training_device='cuda', torch_version=str(torch.__version__),
                    host=platform.platform(), cpu_threads=1,
                    channel_order=['IPT','DIR','SIZE'],
                    ablation='Zero one normalized input channel during both training and evaluation; retain original packet occupancy mask',
                    limits=['Local MPS vs previous CUDA is not bitwise equivalent',
                            'Five fixed seeds, one Google20 cohort, 200/class January training only',
                            'April/May already inspected in previous experiments; not fresh blind tests',
                            'Fixed occupancy mask retains packet count when DIR is excluded',
                            'This is retrained baseline CE, not a Q1/hybrid/KD/teacher ablation'])
    if (HERE / 'protocol.json').exists():
        raise FileExistsError('Use a new directory rather than overwrite this experiment')
    dump(HERE / 'protocol.json', protocol)
    start = time.perf_counter()
    for seed in SEEDS:
        for variant in VARIANTS:
            fit(seed, variant, train[seed], validation, index, protocol, guard)
    evaluate_months(index, guard)
    files = {str(p.relative_to(HERE)): digest(p) for p in HERE.rglob('*') if p.is_file()
             and p.suffix in ['.json', '.npz', '.pt'] and p.name not in ['status.json', 'artifacts.json']}
    dump(HERE / 'artifacts.json', files)
    dump(HERE / 'status.json', dict(state='completed', completed_fits=20, evaluations=60,
                                  finished_utc=utc(), elapsed_seconds=time.perf_counter()-start,
                                  paused_seconds=guard.paused_seconds, cloud_cost_cu=0))
    print((HERE / 'status.json').read_text(), flush=True)


if __name__ == '__main__':
    main()
