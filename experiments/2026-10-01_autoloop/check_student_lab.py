"""Actual tiny CPU train/reload; synthetic data checks wiring, not accuracy."""
import csv
import json
from pathlib import Path
import tempfile

import numpy as np
import torch
from torch.nn import functional as F

import student_lab as lab


def main():
    torch.set_num_threads(1)
    lab.legacy.CLASSES = ['a', 'b']
    lab.legacy.CHECKPOINT = Path(__file__).resolve().parents[2] / 'research/2026-09-22_plan_support/models/30pktTCNET_256_CESNET_QUIC22_Week46_Domains.pth'
    rng = np.random.default_rng(7)
    raw = np.zeros((8, 3, 30), dtype=np.int32)
    for index in range(8):
        count = 12 + index
        raw[index, 0, :count] = rng.integers(0, 2000, count)
        raw[index, 1, :count] = rng.choice([-1, 1], count)
        raw[index, 2, :count] = rng.integers(40, 1501, count)
    x = torch.from_numpy(lab.runner.clip(raw))
    base = dict(name='check', seed=7, budget=4, max_epochs=2, patience=0, batch=3, device='cpu')
    for architecture in ['small', 'width2', 'depthwise']:
        direct = lab.make_model(dict(base, architecture=architecture))
        distilled = lab.make_model(dict(base, architecture=architecture, model='M5'))
        assert lab.parameter_digest(direct) == lab.parameter_digest(distilled)
        scores = direct(x)
        assert scores.shape == (8, 2) and torch.isfinite(scores).all()
        loss = lab.legacy.loss_fn(scores, torch.arange(8) % 2, distilled(x).detach())
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in direct.parameters())
    short = lab.make_model(dict(base, packets=10, drop=1))
    noisy = x.clone()
    noisy[:, :, 10:] = 1234.
    torch.testing.assert_close(short(x), short(noisy), rtol=0, atol=0)
    noisy = x.clone()
    noisy[:, 1] *= -1
    torch.testing.assert_close(short(x), short(noisy), rtol=0, atol=0)
    padded = lab.make_model(base)
    noisy = x.clone()
    invalid = x[:, 1] == 0
    noisy[:, 0][invalid] = -999.
    noisy[:, 2][invalid] = 999999.
    torch.testing.assert_close(padded(x), padded(noisy), rtol=0, atol=0)
    torch.testing.assert_close(short(torch.zeros_like(x)), short.head.bias.expand(8, -1), rtol=0, atol=0)
    with tempfile.TemporaryDirectory(prefix='quic-student-check-') as directory:
        work = Path(directory)
        lab.runner.atomic_json(work / 'data_manifest.json', dict(classes=lab.legacy.CLASSES))
        for name, offset in [('train_seed7.npz', 0), ('validation.npz', 100)]:
            np.savez_compressed(work / name, X=raw, y=np.arange(8, dtype=np.int64) % 2,
                                id=np.arange(8) + offset, date=np.full(8, '20250101' if offset == 0 else '20250201'))
        teacher_config = lab.teacher_lab.settings(dict(name='teacher_check', seed=7, tap='pooled', bn_freeze=True))
        teacher = lab.teacher_lab.make_model(teacher_config, pretrained=True).eval().requires_grad_(False)
        before = {name: value.clone() for name, value in teacher.state_dict().items()}
        targets, features = lab.teacher_targets(teacher, x, batch=3, features=True)
        assert targets.shape == (8, 2) and features.shape == (8, 448)
        assert not targets.requires_grad and not features.requires_grad
        for name, value in teacher.state_dict().items():
            torch.testing.assert_close(value, before[name], rtol=0, atol=0)
        path = work / 'teacher/best.pt'
        path.parent.mkdir()
        torch.save(teacher.state_dict(), path)
        digest = lab.legacy.digest(path)
        lab.runner.atomic_json(path.parent / 'metrics.json', dict(status='complete', config=teacher_config, checkpoint_sha256=digest))
        common = dict(base, architecture='width2', teacher_path='teacher/best.pt',
                      teacher_config=teacher_config, teacher_sha256=digest)
        loaded, loaded_sha = lab.load_teacher(work, common)
        assert loaded_sha == digest and all(not parameter.requires_grad for parameter in loaded.parameters())
        torch.testing.assert_close(loaded(x), targets, rtol=1e-4, atol=1e-5)
        records = []
        for name, model, feature_weight in [('direct', 'M3', 0.), ('kd', 'M5', 0.), ('feature_kd', 'M5', 1.)]:
            config = dict(common, name=name, model=model, feature_weight=feature_weight)
            record = lab.train_one(work, config)
            assert record['status'] == 'complete' and record['epochs_run'] == 2
            assert record == lab.train_one(work, config)
            out = lab.runner.output_dir(work, config)
            restored = lab.make_model(record['config'])
            restored.load_state_dict(torch.load(out / 'best.pt', weights_only=True), strict=True)
            with np.load(out / 'validation_predictions.npz', allow_pickle=False) as archive:
                assert np.array_equal(lab.runner.logits(restored, x).argmax(1).numpy(), archive['pred'])
            rows = list(csv.DictReader((out / 'history.csv').open()))
            assert len(rows) == 2 and all(np.isfinite(float(row['train_objective'])) for row in rows)
            if feature_weight:
                assert all(float(row['feature_mse']) > 0 for row in rows)
            records.append(record)
        assert len({record['initial_main_sha256'] for record in records}) == 1
        assert records[0]['initial_sha256'] == records[1]['initial_sha256']
        assert lab.legacy.digest(path) == digest, 'Teacher checkpoint changed during student training'
        for changed in [dict(config, lr=.002), dict(config, teacher_sha256='0' * 64)]:
            try:
                lab.train_one(work, changed)
            except ValueError:
                pass
            else:
                raise AssertionError('Changed configuration reused a completed run')
        training_path = work / 'train_seed7.npz'
        original = training_path.read_bytes()
        training_path.write_bytes(original + b'changed source')
        try:
            lab.train_one(work, config)
        except ValueError:
            pass
        else:
            raise AssertionError('Changed training source reused a completed run')
        training_path.write_bytes(original)
        checkpoint = lab.runner.output_dir(work, config) / 'best.pt'
        checkpoint.write_bytes(checkpoint.read_bytes() + b'changed checkpoint')
        try:
            lab.train_one(work, config)
        except ValueError:
            pass
        else:
            raise AssertionError('Changed student checkpoint reused a completed run')
    print(json.dumps(dict(status='passed', architectures=3, actual_training_runs=3,
        checks=['paired initialization', 'finite KD gradients', 'packet/channel/padding masks',
                'frozen teacher parameters and buffers', 'strict teacher/student reload',
                'normalized representation loss', 'config/data/checkpoint resume identity'])))


if __name__ == '__main__':
    main()
