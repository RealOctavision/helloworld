"""Small CPU wiring check; this does not establish model quality."""
import json
from pathlib import Path
import tempfile

import numpy as np
import torch

import generalization_lab as lab
import student_lab


def raw_data(count):
    x = np.zeros((count, 3, 30), dtype=np.int32)
    x[:, 0, 1:12] = np.arange(1, 12) * 10
    x[:, 1, :12] = np.tile([1, -1], 6)
    x[:, 2, :12] = np.arange(12) + 40
    return x


def main():
    torch.set_num_threads(1)
    lab.runner.legacy.CLASSES = ['a', 'b']
    raw = raw_data(64)
    for variant in lab.VARIANTS:
        one = lab.perturb(raw, variant, np.random.default_rng(42))
        generator = np.random.default_rng(42)
        chunks = np.concatenate([lab.perturb(part, variant, generator) for part in np.array_split(raw, 4)])
        np.testing.assert_array_equal(one, chunks)
        assert np.isfinite(one).all() and np.array_equal(one[:, :, 12:], np.zeros_like(one[:, :, 12:]))
        if variant != 'loss10':
            assert np.isin(one[:, 1], [-1, 0, 1]).all()
    lost = lab.perturb(raw, 'loss10', np.random.default_rng(42))
    assert np.sum(lost[:, 1] != 0) < np.sum(raw[:, 1] != 0)
    for row in lost:
        valid = row[1] != 0
        assert valid[0] and np.array_equal(valid, np.arange(30) < valid.sum())
        source_positions = row[2, valid].astype(int) - 40
        np.testing.assert_allclose(np.cumsum(row[0, valid]), np.cumsum(raw[0, 0])[source_positions])
    skewed = lab.known_metrics(np.array([0] * 9 + [1]), np.zeros(10, dtype=int))
    assert skewed['natural']['accuracy'] == .9 and skewed['balanced']['accuracy'] == .5
    logits = torch.tensor([[9., 0.], [9., 0.], [0., 9.], [0., 9.]])
    temperature, calibration = lab.temperature_fit(logits, np.array([0, 1, 1, 1]))
    assert temperature > 1 and calibration['after_nll'] < calibration['before_nll']
    rejected = lab.rejection_curve([0, 1, -1], [0, 0, 0], [.95, .6, .8], [.7, .9])
    assert rejected[0]['unknown_false_accept'] == 1 and rejected[1]['unknown_false_accept'] == 0
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        manifest = dict(classes=['a', 'b'], codes=[10, 20], artifacts={})
        (work / 'data_manifest.json').write_text(json.dumps(manifest))
        for name, ids in [('validation', np.arange(8) + 10), ('train_seed42', np.arange(8) + 20)]:
            np.savez_compressed(work / f'{name}.npz', X=raw_data(8), y=np.tile([0, 1], 4), id=ids)
        np.savez_compressed(work / 'reference.npz', X=raw_data(6), y=np.array([0, 1, 0, 1, -1, -1]), id=np.arange(6) + 100)
        config = student_lab.settings(dict(name='check', model='M3', seed=42, budget=4, architecture='small'))
        out = work / 'runs/seed42_n4/check'
        out.mkdir(parents=True)
        model = student_lab.make_model(config).eval()
        torch.save(model.state_dict(), out / 'best.pt')
        (out / 'config.json').write_text(json.dumps(config))
        (out / 'metrics.json').write_text(json.dumps(dict(status='complete', config=config,
                                        checkpoint_sha256=lab.runner.legacy.digest(out / 'best.pt'))))
        clone, _, _ = lab.load_run(work, out)
        torch.testing.assert_close(model(torch.from_numpy(lab.runner.clip(raw))), clone(torch.from_numpy(lab.runner.clip(raw))))
        results = lab.evaluate(work, out, 'reference.npz', 'cpu', ['baseline', 'prefix10', 'loss10'], batch=3)
        assert results['baseline']['unknown_rows'] == 2 and results['baseline']['known_rows'] == 4
        assert (out / 'generalization/reference/summary.json').exists()
        assert results == lab.evaluate(work, out, 'reference.npz', 'cpu', ['baseline', 'prefix10', 'loss10'], batch=3)
        benchmark = lab.benchmark_fresh(work, out)
        assert benchmark['threads'] == 1 and benchmark['batch'] == 1
        assert benchmark['inference']['p95_ms'] >= benchmark['inference']['p50_ms'] > 0
        assert benchmark['preprocessing']['p50_ms'] > 0
        bad_y = np.array([0, 1, 0, 1, -1, -1])
        np.savez_compressed(work / 'overlap.npz', X=raw_data(6), y=bad_y, id=np.arange(6) + 10)
        try:
            lab.evaluate(work, out, 'overlap.npz', 'cpu', ['baseline'])
        except ValueError as error:
            assert 'overlap' in str(error)
        else:
            raise AssertionError('Source-ID overlap was accepted')
    print('PASS: fixed perturbations, loss timing/mask, weighted metrics, validation-only calibration, '
          'unknown rejection, strict checkpoint evaluation, fresh CPU benchmark, source-ID separation')


if __name__ == '__main__':
    main()
