"""CPU-only February screen of fixed, inference-time SIZE-embedding smoothing."""
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F
import generalization_lab as g


def smooth(weight, radius, blend=.25):
    assert weight.ndim == 2 and len(weight) > 1 and radius >= 0 and 0 <= blend <= 1
    if radius == 0:
        return weight.clone()
    # Preserve padding index zero; replicate only real-size endpoint embeddings.
    x = weight[1:].T.unsqueeze(0)
    average = F.avg_pool1d(F.pad(x, (radius, radius), mode='replicate'), 2 * radius + 1, stride=1)
    result = weight.clone()
    result[1:] = (1 - blend) * weight[1:] + blend * average[0].T
    return result


def self_check():
    weight = torch.tensor([[99.], [1.], [4.], [10.]])
    assert torch.equal(smooth(weight, 0), weight)
    expected = torch.tensor([[99.], [2.], [5.], [8.]])
    assert torch.equal(smooth(weight, 1, 1), expected)
    assert torch.equal(weight, torch.tensor([[99.], [1.], [4.], [10.]]))


def main():
    root = Path(__file__).resolve().parent
    work = root / 'expanded_results'
    output = root / 'input_smoothing_probe'
    output.mkdir(exist_ok=True)
    assert not (output / 'summary.json').exists(), 'Completed probe already exists'
    torch.set_num_threads(2)
    model, config, record = g.load_run(work, 'runs/seed42_n200/Transfer_P_domain_public')
    source = root / 'data/validation.npz'
    digest = g.runner.legacy.digest
    assert digest(source) == json.loads((work / 'data_manifest.json').read_text())['artifacts']['validation.npz']
    with np.load(source, allow_pickle=False) as z:
        raw, labels, ids = z['X'], z['y'], z['id']
    assert len(np.unique(ids)) == len(labels) == 4000
    assert np.array_equal(np.bincount(labels), np.full(20, 200))
    radii, variants = [0, 2, 8, 32], ['baseline', 'size0.95', 'size1.05']
    plan = dict(checkpoint_sha256=record['checkpoint_sha256'], validation_sha256=digest(source),
                source_sha256={Path(p).name: digest(p) for p in [__file__, g.__file__,
                    g.runner.__file__, g.teacher_lab.__file__, g.runner.legacy.__file__]},
                radii=radii, blend=.25, variants=variants, device='cpu', torch_version=torch.__version__,
                rows=len(labels), seed=42, batch=256, no_training=True,
                interpretation='Exploratory February screen; no March/April/May evaluation. Same saved model and rows for every condition; no independent holdout or multi-seed claim.')
    g.runner.atomic_json(output / 'plan.json', plan)
    embedding = model.backbone.packet_size_nn_embedding
    original = embedding.weight.detach().clone()
    initial_state = {name: value.clone() for name, value in model.state_dict().items()}
    rows, predictions = [], dict(id=ids, y=labels)
    try:
        for radius in radii:
            changed = smooth(original, radius)
            with torch.no_grad():
                embedding.weight.copy_(changed)
            assert torch.equal(embedding.weight[0], original[0])
            for variant in variants:
                started = time.perf_counter()
                logits = g.scores(model, raw, config, 'cpu', variant=variant, batch=256)
                pred = logits.argmax(1).numpy()
                row = dict(radius=radius, variant=variant, metrics=g.runner.metrics(labels, pred),
                           seconds=time.perf_counter() - started,
                           embedding_sha256=hashlib.sha256(changed.numpy().tobytes()).hexdigest())
                rows.append(row)
                predictions[f'r{radius}_{variant}'] = pred
                print(json.dumps({k: row[k] for k in ['radius', 'variant', 'seconds']} | {'f1': row['metrics']['macro_f1']}), flush=True)
                g.runner.atomic_json(output / 'progress.json', dict(status='running', completed=len(rows), expected=12))
    finally:
        with torch.no_grad():
            embedding.weight.copy_(original)
        assert all(torch.equal(v, initial_state[k]) for k, v in model.state_dict().items())
    np.savez_compressed(output / 'predictions.npz', **predictions)
    g.runner.atomic_json(output / 'summary.json', dict(status='stage_complete', plan=plan, rows=rows,
        source_validation_f1=record['val']['macro_f1'], source_checkpoint_unchanged=True,
        predictions_sha256=digest(output / 'predictions.npz')))
    g.runner.atomic_json(output / 'progress.json', dict(status='stage_complete', completed=12, expected=12))


if __name__ == '__main__':
    self_check()
    if '--self-check' not in sys.argv:
        main()
