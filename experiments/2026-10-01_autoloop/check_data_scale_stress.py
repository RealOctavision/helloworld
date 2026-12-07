"""Compare two saved deployment candidates on February SIZE stress, on CPU."""
import json
from pathlib import Path
import time
import numpy as np
import torch
import generalization_lab as g


def main():
    root = Path(__file__).resolve().parent
    out = root / 'data_scale_stress'
    out.mkdir(exist_ok=True)
    assert not (out / 'summary.json').exists(), 'Completed screen already exists'
    torch.set_num_threads(2)
    source = root / 'data/validation.npz'
    digest = g.runner.legacy.digest
    with np.load(source, allow_pickle=False) as data:
        raw, labels, ids = data['X'], data['y'], data['id']
    assert len(np.unique(ids)) == len(labels) == 4000
    assert np.array_equal(np.bincount(labels), [200] * 20)
    candidates = [('refined200', 'teacher_results', 'runs/seed42_n200/T_refined_bn1_cosine_lr0.001'),
                  ('refined5000', 'expanded_results', 'runs/seed42_n5000/Scale_T_refined_bn1_cosine_lr0.001')]
    variants = ['baseline', 'size0.95', 'size1.05']
    plan = dict(candidates=candidates, variants=variants, rows=4000, device='cpu',
                torch_version=torch.__version__, batch=256, validation_sha256=digest(source),
                source_sha256={Path(p).name: digest(p) for p in [__file__, g.__file__,
                    g.runner.__file__, g.teacher_lab.__file__, g.runner.legacy.__file__]},
                interpretation='February exploratory stress of saved seed42 candidates. Training batch differs (128 versus256), so this is a candidate comparison, not isolated causal evidence for label count. Synthetic SIZE shifts do not represent measured deployment conditions.')
    g.runner.atomic_json(out / 'plan.json', plan)
    rows, predictions = [], dict(id=ids, y=labels)
    classes = None
    for label, relative_work, directory in candidates:
        work = root / relative_work
        manifest = json.loads((work / 'data_manifest.json').read_text())
        if classes is not None:
            assert manifest['classes'] == classes
        classes = manifest['classes']
        model, config, record = g.load_run(work, directory)
        assert record['source_hashes']['validation'] == digest(source)
        for variant in variants:
            started = time.perf_counter()
            pred = g.scores(model, raw, config, 'cpu', variant=variant, batch=256).argmax(1).numpy()
            result = dict(candidate=label, variant=variant, metrics=g.runner.metrics(labels, pred),
                          seconds=time.perf_counter()-started, config=config,
                          checkpoint_sha256=record['checkpoint_sha256'], saved_validation_f1=record['val']['macro_f1'])
            rows.append(result)
            predictions[label + '_' + variant] = pred
            print(json.dumps(dict(candidate=label, variant=variant, f1=result['metrics']['macro_f1'])), flush=True)
        assert digest(work / directory / 'best.pt') == record['checkpoint_sha256']
    np.savez_compressed(out / 'predictions.npz', **predictions)
    g.runner.atomic_json(out / 'summary.json', dict(status='stage_complete', plan=plan, rows=rows,
        predictions_sha256=digest(out / 'predictions.npz'), original_checkpoints_unchanged=True))


if __name__ == '__main__':
    main()
