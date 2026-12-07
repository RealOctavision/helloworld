"""Focused CPU checks of migration admission and state preservation."""
import copy
import json
from pathlib import Path
import shutil
import tempfile

import torch

from migrate_mps import migrate, plan_migration, sha, write_json


def equal(a, b):
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and torch.equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(equal(x, y) for x, y in zip(a, b))
    return a == b


def fixture(root):
    source, destination = root / 'source', root / 'destination'
    (source / 'data').mkdir(parents=True)
    for name in ['run_experiment.py', 'model.py', 'public.pth', 'data/train.npz']:
        (source / name).write_bytes(name.encode())
    write_json(source / 'data/data_manifest.json', {'artifacts': {'train.npz': sha(source / 'data/train.npz')}})
    identity = dict(data_manifest_sha256=sha(source / 'data/data_manifest.json'),
                    source_sha256={n: sha(source / n) for n in ['run_experiment.py', 'model.py']},
                    versions={'torch': 'old'}, execution={'device': 'cuda', 'gpu': 'A100'},
                    data_sha256={'train.npz': sha(source / 'data/train.npz')})
    for stage in ['complete', 'incomplete']:
        folder = source / 'results' / stage
        folder.mkdir(parents=True)
        binding = dict(identity=identity, config={'name': stage, 'seed': 42, 'batch': 512},
                       classes=['x'], initial_parameter_sha256='initial')
        write_json(folder / 'config.json', binding)
        saved = dict(binding=binding, model={'w': torch.tensor([1., 2.])},
                     optimizer={'state': {0: {'exp_avg': torch.tensor([.2])}}},
                     scheduler={'last_epoch': 13}, epoch=13, history=[{'epoch': 13}],
                     shuffle_rng=torch.tensor([1, 2], dtype=torch.uint8),
                     torch_rng=torch.tensor([3, 4], dtype=torch.uint8),
                     cuda_rng=[torch.tensor([5, 6], dtype=torch.uint8)], training_seconds=12.3)
        torch.save(saved, folder / 'last.pt')
        torch.save(saved['model'], folder / 'best.pt')
        write_json(folder / 'history.json', saved['history'])
        if stage == 'complete':
            (folder / 'validation_predictions.npz').write_bytes(b'predictions')
            write_json(folder / 'metrics.json', dict(binding, status='complete', epochs_completed=13,
                       checkpoint_sha256=sha(folder / 'best.pt'),
                       artifact_sha256={n: sha(folder / n) for n in ['last.pt', 'best.pt', 'validation_predictions.npz']}))
    shutil.copytree(source, destination)
    (destination / 'model.py').write_bytes(b'new MPS code')
    current = {k: copy.deepcopy(v) for k, v in identity.items() if k != 'data_sha256'}
    current['source_sha256']['model.py'] = sha(destination / 'model.py')
    current['versions'] = {'torch': 'new'}
    current['execution'] = {'device': 'mps', 'gpu': 'Apple'}
    return source, destination, current


def rejected(call):
    try:
        call()
    except ValueError:
        return
    raise AssertionError('Expected migration rejection')


def main():
    rng = torch.tensor([7, 8], dtype=torch.uint8)
    with tempfile.TemporaryDirectory() as temporary:
        source, destination, identity = fixture(Path(temporary))
        config = destination / 'results/incomplete/config.json'
        original = config.read_bytes()
        altered = json.loads(original)
        altered['config']['batch'] = 256
        write_json(config, altered)
        rejected(lambda: plan_migration(source, destination, identity, rng))
        config.write_bytes(original)
        data = destination / 'data/train.npz'
        original = data.read_bytes()
        data.write_bytes(b'changed')
        rejected(lambda: plan_migration(source, destination, identity, rng))
        data.write_bytes(original)
        source_model = source / 'model.py'
        original = source_model.read_bytes()
        source_model.write_bytes(b'unbound original source')
        rejected(lambda: plan_migration(source, destination, identity, rng))
        source_model.write_bytes(original)
        artifact = Path('results/complete/validation_predictions.npz')
        original = (source / artifact).read_bytes()
        for folder in [source, destination]:
            (folder / artifact).write_bytes(b'corrupted identically in both copies')
        rejected(lambda: plan_migration(source, destination, identity, rng))
        for folder in [source, destination]:
            (folder / artifact).write_bytes(original)
        audit_path = migrate(source, destination, identity, rng)
        saved = torch.load(source / 'results/incomplete/last.pt', weights_only=True)
        updated = torch.load(destination / 'results/incomplete/last.pt', weights_only=True)
        assert equal(updated.pop('mps_rng'), rng)
        updated['binding'] = saved['binding']
        assert equal(updated, saved), 'Checkpoint state changed beyond identity and MPS RNG'
        for path in (source / 'results/complete').iterdir():
            if path.name != 'config.json':
                assert sha(path) == sha(destination / path.relative_to(source))
        audit = json.loads(audit_path.read_text())
        assert audit['status'] == 'complete'
        assert len(audit['files']) >= 10
        rejected(lambda: migrate(source, destination, identity, rng))
    print('PASS: changed data/config/source/artifacts rejected; checkpoint state and completed artifacts preserved; repeat refused')


if __name__ == '__main__':
    main()
