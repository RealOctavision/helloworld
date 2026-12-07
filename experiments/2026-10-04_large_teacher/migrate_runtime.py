"""Explicit CUDA GPU-only checkpoint migration; leaves training source unchanged.

Run only on a stopped, backed-up experiment in its destination runtime. Completed
model artifacts and their original metrics retain their historical provenance.
This does not promise bit-identical continuation across GPU architectures.
"""
import argparse
import copy
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import shutil
import uuid

import torch


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def current_identity(root):
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise ValueError('Migration requires exactly one visible CUDA GPU')
    return dict(
        data_manifest_sha256=sha(root / 'data/data_manifest.json'),
        source_sha256={name: sha(root / name) for name in ['run_experiment.py', 'model.py']},
        versions={name: str(importlib.metadata.version(name))
                  for name in ['torch', 'cesnet-models', 'numpy', 'scikit-learn']},
        execution=dict(device='cuda', cuda=torch.version.cuda,
                       gpu=torch.cuda.get_device_name(0), deterministic_algorithms=True,
                       tf32=False, arithmetic='FP32 with FP64 GeM'))


def plan_migration(root, old_gpu, current):
    """Validate everything before producing any writes. Current is injectable for checks."""
    if current['execution']['gpu'] == old_gpu:
        raise ValueError('Source and destination GPU names are identical; no migration needed')
    data_dir, results = root / 'data', root / 'results'
    manifest = read_json(data_dir / 'data_manifest.json')
    for name, expected in manifest.get('artifacts', {}).items():
        if sha(data_dir / name) != expected:
            raise ValueError(f'Data differs from its manifest: {name}')

    def migrated_identity(identity, historical=False):
        original = copy.deepcopy(identity)
        if not historical and original['execution']['gpu'] != old_gpu:
            raise ValueError(f'Unexpected source GPU: {original["execution"]["gpu"]}')
        original['execution']['gpu'] = current['execution']['gpu']
        for key, value in current.items():
            if original.get(key) != value:
                raise ValueError(f'Non-GPU runtime/source change rejected: {key}')
        for name, expected in original.get('data_sha256', {}).items():
            if sha(data_dir / name) != expected:
                raise ValueError(f'Stage data changed: {name}')
        if 'training_sha256' in original:
            candidates = list(data_dir.glob('train_seed*.npz'))
            if not any(sha(path) == original['training_sha256'] for path in candidates):
                raise ValueError('Teacher-target training data changed')
        return original

    updates, stages = [], []
    configs = sorted(results.glob('*/config.json'))
    if not configs:
        raise ValueError('No stage checkpoints/configuration found; restart with original trainer')
    for config_path in configs:
        folder = config_path.parent
        binding = read_json(config_path)
        new_binding = copy.deepcopy(binding)
        new_binding['identity'] = migrated_identity(binding['identity'])
        last = folder / 'last.pt'
        metrics_path = folder / 'metrics.json'
        record = read_json(metrics_path) if metrics_path.exists() else None
        complete = record is not None and record.get('status') == 'complete'
        if complete:
            for name, expected in record['artifact_sha256'].items():
                if sha(folder / name) != expected:
                    raise ValueError(f'Completed artifact changed: {folder / name}')
            for key in ['config', 'classes', 'initial_parameter_sha256']:
                if record[key] != binding[key]:
                    raise ValueError(f'Completed metrics/config mismatch: {folder}, {key}')
            migrated_identity(record['identity'], historical=True)
            # Preserve original metrics, best.pt, last.pt, and their hashes exactly.
            epoch = record['epochs_completed']
        elif last.exists():
            checkpoint = torch.load(last, weights_only=True, map_location='cpu')
            if checkpoint['binding'] != binding:
                raise ValueError(f'Checkpoint/config mismatch: {last}')
            if len(checkpoint['cuda_rng']) != 1:
                raise ValueError('Checkpoint must contain exactly one CUDA RNG state')
            epoch = checkpoint['epoch']
            checkpoint['binding'] = new_binding
            updates.append((last, 'torch', checkpoint))
        else:
            epoch = 0
        updates.append((config_path, 'json', new_binding))
        stages.append(dict(stage=folder.name, complete=complete, saved_epoch=epoch,
                           next_epoch=None if complete else epoch + 1,
                           best_sha256=sha(folder / 'best.pt') if (folder / 'best.pt').exists() else None))
    for path in sorted(results.glob('targets_*/targets.json')):
        cache = read_json(path)
        if sha(path.parent / 'train_logits.npy') != cache['logits_sha256']:
            raise ValueError(f'Teacher logits changed: {path.parent}')
        cache['binding']['identity'] = migrated_identity(cache['binding']['identity'])
        updates.append((path, 'json', cache))
    return updates, stages


def migrate(root, old_gpu, current):
    root = Path(root).resolve()
    for path in (root / 'runtime_migrations').glob('*/audit.json'):
        if read_json(path)['status'] != 'complete':
            raise ValueError(f'Incomplete prior migration requires restoration: {path}')
    updates, stages = plan_migration(root, old_gpu, current)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '_' + uuid.uuid4().hex[:8]
    folder = root / 'runtime_migrations' / stamp
    folder.mkdir(parents=True)
    audit = dict(status='prepared', timestamp_utc=stamp, from_gpu=old_gpu,
                 destination_identity=current, stages=stages, files=[],
                 migration_script_sha256=sha(Path(__file__)),
                 note='Only GPU identity admission changed. Completed artifacts retain their original identity. '
                      'Checkpoint optimizer/scheduler/RNG state is preserved. Cross-GPU bit equality is not claimed. '
                      'Cumulative training_seconds spans the recorded GPUs; use epoch boundary for timing analysis.')
    prepared = []
    for original, kind, value in updates:
        relative = original.relative_to(root)
        backup, staged = folder / 'original' / relative, folder / 'updated' / relative
        backup.parent.mkdir(parents=True, exist_ok=True)
        staged.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(original, backup)
        if kind == 'torch':
            torch.save(value, staged)
        else:
            write_json(staged, value)
        audit['files'].append(dict(path=str(relative), original_sha256=sha(backup), updated_sha256=sha(staged)))
        prepared.append((original, staged))
    write_json(folder / 'audit.json', audit)
    for original, staged in prepared:
        staged.replace(original)
    audit['status'] = 'complete'
    write_json(folder / 'audit.json', audit)
    return folder / 'audit.json'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--from-gpu', required=True, help='Exact source GPU name recorded in config.json')
    args = parser.parse_args()
    root = args.root.resolve()
    print(migrate(root, args.from_gpu, current_identity(root)))


if __name__ == '__main__':
    main()
