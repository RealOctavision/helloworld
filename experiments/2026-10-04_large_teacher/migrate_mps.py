"""Explicit CUDA to MPS admission for an intact copied experiment.

Original artifacts stay untouched. MPS resumes optimizer/scheduler and CPU/shuffle
RNG state, but starts a new MPS RNG stream: CUDA-equivalent continuation is not claimed.
"""
import copy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil

import torch


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def inventory(root):
    paths = [root / name for name in ['run_experiment.py', 'model.py', 'public.pth']]
    paths += [p for folder in ['data', 'results'] for p in (root / folder).rglob('*') if p.is_file()]
    return {str(path.relative_to(root)): sha(path) for path in sorted(paths)}


def plan_migration(source_root, destination_root, current_identity, mps_rng):
    """Validate immutable inputs and prepare binding changes without writes."""
    source, destination = Path(source_root).resolve(), Path(destination_root).resolve()
    if source == destination or source in destination.parents or destination in source.parents:
        raise ValueError('Source and destination must be separate, non-nested folders')
    if (destination / 'mps_migration').exists():
        raise ValueError('Prior MPS migration exists; do not migrate a running/resumed copy again')
    required = {'data_manifest_sha256', 'source_sha256', 'versions', 'execution'}
    if set(current_identity) != required or current_identity['execution']['device'] != 'mps':
        raise ValueError('Expected complete current MPS trainer identity')
    if not isinstance(mps_rng, torch.Tensor) or mps_rng.dtype != torch.uint8 or mps_rng.ndim != 1 or mps_rng.device.type != 'cpu':
        raise ValueError('Supply CPU uint8 MPS RNG state initialized with the experiment seed')
    original_hashes, destination_hashes = inventory(source), inventory(destination)
    if original_hashes.keys() != destination_hashes.keys():
        raise ValueError('Source/destination data and result file sets differ')
    for name, original_hash in original_hashes.items():
        if name not in ['run_experiment.py', 'model.py'] and destination_hashes[name] != original_hash:
            raise ValueError(f'Destination must start as an intact copy: {name}')
    if current_identity['source_sha256'] != {name: destination_hashes[name] for name in ['run_experiment.py', 'model.py']}:
        raise ValueError('Current source identity does not match destination code')
    manifest_sha = original_hashes['data/data_manifest.json']
    if current_identity['data_manifest_sha256'] != manifest_sha:
        raise ValueError('Data manifest changed')
    for name, expected in read_json(source / 'data/data_manifest.json')['artifacts'].items():
        if original_hashes.get('data/' + name) != expected:
            raise ValueError(f'Source data differs from manifest: {name}')

    def migrated(identity):
        if identity['execution']['device'] != 'cuda':
            raise ValueError('Expected original CUDA checkpoint identity')
        if identity['source_sha256'] != {n: original_hashes[n] for n in ['run_experiment.py', 'model.py']}:
            raise ValueError('Original trainer source does not match checkpoint binding')
        if identity['data_manifest_sha256'] != manifest_sha:
            raise ValueError('Original manifest does not match checkpoint binding')
        for name, expected in identity.get('data_sha256', {}).items():
            if original_hashes.get('data/' + name) != expected:
                raise ValueError(f'Stage data changed: {name}')
        if 'training_sha256' in identity and identity['training_sha256'] not in original_hashes.values():
            raise ValueError('Teacher target training data changed')
        new = copy.deepcopy(identity)
        for key in ['source_sha256', 'versions', 'execution']:
            new[key] = copy.deepcopy(current_identity[key])
        return new

    updates, stages = [], []
    configs = sorted((source / 'results').glob('*/config.json'))
    if not configs:
        raise ValueError('No stage configurations found')
    for path in configs:
        binding = read_json(path)
        new_binding = copy.deepcopy(binding)
        new_binding['identity'] = migrated(binding['identity'])
        folder = path.parent
        last = folder / 'last.pt'
        saved = torch.load(last, weights_only=True, map_location='cpu')
        if saved['binding'] != binding:
            raise ValueError(f'Checkpoint/config mismatch: {last}')
        if read_json(folder / 'history.json') != saved['history']:
            raise ValueError(f'Checkpoint/history mismatch: {folder}')
        record = read_json(folder / 'metrics.json') if (folder / 'metrics.json').exists() else None
        complete = record is not None and record.get('status') == 'complete'
        if complete:
            for key in ['identity', 'config', 'classes', 'initial_parameter_sha256']:
                if record[key] != binding[key]:
                    raise ValueError(f'Completed metrics/config mismatch: {folder}, {key}')
            if not {'best.pt', 'last.pt', 'validation_predictions.npz'} <= record['artifact_sha256'].keys():
                raise ValueError(f'Incomplete artifact hashes: {folder}')
            for name, expected in record['artifact_sha256'].items():
                if original_hashes.get(str((folder / name).relative_to(source))) != expected:
                    raise ValueError(f'Completed artifact changed: {folder / name}')
            if record['checkpoint_sha256'] != sha(folder / 'best.pt'):
                raise ValueError(f'Best checkpoint hash mismatch: {folder}')
        else:
            if len(saved['cuda_rng']) != 1 or 'mps_rng' in saved:
                raise ValueError('Expected original single-CUDA RNG state')
            saved['binding'] = new_binding
            saved['mps_rng'] = mps_rng.clone()
            updates.append((last.relative_to(source), 'torch', saved))
        updates.append((path.relative_to(source), 'json', new_binding))
        stages.append(dict(stage=folder.name, complete=complete, saved_epoch=saved['epoch'],
                           next_epoch=None if complete else saved['epoch'] + 1,
                           mps_seed=None if complete else binding['config']['seed']))
    for path in sorted((source / 'results').glob('targets_*/targets.json')):
        cache = read_json(path)
        if sha(path.parent / 'train_logits.npy') != cache['logits_sha256']:
            raise ValueError(f'Teacher logits changed: {path.parent}')
        cache['binding']['identity'] = migrated(cache['binding']['identity'])
        updates.append((path.relative_to(source), 'json', cache))
    return updates, stages, original_hashes, destination_hashes


def migrate(source_root, destination_root, current_identity, mps_rng):
    source, destination = Path(source_root).resolve(), Path(destination_root).resolve()
    updates, stages, originals, before = plan_migration(source, destination, current_identity, mps_rng)
    folder = destination / 'mps_migration'
    folder.mkdir()
    audit = dict(status='prepared', timestamp_utc=datetime.now(timezone.utc).isoformat(),
                 source_root=str(source), destination_root=str(destination),
                 destination_identity=current_identity, stages=stages,
                 migration_script_sha256=sha(__file__),
                 note='Only source/version/execution identity changes, plus fresh supplied MPS RNG. '
                      'CUDA RNG is retained as provenance, not converted. CPU/shuffle RNG, model, optimizer, '
                      'scheduler, history, timing and epoch state are preserved. CUDA/MPS bit equality '
                      'is not claimed. Completed metrics and checkpoint artifacts remain byte-exact.', files=[])
    prepared = []
    for relative, kind, value in updates:
        backup, staged = folder / 'original' / relative, folder / 'updated' / relative
        backup.parent.mkdir(parents=True, exist_ok=True)
        staged.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(destination / relative, backup)
        torch.save(value, staged) if kind == 'torch' else write_json(staged, value)
        prepared.append((relative, staged))
    after = dict(before)
    for relative, staged in prepared:
        after[str(relative)] = sha(staged)
    for name in originals:
        backup = folder / 'original' / name
        audit['files'].append(dict(path=name, source_path=str(source / name), source_sha256=originals[name],
                                  destination_before_sha256=before[name], destination_after_sha256=after[name],
                                  backup_path=str(backup) if backup.exists() else None))
    write_json(folder / 'audit.json', audit)
    for relative, staged in prepared:
        staged.replace(destination / relative)
    audit['status'] = 'complete'
    write_json(folder / 'audit.json', audit)
    return folder / 'audit.json'
