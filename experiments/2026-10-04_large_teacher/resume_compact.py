"""Build/use a compact resume bundle backed by a verified complete local archive.

Original training/model sources are never edited. Only completed, archived stages
can omit last.pt/predictions; their metrics and best weights remain byte-exact.
"""
import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sys
import zipfile


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def compatible(old, new):
    """GPU name is the only admissible binding difference."""
    old, new = copy.deepcopy(old), copy.deepcopy(new)
    old['identity']['execution'].pop('gpu')
    new['identity']['execution'].pop('gpu')
    return old == new


def build(root, archive, archive_sha256, output):
    root, archive, output = root.resolve(), archive.resolve(), output.resolve()
    if output.exists():
        raise ValueError(f'Refusing to overwrite: {output}')
    if sha(archive) != archive_sha256:
        raise ValueError('Full source archive SHA256 mismatch')
    receipt = dict(format=1, archive_name=archive.name, archive_sha256=archive_sha256,
                   archive_location=str(archive), verified_utc=datetime.now(timezone.utc).isoformat(),
                   scope='Omitted completed-stage artifacts were verified against the retained full archive; '
                         'they are not present or rehashed in the destination runtime.', stages={})
    omitted = set()
    with zipfile.ZipFile(archive) as source:
        def verified(path):
            relative = str(path.relative_to(root))
            actual = sha(path)
            with source.open(relative) as stream:
                if hashlib.file_digest(stream, 'sha256').hexdigest() != actual:
                    raise ValueError(f'Local recovery differs from archive: {relative}')
            return actual
        for path in sorted((root / 'results').glob('*/metrics.json')):
            record = read(path)
            if record.get('status') != 'complete':
                continue
            stage = path.parent
            files = {name: verified(stage / name) for name in ['config.json', 'metrics.json']}
            for name, expected in record['artifact_sha256'].items():
                files[name] = verified(stage / name)
                if files[name] != expected:
                    raise ValueError(f'Completed artifact does not match metrics: {stage / name}')
            drop = ['last.pt', 'validation_predictions.npz']
            omitted.update(str((stage / name).relative_to(root)) for name in drop)
            receipt['stages'][stage.name] = dict(files=files, omitted=drop)
        if not receipt['stages']:
            raise ValueError('No completed stages to archive compactly')
        selected = [p for p in root.rglob('*') if p.is_file() and '__pycache__' not in p.parts
                    and str(p.relative_to(root)) not in omitted]
        # Verify every retained original, including the interrupted checkpoint.
        for path in selected:
            verified(path)
        with zipfile.ZipFile(output, 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=1) as target:
            for path in selected:
                target.write(path, str(path.relative_to(root)))
            target.write(Path(__file__), 'resume_compact.py')
            target.writestr('archived_stage_receipt.json', json.dumps(receipt, indent=2) + '\n')
    return dict(file=str(output), bytes=output.stat().st_size, sha256=sha(output),
                original_archive_sha256=archive_sha256, omitted=sorted(omitted))


def check_archived_stage(out, binding, entry):
    """The explicit alternate admission path for already completed stages."""
    saved = read(out / 'config.json')
    if not compatible(saved, binding):
        raise ValueError(f'Archived stage has different inputs/configuration: {out}')
    for name, expected in entry['files'].items():
        path = out / name
        if path.exists():
            if sha(path) != expected:
                raise ValueError(f'Archived stage retained artifact changed: {path}')
        elif name not in entry['omitted']:
            raise ValueError(f'Unapproved missing archived artifact: {path}')
    record = read(out / 'metrics.json')
    if record['status'] != 'complete':
        raise ValueError('Only completed stages may use archival admission')
    for key in ['config', 'identity', 'classes', 'initial_parameter_sha256']:
        if record[key] != saved[key]:
            raise ValueError(f'Archived metrics/config differ: {key}')
    for name, expected in record['artifact_sha256'].items():
        if entry['files'].get(name) != expected:
            raise ValueError('Receipt and metrics artifact hashes differ')
    return record


def install(run, root):
    receipt = read(root / 'archived_stage_receipt.json')
    if receipt['format'] != 1:
        raise ValueError('Unknown archive receipt format')
    original = run.stage_train

    def stage_train(out, model, train, validation, classes, config, identity, device, targets=None):
        out = Path(out)
        binding = dict(config=config, identity=identity, classes=classes,
                       initial_parameter_sha256=run.parameter_digest(model))
        if out.name in receipt['stages']:
            record = check_archived_stage(out, binding, receipt['stages'][out.name])
            model.load_state_dict(run.torch.load(out / 'best.pt', weights_only=True, map_location='cpu'), strict=True)
            run.log('archived_stage_reused', stage=out.name, archive_sha256=receipt['archive_sha256'],
                    original_gpu=record['identity']['execution']['gpu'], current_gpu=identity['execution']['gpu'])
            return record, model.to(device).eval()
        path = out / 'config.json'
        if path.exists() and read(path) != binding:
            saved = read(path)
            if not compatible(saved, binding):
                raise ValueError(f'Non-GPU resume change rejected: {out}')
            old_gpu, new_gpu = saved['identity']['execution']['gpu'], identity['execution']['gpu']
            backup = out / ('gpu_migration_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
            last = out / 'last.pt'
            completed = (out / 'metrics.json').exists() and read(out / 'metrics.json').get('status') == 'complete'
            state = None
            if last.exists() and not completed:
                state = run.torch.load(last, weights_only=True, map_location='cpu')
                if state['binding'] != saved or len(state['cuda_rng']) != 1:
                    raise ValueError('Interrupted checkpoint binding/CUDA RNG mismatch')
            backup.mkdir()
            shutil.copy2(path, backup / path.name)
            before = {path.name: sha(path)}
            if state is not None:
                shutil.copy2(last, backup / last.name)
                before[last.name] = sha(last)
                state['binding'] = binding
                run.save_state(last, state)
            run.atomic_json(path, binding)
            run.atomic_json(backup / 'audit.json', dict(from_gpu=old_gpu, to_gpu=new_gpu,
                saved_epoch=state['epoch'] if state is not None else None,
                before_sha256=before, after_sha256={name: sha(out / name) for name in before},
                runner_sha256=sha(Path(__file__)), note='Only GPU identity changed; all training state retained. '
                'Cross-GPU bit equality is not claimed; cumulative timing spans both GPUs.'))
        return original(out, model, train, validation, classes, config, identity, device, targets)

    run.stage_train = stage_train


def main():
    if len(sys.argv) > 1 and sys.argv[1] == 'build':
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument('--root', type=Path, required=True)
        parser.add_argument('--archive', type=Path, required=True)
        parser.add_argument('--archive-sha256', required=True)
        parser.add_argument('--output', type=Path, required=True)
        args = parser.parse_args(sys.argv[2:])
        print(json.dumps(build(args.root, args.archive, args.archive_sha256, args.output), indent=2))
    else:
        import run_experiment as run
        args = run.parse_args()
        install(run, args.root.resolve())
        run.run(args)


if __name__ == '__main__':
    main()
