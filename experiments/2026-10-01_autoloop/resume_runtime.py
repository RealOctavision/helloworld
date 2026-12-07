"""Recover missing VM checkpoints without discarding evidence, then resume four stages."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time


def read(path):
    return json.loads(path.read_text())


def archive_path(root, path):
    root, path = root.resolve(), path.resolve()
    relative = path.relative_to(root)
    if not path.exists():
        return None
    destination = root / 'runtime_loss_evidence' / relative.parent / (relative.name + '__' + str(time.time_ns()))
    destination.parent.mkdir(parents=True, exist_ok=True)
    assert not destination.exists()
    shutil.move(str(path), str(destination))
    return str(destination)


def archive_missing(root, directory):
    directory.resolve().relative_to(root.resolve())
    checkpoint = directory / 'best.pt'
    if checkpoint.exists():
        assert checkpoint.is_file() and (directory / 'metrics.json').is_file(), 'Checkpoint lacks completed metadata'
        return None
    previous = read(directory / 'metrics.json') if (directory / 'metrics.json').exists() else None
    return dict(evidence_dir=archive_path(root, directory), previous_record=previous)


def main(root):
    import torch
    import pretrain_lab
    import runner
    import run_loop
    import run_pretrain_followup
    import run_scale_confirmation
    import teacher_lab

    root = root.resolve()
    work, code = root / 'expanded', Path(__file__).resolve().parent
    queue_path, manifest_path = root / 'runtime_resume_queue.json', root / 'runtime_recovery_manifest.json'
    queue = dict(status='running', owner_pid=os.getpid(), active_pid=os.getpid(),
                 active_script=str(Path(__file__).resolve()), phase='verify_restored_inputs')
    manifest = read(manifest_path) if manifest_path.exists() else dict(root=str(root), runs=[], archives=[], attempts=[])
    assert manifest['root'] == str(root)
    manifest['attempts'].append(dict(pid=os.getpid(), script=str(Path(__file__).resolve()),
                                     started_unix=time.time(), driver_sha256=runner.legacy.digest(__file__)))

    def save(status=None, **extra):
        queue.update(extra, updated_unix=time.time())
        if status is not None:
            queue['status'] = manifest['status'] = status
        runner.atomic_json(queue_path, queue)
        runner.atomic_json(manifest_path, manifest)

    def preserve_stage(work_dir, prefix):
        for suffix in ['plan', 'summary', 'progress']:
            path = work_dir / f'{prefix}_{suffix}.json'
            evidence = archive_path(root, path)
            if evidence:
                manifest['archives'].append(dict(path=str(path), evidence=evidence,
                    reason='Runtime-loss recovery can change upstream checkpoint or summary identity'))
        save()

    def prepare(config):
        normalized = teacher_lab.settings(config)
        out = runner.output_dir(work, normalized)
        if (out / 'metrics.json').exists():
            assert read(out / 'metrics.json')['config'] == normalized, f'Original configuration mismatch: {out}'
        archived = archive_missing(root, out)
        if archived is None:
            # Existing weights still pass the unchanged config/data/source/checkpoint checks.
            teacher_lab.train_one(work, normalized)
            return None
        old = archived.pop('previous_record')
        entry = dict(status='recompute_pending', run_dir=str(out), config=normalized,
            old_checkpoint_sha256=old.get('checkpoint_sha256') if old else None,
            old_macro_f1=old.get('val', {}).get('macro_f1') if old else None,
            new_checkpoint_sha256=None, new_macro_f1=None, cached=False, **archived)
        manifest['runs'].append(entry)
        save()
        return entry

    def complete(entry, record):
        run_pretrain_followup.finite_numbers(record)
        assert record['status'] == 'complete' and record['config'] == entry['config']
        entry.update(status='recomputed', new_checkpoint_sha256=record['checkpoint_sha256'],
            new_macro_f1=record['val']['macro_f1'], completed_unix=time.time(), cached=False)
        save()

    def recover(config):
        save(phase='recover_checkpoint', active_pid=os.getpid(), active_script=str(Path(__file__).resolve()), current=config)
        entry = prepare(config)
        if entry:
            try:
                complete(entry, run_loop.run(work, config))
            except Exception as error:
                entry.update(status='failed', error_type=type(error).__name__, error=str(error))
                save()
                raise

    def stage(script, summary):
        command = [sys.executable, '-u', str(code / script), '--root', str(root)]
        log_path = root / (script.removesuffix('.py') + '_runtime_resume.log')
        with log_path.open('a') as log:
            log.write('\nRUNTIME_RESUME ' + json.dumps(dict(command=command, started_unix=time.time())) + '\n')
            log.flush()
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, cwd=code)
            save(phase=script, active_script=str(code / script), active_pid=process.pid,
                 command=command, log=str(log_path), current=None)
            code_value = process.wait()
        save(active_pid=None, last_pid=process.pid, returncode=code_value)
        if code_value != 0:
            raise RuntimeError(f'{script} exited {code_value}; see {log_path}')
        assert read(root / summary)['status'] == 'stage_complete', f'{script} did not complete its stage'

    try:
        save('running')
        assert torch.cuda.is_available() and 'A100' in torch.cuda.get_device_name(0), 'A100 required'
        torch.set_num_threads(2)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        data = read(work / 'data_manifest.json')
        run_scale_confirmation.check_data_contract(data)
        runner.legacy.CLASSES = data['classes']
        runner.legacy.CHECKPOINT = work / '30pktTCNET_256_CESNET_QUIC22_Week46_Domains.pth'
        assert runner.legacy.digest(runner.legacy.CHECKPOINT) == teacher_lab.PUBLIC_SHA256
        for name, expected in data['artifacts'].items():
            assert runner.legacy.digest(work / name) == expected, f'Restored data changed: {name}'
        selected = read(work / 'teacher_summary.json')['selected']['config']
        scale_configs = run_scale_confirmation.confirmation_plan(selected, read(work / 'scale_plan.json')['configs'])
        pending = []
        for config in scale_configs:
            if config['seed'] == 42:
                # The existing scale driver requires both seed42 metrics before it starts.
                recover(config)
            else:
                entry = prepare(config)
                if entry:
                    pending.append(entry)
        preserve_stage(work, 'scale_confirmation')
        torch.cuda.empty_cache()
        stage('run_scale_confirmation.py', 'expanded/scale_confirmation_summary.json')
        for entry in pending:
            complete(entry, teacher_lab.train_one(work, entry['config']))
        preserve_stage(root / 'temporal_sampling', 'temporal_sampling')
        stage('run_temporal_sampling.py', 'temporal_sampling/temporal_sampling_summary.json')

        save(phase='restore_pretraining_references', active_pid=os.getpid(), active_script=str(Path(__file__).resolve()))
        _, old_plans, _, controls = run_pretrain_followup.followup_plan(selected, read(work / 'pretrain_plan.json')['configs'])
        for config in controls:
            recover(config)
        for plan in old_plans:
            # All historical encoder checkpoints were saved locally; never silently redo pretraining.
            assert (work / 'pretraining' / plan['name'] / 'encoder.pt').is_file(), plan['name']
            old = pretrain_lab.pretrain(work, plan)
            for budget in run_pretrain_followup.BUDGETS:
                config = dict(controls[0], name='Transfer_' + plan['name'], budget=budget, encoder_path=old['encoder_path'])
                recover(config)
        preserve_stage(work, 'pretrain_followup')
        torch.cuda.empty_cache()
        stage('run_pretrain_followup.py', 'expanded/pretrain_followup_summary.json')
        preserve_stage(work, 'student_followup')
        stage('run_student_followup.py', 'expanded/student_followup_summary.json')
        save('stage_complete', phase='all_resumed_stages_complete', active_pid=None, current=None)
        print('RUNTIME_RESUME_COMPLETE', flush=True)
    except Exception as error:
        save('failed', active_pid=None, error_type=type(error).__name__, error=str(error))
        raise


def self_check():
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        run = root / 'expanded/runs/seed42_n1000/control'
        missing = archive_missing(root, run)
        assert missing == dict(evidence_dir=None, previous_record=None) and not run.exists()
        run.mkdir(parents=True)
        original = dict(config=dict(name='control'), checkpoint_sha256='lost', val=dict(macro_f1=.8))
        (run / 'metrics.json').write_text(json.dumps(original))
        (run / 'history.csv').write_text('epoch,loss\n1,0.1\n')
        archived = archive_missing(root, run)
        evidence = Path(archived['evidence_dir'])
        assert archived['previous_record'] == original and not run.exists()
        assert read(evidence / 'metrics.json') == original
        assert (evidence / 'history.csv').read_text() == 'epoch,loss\n1,0.1\n'
        run.mkdir(parents=True)
        (run / 'metrics.json').write_text(json.dumps(original))
        (run / 'best.pt').write_bytes(b'restored weight')
        assert archive_missing(root, run) is None
        assert (run / 'best.pt').read_bytes() == b'restored weight'
        (run / 'best.pt').unlink()
        second = archive_missing(root, run)
        assert second['evidence_dir'] != str(evidence) and evidence.exists()
        orphan = root / 'expanded/runs/orphan'
        orphan.mkdir(parents=True)
        (orphan / 'best.pt').write_bytes(b'unknown checkpoint')
        try:
            archive_missing(root, orphan)
        except AssertionError:
            pass
        else:
            raise AssertionError('Checkpoint without complete metadata was accepted')
        try:
            archive_missing(root, root.parent / 'outside')
        except ValueError:
            pass
        else:
            raise AssertionError('Path outside restored root was accepted')
    print('PASS: missing directories, immutable surviving weights, full evidence archival, unique retries, orphan and path rejection; stdlib only')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path)
    parser.add_argument('--self-check', action='store_true')
    args = parser.parse_args()
    if args.self_check:
        self_check()
    elif args.root is None:
        parser.error('--root is required unless --self-check is used')
    else:
        main(args.root)
