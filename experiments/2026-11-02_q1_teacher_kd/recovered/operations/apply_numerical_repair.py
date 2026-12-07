"""Explicit, provenance-preserving migration of the one failed GeM checkpoint.

Only source identity metadata changes in checkpoints. Model/optimizer/scheduler,
cursor and RNG tensors are retained; no optimizer step or training occurs here.
"""
from pathlib import Path
from datetime import datetime, timezone
import base64
import fcntl
import hashlib
import json
import shutil
import sys
import torch

HERE = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    tmp.replace(path)


def main():
    request = json.loads(Path(sys.argv[1]).read_text())
    locks = []
    for name in ['.supervisor.lock', 'results/.campaign.lock']:
        handle = (HERE / name).open('r')
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        locks.append(handle)
    status = json.loads((HERE / 'results/status.json').read_text())
    assert status['state'] == 'failed' and status['completed_fits'] == 0
    assert status['active_job'] == 'google_q1matched5000_teacher_e500_s301'
    assert not (HERE / 'numerical_repair.json').exists(), 'Repair already applied'
    for name, expected in request['old_sha256'].items():
        assert sha(HERE / name) == expected, name
    diagnosis_path = HERE / 'failures/gem_diagnostic_20261102T072658Z/diagnosis.json'
    diagnosis = json.loads(diagnosis_path.read_text())
    assert not diagnosis['original']['backward_succeeded']
    assert diagnosis['log_domain']['backward_succeeded']
    assert not diagnosis['log_domain']['nonfinite_gradients']
    assert diagnosis['optimizer_steps'] == 0
    budget = json.loads((HERE / 'run_budget.json').read_text())
    assert datetime.now(timezone.utc) < datetime.fromisoformat(budget['train_stop_utc'])
    backup = HERE / 'failures/pre_numerical_repair'
    backup.mkdir(parents=True, exist_ok=False)
    names = list(request['old_sha256']) + ['results', 'archives', 'smoke', 'supervisor_status.json']
    for name in names:
        source = HERE / name
        target = backup / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if source.is_dir():
            shutil.copytree(source, target)
        else:
            shutil.copy2(source, target)
    old_state = json.loads((HERE / 'results/campaign_state.json').read_text())
    old_identity = old_state['identity']
    checkpoint = HERE / 'results' / status['active_job'] / 'resume.pt'
    assert sha(checkpoint) == diagnosis['checkpoint_sha256']
    before_checkpoint = sha(checkpoint)
    for name, encoded in request['replacement_base64'].items():
        assert name in ['campaign.py', 'models.py', 'input_hashes.json']
        content = base64.b64decode(encoded, validate=True)
        assert hashlib.sha256(content).hexdigest() == request['new_sha256'][name]
        (HERE / name).write_bytes(content)
    import campaign
    new_identity = campaign.current_identity()
    assert old_identity['protocol_sha256'] == new_identity['protocol_sha256']
    original_manifest = json.loads((backup / 'input_hashes.json').read_text())
    new_manifest = json.loads((HERE / 'input_hashes.json').read_text())
    assert original_manifest.keys() == new_manifest.keys()
    for name in original_manifest:
        if name not in ['models.py', 'campaign.py']:
            assert original_manifest[name] == new_manifest[name], name
    changed = []
    for path in sorted((HERE / 'results' / status['active_job']).glob('*.pt')):
        old_sha = sha(path)
        payload = torch.load(path, map_location='cpu', weights_only=True)
        assert all(payload['meta'][key] == value for key, value in old_identity.items())
        payload['source_identity_before_numerical_repair'] = old_identity
        payload['meta'].update(new_identity)
        if payload.get('best_payload') is not None:
            payload['best_payload']['source_identity_before_numerical_repair'] = old_identity
            payload['best_payload']['meta'].update(new_identity)
        temporary = path.with_suffix('.pt.tmp')
        torch.save(payload, temporary)
        temporary.replace(path)
        changed.append(dict(path=str(path.relative_to(HERE)), before_sha256=old_sha,
                            after_sha256=sha(path)))
    old_state['identity_before_numerical_repair'] = old_identity
    old_state['identity'] = new_identity
    write_json(HERE / 'results/campaign_state.json', old_state)
    env_path = HERE / 'results/environment.json'
    environment = json.loads(env_path.read_text())
    environment['identity_before_numerical_repair'] = old_identity
    environment.update(new_identity)
    write_json(env_path, environment)
    # The old passed smoke remains in the preserved backup; require a new smoke
    # under the new implementation identity before formal resume.
    (HERE / 'smoke/result.json').rename(backup / 'smoke/result.original_path.json')
    shutil.copy2(diagnosis_path, HERE / 'numerical_diagnosis.json')
    report = dict(
        applied_utc=datetime.now(timezone.utc).isoformat(),
        repair='GeM power/mean/power evaluated as mathematically equivalent logsumexp',
        authorization='Approved minimal correction and resume within original Q1 limits',
        unchanged=['protocol', 'data', 'parameters', 'initial_states', 'learning_rates',
                   'optimizer_state', 'scheduler_state', 'cursor', 'saved_rng', 'absolute_deadlines'],
        original_identity=old_identity, repaired_identity=new_identity,
        failed_checkpoint_sha256=before_checkpoint, cursor=diagnosis['cursor'],
        original_archives={p.name: sha(p) for p in sorted((backup / 'archives').glob('*.zip'))},
        checkpoint_metadata_migrations=changed,
        original_artifacts_preserved=str(backup.relative_to(HERE)),
        optimizer_steps=0,
        limitation='Teacher301 epochs before repair used original finite-precision GeM. '
                   'Resume retains the exception checkpoint RNG, which had advanced through '
                   'one failed batch; do not claim bitwise uninterrupted teacher trajectory. '
                   'CE/KD training paths and matching RNG policy are unchanged.')
    write_json(HERE / 'numerical_repair.json', report)
    print('NUMERICAL_REPAIR_APPLIED', json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
