"""Fresh 10/30-epoch domain pretraining with stable GeM and matched controls."""
import argparse
import csv
import json
from pathlib import Path
import time

from run_pretrain_followup import BUDGETS, check_pair, finite_numbers, followup_plan, summarize


def plans(selected, historical):
    import stable_gem
    scratch, old, longer, controls = followup_plan(selected, historical)
    converted = lambda group: [stable_gem.configuration(dict(c, name='Stable_' + c['name'])) for c in group]
    return tuple(converted(group) for group in [scratch, old, longer, controls])


def main(root):
    import torch
    import pretrain_lab
    import runner
    import run_scale_confirmation
    import stable_gem
    import teacher_lab

    root, read = root.resolve(), lambda p: json.loads(p.read_text())
    work, report = root / 'expanded', root / 'stable_pretraining'
    manifest = read(work / 'data_manifest.json')
    run_scale_confirmation.check_data_contract(manifest)
    teacher = read(work / 'teacher_summary.json')
    assert teacher['status'] == 'stage_complete' and teacher['selection'] == 'February only'
    historical = read(work / 'pretrain_plan.json')['configs']
    scratch, ten, thirty, controls = plans(teacher['selected']['config'], historical)
    runner.legacy.CLASSES = manifest['classes']
    runner.legacy.CHECKPOINT = work / '30pktTCNET_256_CESNET_QUIC22_Week46_Domains.pth'
    assert runner.legacy.digest(runner.legacy.CHECKPOINT) == teacher_lab.PUBLIC_SHA256
    files = ['train_seed42.npz', 'validation.npz', 'domain_pretrain_train.npz', 'domain_pretrain_validation.npz']
    hashes = {name: runner.legacy.digest(work / name) for name in files}
    assert all(sha == manifest['artifacts'][name] for name, sha in hashes.items())
    failure_path = work / 'pretrain_followup_summary.json'
    failure_sha = runner.legacy.digest(failure_path)
    assert read(failure_path)['status'] == 'failed'
    assert torch.cuda.is_available() and 'A100' in torch.cuda.get_device_name(0)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    identity = dict(data_sha256=hashes, original_failure_sha256=failure_sha,
        source_sha256={Path(p).name: runner.legacy.digest(p) for p in
            [__file__, stable_gem.__file__, pretrain_lab.__file__, teacher_lab.__file__,
             runner.__file__, runner.legacy.__file__, __import__('run_pretrain_followup').__file__]},
        torch=torch.__version__, cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
        gpu=torch.cuda.get_device_name(0), precision='FP32 model; GeM log-mean-exp in FP64; TF32 disabled')
    plan = dict(identity=identity, scratch=scratch, public_controls=controls,
        ten_epoch=ten, thirty_epoch=thirty, new_runs=18,
        primary='Stable GeM in every new arm; compare 10 versus 30 epochs separately for public/random initialization',
        controls='Fresh stable public and random scratch with frozen BN; random BN-update is a practical separate control',
        selection='Minimum historical validation objective for pretraining; February macro-F1 for downstream',
        reference='No March-April-May data; one pretraining/downstream seed42; exploratory not independent-test evidence',
        failure='Original failed run retained; successful stable training would not prove the unsaved terminal failure cause')
    report.mkdir(exist_ok=True)
    if (report / 'plan.json').exists():
        assert read(report / 'plan.json') == plan, 'Stable study identity changed'
    else:
        runner.atomic_json(report / 'plan.json', plan)
    rows, pretrained, current = [], [], None

    def save(status, **extra):
        runner.atomic_json(report / 'summary.json', dict(status=status, rows=rows,
            pretraining=pretrained, current=current, identity=identity, **extra))
        runner.atomic_json(report / 'progress.json', dict(status=status, current=current,
            completed_downstream=len(rows), completed_pretraining=len(pretrained), updated_unix=time.time()))

    def tune(config, kind, init, epochs=0):
        nonlocal current
        current = config
        save('running')
        record = teacher_lab.train_one(work, config)
        finite_numbers(record)
        out = runner.output_dir(work, config)
        with (out / 'history.csv').open(newline='') as stream:
            finite_numbers([{k: float(v) for k, v in row.items()} for row in csv.DictReader(stream)])
        state = torch.load(out / 'best.pt', map_location='cpu', weights_only=True)
        pretrain_lab.finite_state(state)
        assert state['_stable_gem_version'].item() == 1
        rows.append(dict(kind=kind, init=init, epochs=epochs, budget=config['budget'],
            bn_freeze=config['bn_freeze'], config=record['config'], val=record['val'],
            selected_epoch=record['selected_epoch'], epochs_run=record['epochs_run'],
            initial_sha256=record['initial_sha256'], checkpoint_sha256=record['checkpoint_sha256'],
            source_hashes=record['source_hashes'], run_dir=str(out), reused=False))
        save('running')

    try:
        with stable_gem.factory():
            for config in controls:
                tune(config, 'control', 'public')
            for config in scratch:
                tune(config, 'scratch', 'random')
            for before, after in zip(ten, thirty):
                pair = []
                for config in [before, after]:
                    current = config
                    save('running')
                    record = pretrain_lab.pretrain(work, config)
                    finite_numbers(record)
                    original = read(work / 'pretraining' / ('P_domain_' + config['init']) / 'metrics.json')
                    assert record['initial_encoder_state_sha256'] == original['initial_encoder_state_sha256']
                    assert record['source'] == original['source']
                    assert record['fingerprint']['data_sha256'] == original['fingerprint']['data_sha256']
                    pretrain_lab.finite_state(torch.load(record['encoder_path'], weights_only=True, map_location='cpu'))
                    finite_numbers(read(Path(record['encoder_path']).parent / 'history.json'))
                    pair.append(record)
                    pretrained.append(record)
                    save('running')
                    for budget in BUDGETS:
                        tune(dict(controls[0], name='Transfer_' + config['name'], budget=budget,
                             encoder_path=record['encoder_path']), 'domain', config['init'], config['epochs'])
                check_pair(*pair)
        assert runner.legacy.digest(failure_path) == failure_sha, 'Original failure was changed'
        summary = summarize(rows, pretrained)
        summary.update(identity=identity, numerical_variant=stable_gem.MODE, plan=plan,
            limitation=plan['reference'], original_failure_preserved=True)
        current = None
        save('stage_complete')
        runner.atomic_json(report / 'summary.json', summary)
        print('STABLE_PRETRAIN_FOLLOWUP_COMPLETE', json.dumps(summary['matched_gains']), flush=True)
    except Exception as error:
        save('failed', error_type=type(error).__name__, error=str(error))
        raise


def self_check():
    root = Path(__file__).parent / 'current_runtime_results/expanded'
    teacher = json.loads((root / 'teacher_summary.json').read_text())
    historical = json.loads((root / 'pretrain_plan.json').read_text())['configs']
    scratch, ten, thirty, controls = plans(teacher['selected']['config'], historical)
    assert len(scratch) == 4 and len(controls) == 2 and len(ten) == len(thirty) == 2
    assert [c['init'] for c in ten] == ['public', 'random']
    assert all(c['epochs'] == 10 for c in ten) and all(c['epochs'] == 30 for c in thirty)
    for before, after in zip(ten, thirty):
        assert {k:v for k,v in before.items() if k not in ['name','epochs']} == {k:v for k,v in after.items() if k not in ['name','epochs']}
    configs = scratch + controls + ten + thirty
    assert all(c['name'].startswith('Stable_') and c['gem_mode'] == 'global_logmeanexp_fp64_v1' for c in configs)
    assert len({(c['name'], c.get('budget')) for c in configs}) == len(configs)
    assert len(scratch) + len(controls) + (1 + len(BUDGETS)) * (len(ten) + len(thirty)) == 18
    print('PASS: actual saved inputs produce fresh matched stable arms, unique names and 18-run limit')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path)
    parser.add_argument('--self-check', action='store_true')
    args = parser.parse_args()
    if args.self_check:
        self_check()
    elif args.root is None:
        parser.error('--root required')
    else:
        main(args.root)
