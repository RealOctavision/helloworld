"""Matched scratch controls and 10 versus 30 domain epochs after scale confirmation."""
import argparse
import csv
import json
import math
from pathlib import Path
import time


BUDGETS = [200, 1000]
INITS = ['public', 'random']


def followup_plan(selected, historical):
    assert selected['seed'] == 42 and selected['lr'] == .001
    assert selected['schedule'] == 'cosine' and selected['bn_freeze'] is True
    assert selected['bn_affine_freeze'] is False and selected['freeze'] == 'none'
    assert selected['model'] == 'M2' and not selected.get('encoder_path')
    base = dict(selected, tap='pooled', batch=256)
    scratch = [dict(base, name=f'Followup_scratch_bn{int(frozen)}', model='M1',
                    bn_freeze=frozen, budget=budget)
               for frozen in [True, False] for budget in BUDGETS]
    old = []
    for init in INITS:
        configs = [c for c in historical if c['name'] == f'P_domain_{init}']
        assert len(configs) == 1, f'Missing paired domain plan: {init}'
        config = configs[0]
        assert all(config[k] == v for k, v in dict(objective='domain', init=init,
                   seed=42, epochs=10, batch=512, lr=.001, tap='pooled').items())
        old.append(dict(config))
    longer = [dict(c, name='Longer_' + c['name'], epochs=30) for c in old]
    public = [dict(base, name='Transfer_public_control', budget=n) for n in BUDGETS]
    return scratch, old, longer, public


def finite_numbers(value, location='result'):
    if isinstance(value, dict):
        for key, item in value.items():
            finite_numbers(item, location + '.' + str(key))
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            finite_numbers(item, f'{location}[{index}]')
    elif isinstance(value, float) and not math.isfinite(value):
        raise RuntimeError(f'Nonfinite numerical result: {location}={value}')


def check_pair(old, longer):
    assert old['status'] == longer['status'] == 'complete'
    assert old['epochs_run'] == 10 and longer['epochs_run'] == 30
    before, after = dict(old['config']), dict(longer['config'])
    for config in [before, after]:
        config.pop('name')
        config.pop('epochs')
    assert before == after, '10/30 comparison changed more than the epoch budget'
    assert old['source'] == longer['source'], 'Historical rows/splits changed'
    assert old['fingerprint']['data_sha256'] == longer['fingerprint']['data_sha256']
    assert old['fingerprint']['source_sha256'] == longer['fingerprint']['source_sha256']
    assert old['fingerprint']['public_checkpoint_sha256'] == longer['fingerprint']['public_checkpoint_sha256']
    assert old['initial_encoder_state_sha256'] == longer['initial_encoder_state_sha256'], 'Fresh initialization differs'
    assert old['domain_classes'] == longer['domain_classes'] == 256
    assert longer['source']['train']['rows'] == 115200
    assert longer['source']['validation']['rows'] == 12800
    assert not old['downstream_validation_used'] and not longer['downstream_validation_used']
    finite_numbers([old, longer])


def summarize(rows, pretraining):
    expected = {('scratch', 'random', 0, frozen, n) for frozen in [True, False] for n in BUDGETS}
    expected |= {('control', 'public', 0, True, n) for n in BUDGETS}
    expected |= {('domain', init, epochs, True, n) for init in INITS for epochs in [10, 30] for n in BUDGETS}
    keyed = {(r['kind'], r['init'], r['epochs'], r['bn_freeze'], r['budget']): r for r in rows}
    assert len(rows) == len(keyed) and set(keyed) == expected, 'Incomplete/duplicate comparison rows'
    finite_numbers(rows)
    gains = []
    for init in INITS:
        for budget in BUDGETS:
            before = keyed['domain', init, 10, True, budget]
            after = keyed['domain', init, 30, True, budget]
            control = keyed['control', 'public', 0, True, budget] if init == 'public' else keyed['scratch', 'random', 0, True, budget]
            update = keyed['scratch', 'random', 0, False, budget]
            gains.append(dict(init=init, budget=budget, metric='February macro-F1',
                ten=before['val']['macro_f1'], thirty=after['val']['macro_f1'],
                matched_control=control['val']['macro_f1'], matched_control_name=control['config']['name'],
                ten_minus_control=before['val']['macro_f1'] - control['val']['macro_f1'],
                thirty_minus_control=after['val']['macro_f1'] - control['val']['macro_f1'],
                thirty_minus_ten=after['val']['macro_f1'] - before['val']['macro_f1'],
                scratch_bn_update=update['val']['macro_f1'],
                ten_minus_scratch_bn_update=before['val']['macro_f1'] - update['val']['macro_f1'],
                thirty_minus_scratch_bn_update=after['val']['macro_f1'] - update['val']['macro_f1']))
    bn = [dict(budget=n, update_minus_frozen=keyed['scratch', 'random', 0, False, n]['val']['macro_f1']
               - keyed['scratch', 'random', 0, True, n]['val']['macro_f1']) for n in BUDGETS]
    return dict(status='stage_complete', rows=rows, pretraining=pretraining,
        matched_gains=gains, scratch_bn_effect=bn,
        pretraining_objective='Supervised 256-domain cross-entropy; 115200 train + 12800 historical validation rows',
        pretraining_selection='Minimum 2024 historical validation objective; fresh seed42 initialization for each epoch budget',
        downstream_selection='February macro-F1, tie break CE; nested January labels; no reference-test selection',
        limits='One pretraining seed and one downstream seed (42); exploratory February comparisons, no independent-test or seed-robustness claim. Historical split shares domains and is not temporal or class-disjoint.',
        bn_control_note='Frozen scratch BN starts with untrained running statistics; BN-update scratch is a separate practical control, not a fully BN-matched pretraining comparison.',
        next_stage_automatic=False)


def main(root):
    # The focused --self-check stays stdlib-only and never initializes a GPU.
    import torch
    import pretrain_lab
    import runner
    import teacher_lab
    import run_scale_confirmation

    work = Path(root).resolve() / 'expanded'
    read = lambda path: json.loads(path.read_text())
    scale = read(work / 'scale_confirmation_summary.json')
    assert scale['status'] == 'stage_complete', 'Complete scale confirmation first'
    teacher = read(work / 'teacher_summary.json')
    transfer = read(work / 'transfer_summary.json')
    assert teacher['status'] == transfer['status'] == 'stage_complete'
    assert teacher['selection'] == 'February only'
    scratch, old_plans, longer_plans, controls = followup_plan(teacher['selected']['config'],
        read(work / 'pretrain_plan.json')['configs'])
    manifest = read(work / 'data_manifest.json')
    run_scale_confirmation.check_data_contract(manifest)
    representation = manifest['representation']
    assert [representation[k] for k in ['domain_rows', 'domain_train_rows', 'domain_validation_rows', 'selected_domains']] == [128000, 115200, 12800, 256]
    runner.legacy.CLASSES = manifest['classes']
    runner.legacy.CHECKPOINT = work / '30pktTCNET_256_CESNET_QUIC22_Week46_Domains.pth'
    assert runner.legacy.digest(runner.legacy.CHECKPOINT) == teacher_lab.PUBLIC_SHA256
    data_hashes = {}
    for name in ['train_seed42.npz', 'validation.npz', 'domain_pretrain_train.npz', 'domain_pretrain_validation.npz']:
        data_hashes[name] = runner.legacy.digest(work / name)
        assert data_hashes[name] == manifest['artifacts'][name], f'Data changed: {name}'
    assert torch.cuda.is_available() and 'A100' in torch.cuda.get_device_name(0)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    identity = dict(driver_sha256=runner.legacy.digest(__file__), data_sha256=data_hashes,
        source_sha256={Path(p).name: runner.legacy.digest(p) for p in
            [pretrain_lab.__file__, teacher_lab.__file__, runner.__file__, runner.legacy.__file__]},
        public_checkpoint_sha256=teacher_lab.PUBLIC_SHA256,
        input_summary_sha256={name: runner.legacy.digest(work / name) for name in
            ['teacher_summary.json', 'transfer_summary.json', 'scale_confirmation_summary.json', 'pretrain_plan.json', 'data_manifest.json']})
    plan = dict(scratch=scratch, reused_pretraining=old_plans, longer_pretraining=longer_plans,
        reused_public_controls=controls, budgets=BUDGETS, seeds=[42], identity=identity,
        downstream_selection='February only; March-April-May excluded',
        historical_selection='Minimum historical validation objective; same source rows and initial weights')
    plan_path = work / 'pretrain_followup_plan.json'
    if plan_path.exists():
        assert read(plan_path) == plan, 'Follow-up identity/configuration changed'
    else:
        runner.atomic_json(plan_path, plan)
    rows, pretraining = [], []
    current = None

    def progress(status='running', **extra):
        runner.atomic_json(work / 'pretrain_followup_progress.json', dict(status=status,
            current=current, completed_comparisons=len(rows), completed_pretraining=len(pretraining),
            new_run_limit=10, updated_unix=time.time(), **extra))

    def fine_tune(config, kind, init, epochs=0, cached=False):
        nonlocal current
        current = config
        progress()
        out = runner.output_dir(work, config)
        if cached:
            assert (out / 'metrics.json').exists(), f'Missing immutable reference run: {out}'
        record = teacher_lab.train_one(work, config)
        finite_numbers(record)
        with (out / 'history.csv').open(newline='') as stream:
            finite_numbers([{key: float(value) for key, value in row.items()} for row in csv.DictReader(stream)], str(out))
        pretrain_lab.finite_state(torch.load(out / 'best.pt', weights_only=True, map_location='cpu'))
        rows.append(dict(kind=kind, init=init, epochs=epochs, budget=config['budget'],
            bn_freeze=config['bn_freeze'], config=record['config'],
            val={key: record['val'][key] for key in ['macro_f1', 'accuracy']},
            selected_epoch=record['selected_epoch'], epochs_run=record['epochs_run'],
            checkpoint_sha256=record['checkpoint_sha256'], source_hashes=record['source_hashes'],
            run_dir=str(out), reused=cached))
        runner.atomic_json(work / 'pretrain_followup_summary.json', dict(status='running', rows=rows, pretraining=pretraining))
        progress()

    try:
        # Validate all immutable references before new GPU work.
        old_records = {}
        for config in controls:
            matches = [r for r in transfer['matched_controls'] if r['config']['name'] == config['name']
                       and r['config']['seed'] == 42 and r['config']['budget'] == config['budget']]
            assert len(matches) == 1, 'Matched public LR0.001 reference missing'
            assert teacher_lab.settings(matches[0]['config']) == teacher_lab.settings(config)
            fine_tune(config, 'control', 'public', cached=True)
        for config in old_plans:
            current = config
            progress()
            assert (work / 'pretraining' / config['name'] / 'metrics.json').exists()
            record = pretrain_lab.pretrain(work, config)
            finite_numbers(record)
            old_records[config['init']] = record
            for budget in BUDGETS:
                fine_tune(dict(controls[0], name='Transfer_' + config['name'], budget=budget,
                    encoder_path=record['encoder_path']), 'domain', config['init'], 10, cached=True)
        for config in scratch:
            fine_tune(config, 'scratch', 'random')
        for config in longer_plans:
            current = config
            progress()
            longer = pretrain_lab.pretrain(work, config)
            old = old_records[config['init']]
            check_pair(old, longer)
            for record in [old, longer]:
                pretraining.append({key: record[key] for key in ['config', 'best_validation', 'selected_epoch',
                    'epochs_run', 'encoder_sha256', 'initial_encoder_state_sha256', 'final_encoder_state_sha256']})
            for budget in BUDGETS:
                fine_tune(dict(controls[0], name='Transfer_' + config['name'], budget=budget,
                    encoder_path=longer['encoder_path']), 'domain', config['init'], 30)
        summary = summarize(rows, pretraining)
        summary['identity'] = identity
        runner.atomic_json(work / 'pretrain_followup_summary.json', summary)
        current = None
        progress('stage_complete')
        print('PRETRAIN_FOLLOWUP_STAGE_COMPLETE', json.dumps(summary, ensure_ascii=False), flush=True)
        return summary
    except Exception as error:
        failure = dict(error_type=type(error).__name__, error=str(error))
        runner.atomic_json(work / 'pretrain_followup_summary.json', dict(status='failed',
            current=current, rows=rows, pretraining=pretraining, identity=identity, **failure))
        progress('failed', **failure)
        raise


def self_check():
    selected = dict(name='T_refined_bn1_cosine_lr0.001', model='M2', seed=42, budget=200,
        lr=.001, tap='refined', bn_freeze=True, bn_affine_freeze=False, schedule='cosine',
        freeze='none', batch=128)
    historical = [dict(name=f'P_domain_{init}', objective='domain', init=init, seed=42,
        epochs=10, batch=512, lr=.001, tap='pooled') for init in INITS]
    scratch, old, longer, controls = followup_plan(selected, historical)
    assert selected['tap'] == 'refined' and historical == old
    assert all(c['model'] == 'M1' and not c.get('encoder_path') and c['batch'] == 256 for c in scratch)
    assert [(c['budget'], c['bn_freeze']) for c in scratch] == [(n, b) for b in [True, False] for n in BUDGETS]
    assert [c['name'] for c in longer] == ['Longer_P_domain_public', 'Longer_P_domain_random']
    assert all(c['epochs'] == 30 for c in longer) and all(c['epochs'] == 10 for c in historical)
    rows = [dict(kind='scratch', init='random', epochs=0, budget=c['budget'], bn_freeze=c['bn_freeze'],
        config=c, val=dict(macro_f1=.70 if c['bn_freeze'] else .75)) for c in scratch]
    rows += [dict(kind='control', init='public', epochs=0, budget=c['budget'], bn_freeze=True,
        config=c, val=dict(macro_f1=.8)) for c in controls]
    rows += [dict(kind='domain', init=init, epochs=epochs, budget=n, bn_freeze=True,
        config=dict(name='example'), val=dict(macro_f1=.82 if epochs == 10 else .84))
        for init in INITS for epochs in [10, 30] for n in BUDGETS]
    summary = summarize(rows, [])
    assert all(abs(g['thirty_minus_ten'] - .02) < 1e-12 for g in summary['matched_gains'])
    assert abs(summary['matched_gains'][2]['ten_minus_control'] - .12) < 1e-12
    assert all(abs(g['update_minus_frozen'] - .05) < 1e-12 for g in summary['scratch_bn_effect'])
    for bad_rows in [rows[:-1], rows + rows[:1], [dict(rows[0], val=dict(macro_f1=float('nan'))), *rows[1:]]]:
        try:
            summarize(bad_rows, [])
        except (AssertionError, RuntimeError):
            pass
        else:
            raise AssertionError('Missing/duplicate/nonfinite comparison accepted')
    location = Path(__file__).parent / 'expanded_results/pretraining'
    for init in INITS:
        record = json.loads((location / f'P_domain_{init}/metrics.json').read_text())
        fake = json.loads(json.dumps(record))
        fake['config'].update(name='Longer_' + fake['config']['name'], epochs=30)
        fake['epochs_run'] = 30
        check_pair(record, fake)
        fake['initial_encoder_state_sha256'] = 'changed'
        try:
            check_pair(record, fake)
        except AssertionError:
            pass
        else:
            raise AssertionError('Unmatched initial weights accepted')
    print('PASS: immutable plans, BN controls, complete matched gains, paired initial/source identity, nonfinite rejection; stdlib only')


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
