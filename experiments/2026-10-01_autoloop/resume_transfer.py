"""Resume immutable completed runs; record the numerical failure and a paired LR recovery."""
import argparse
import json
from pathlib import Path
import time

import torch
import pretrain_lab
import runner
import run_loop


def transfer_config(selected, plan, encoder, budget):
    config = dict(selected, name='Transfer_' + plan['name'], tap='pooled',
                  encoder_path=encoder, budget=budget, batch=256)
    if plan['name'] == 'P_masked_public' and budget == 1000:
        config.update(name=config['name'] + '_lr0.0003', lr=.0003)
    return config


def recovery_control(config):
    control = dict(config, name='Transfer_public_control_lr0.0003')
    control.pop('encoder_path')
    return control


def main(root):
    root = Path(root).resolve()
    work = root / 'expanded'
    summary = json.loads((root / 'teacher/teacher_summary.json').read_text())
    assert summary['status'] == 'stage_complete'
    selected = summary['selected']['config']
    manifest = json.loads((work / 'data_manifest.json').read_text())
    runner.legacy.CLASSES = manifest['classes']
    runner.legacy.CHECKPOINT = work / '30pktTCNET_256_CESNET_QUIC22_Week46_Domains.pth'
    for name, sha in manifest['artifacts'].items():
        assert runner.legacy.digest(work / name) == sha, name
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert torch.cuda.is_available() and 'A100' in torch.cuda.get_device_name(0)

    failed_dir = work / 'runs/seed42_n1000/Transfer_P_masked_public'
    assert (failed_dir / 'config.json').exists() and not (failed_dir / 'metrics.json').exists()
    failed = dict(status='failed', config=json.loads((failed_dir / 'config.json').read_text()),
                  run_dir=str(failed_dir), error='Nonfinite training objective',
                  last_logged_epoch=40, saved_checkpoint_sha256=runner.legacy.digest(failed_dir / 'best.pt'),
                  mechanism='GeM FP32 underflow is supported by isolated gradient checks; terminal batch unavailable',
                  recovery='Fresh lower-LR run from the same encoder, with a matched public control; failed artifacts preserved')
    runner.atomic_json(work / 'transfer_recovery_plan.json', dict(failed_trial=failed,
        driver_sha256=runner.legacy.digest(__file__), selection='February validation only'))

    # Reuse exactly the immutable seed42 scale runs and historical encoders.
    plans = json.loads((work / 'pretrain_plan.json').read_text())['configs']
    rows = []
    recovered = None
    for plan in plans:
        runner.atomic_json(work / 'progress.json', dict(status='running', stage='pretraining',
                           current=plan, updated_unix=time.time()))
        pretrained = pretrain_lab.pretrain(work, plan)
        for budget in [200, 1000]:
            config = transfer_config(selected, plan, pretrained['encoder_path'], budget)
            record = run_loop.run(work, config)
            row = dict(pretraining=plan, config=config, val=record['val'])
            if config['name'].endswith('_lr0.0003'):
                recovered = config
                row['recovery_of'] = failed['run_dir']
                row['matched_control_name'] = 'Transfer_public_control_lr0.0003'
            else:
                row['matched_control_name'] = 'Transfer_public_control'
            rows.append(row)
        runner.atomic_json(work / 'transfer_screen.json', dict(status='running', rows=rows,
                           failed_trials=[failed]))
    controls = [dict(selected, name='Transfer_public_control', tap='pooled', budget=n, batch=256)
                for n in [200, 1000]]
    assert recovered is not None
    controls.append(recovery_control(recovered))
    baselines = [dict(config=c, val=run_loop.run(work, c)['val']) for c in controls]
    strongest = max((row for row in rows if row['config']['budget'] == 200),
                    key=lambda row: row['val']['macro_f1'])
    confirm = [controls[0], strongest['config']]
    runner.atomic_json(work / 'transfer_confirmation_plan.json', dict(configs=confirm,
        reason='Confirm strongest February transfer against matched public initialization'))
    for config in confirm:
        for seed in [43, 44]:
            run_loop.run(work, dict(config, seed=seed))
    runner.atomic_json(work / 'transfer_summary.json', dict(status='stage_complete', rows=rows,
        matched_controls=baselines, confirmed=confirm, failed_trials=[failed],
        recovery_note='Masked/public1000 uses LR0.0003 and its corresponding public control; other rows use LR0.001',
        repeat_scope='Three downstream seeds; pretraining encoder is fixed at seed42'))
    runner.atomic_json(work / 'progress.json', dict(status='transfer_stage_complete',
        next_stage='student_architecture_input_and_distillation', updated_unix=time.time()))
    print('TRANSFER_RECOVERY_STAGE_COMPLETE', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    main(parser.parse_args().root)
