"""Continue from the completed teacher screen using February-only decisions."""
import argparse
import json
from pathlib import Path
import shutil
import time

import torch
import pretrain_lab
import runner
import run_loop


def main(root):
    work = root / 'expanded'
    summary = json.loads((root / 'teacher/teacher_summary.json').read_text())
    assert summary['status'] == 'stage_complete'
    selected = summary['selected']['config']
    shutil.copy2(root / 'teacher/teacher_summary.json', work / 'teacher_summary.json')
    weight = '30pktTCNET_256_CESNET_QUIC22_Week46_Domains.pth'
    shutil.copy2(root / 'teacher' / weight, work / weight)
    manifest = json.loads((work / 'data_manifest.json').read_text())
    runner.legacy.CLASSES = manifest['classes']
    runner.legacy.CHECKPOINT = work / weight
    for name, sha in manifest['artifacts'].items():
        assert runner.legacy.digest(work / name) == sha, name
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert torch.cuda.is_available() and 'A100' in torch.cuda.get_device_name(0)

    # Screen both larger label budgets before repeating the winner.
    scales = [dict(selected, name='Scale_' + selected['name'], budget=n, batch=256)
              for n in [200, 1000, 5000]]
    runner.atomic_json(work / 'scale_plan.json', dict(configs=scales,
        selection='February validation only; budgets use nested January source rows'))
    scale_rows = [dict(config=c, val=run_loop.run(work, c)['val']) for c in scales]
    runner.atomic_json(work / 'scale_summary.json', dict(status='screen_complete', rows=scale_rows))

    # Equal historical data/epoch budget for public continuation and random start.
    plans = [dict(name=f'P_{objective}_{init}', objective=objective, init=init,
                  seed=42, epochs=10, batch=512, lr=.001, tap='pooled')
             for objective in ['domain', 'masked'] for init in ['public', 'random']]
    runner.atomic_json(work / 'pretrain_plan.json', dict(configs=plans,
        selection='Historical validation objective only; downstream February used only for transfer'))
    rows = []
    for plan in plans:
        runner.atomic_json(work / 'progress.json', dict(status='running', stage='pretraining',
                           current=plan, updated_unix=time.time()))
        pretrained = pretrain_lab.pretrain(work, plan)
        for budget in [200, 1000]:
            config = dict(selected, name='Transfer_' + plan['name'], tap='pooled',
                          encoder_path=pretrained['encoder_path'], budget=budget, batch=256)
            record = run_loop.run(work, config)
            rows.append(dict(pretraining=plan, config=config, val=record['val']))
        runner.atomic_json(work / 'transfer_screen.json', dict(status='running', rows=rows))
    # A matched pooled public control isolates representation pretraining effects.
    controls = [dict(selected, name='Transfer_public_control', tap='pooled', budget=n, batch=256)
                for n in [200, 1000]]
    baselines = [dict(config=c, val=run_loop.run(work, c)['val']) for c in controls]
    control = controls[0]
    strongest = max((row for row in rows if row['config']['budget'] == 200),
                    key=lambda row: row['val']['macro_f1'])
    confirm = [control, strongest['config']]
    runner.atomic_json(work / 'transfer_confirmation_plan.json', dict(configs=confirm,
        reason='Confirm strongest February transfer against matched public initialization'))
    for config in confirm:
        for seed in [43, 44]:
            run_loop.run(work, dict(config, seed=seed))
    runner.atomic_json(work / 'transfer_summary.json', dict(status='stage_complete', rows=rows,
        matched_controls=baselines, confirmed=confirm,
        repeat_scope='Three downstream seeds; pretraining encoder is fixed at seed42'))
    runner.atomic_json(work / 'progress.json', dict(status='transfer_stage_complete',
        next_stage='student_architecture_input_and_distillation', updated_unix=time.time()))
    print('TRANSFER_STAGE_COMPLETE', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    main(parser.parse_args().root)
