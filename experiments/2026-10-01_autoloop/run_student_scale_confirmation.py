"""Matched n5000 CE/KD on three seeds, including fixed SIZE stress."""
import argparse
import csv
import json
from pathlib import Path
import statistics
import time
import numpy as np

from run_pretrain_followup import finite_numbers
from run_student_followup import configuration, paired_gain


def configs_for(selected, teacher, seed, alpha):
    assert teacher['config']['seed']==seed and teacher['config']['budget']==5000
    return [configuration(selected,seed=seed,budget=5000),
            configuration(selected,'public5000',teacher,seed=seed,budget=5000,alpha=alpha)]


def main(root):
    import torch
    import runner, student_lab, teacher_lab, pretrain_lab, generalization_lab
    import run_scale_confirmation, run_student_stage

    root=root.resolve(); work=root/'expanded'; report=root/'student_scale_confirmation'
    read=lambda p:json.loads(p.read_text())
    previous,base,scale=[read(work/name) for name in ['student_followup_summary.json','student_summary.json','scale_confirmation_summary.json']]
    assert all(x['status']=='stage_complete' for x in [previous,base,scale])
    alpha=previous['selected']['alpha']
    assert alpha==.5
    manifest=read(work/'data_manifest.json')
    run_scale_confirmation.check_data_contract(manifest)
    runner.legacy.CLASSES=manifest['classes']
    runner.legacy.CHECKPOINT=work/'30pktTCNET_256_CESNET_QUIC22_Week46_Domains.pth'
    assert runner.legacy.digest(runner.legacy.CHECKPOINT)==teacher_lab.PUBLIC_SHA256
    hashes={name:runner.legacy.digest(work/name) for name in ['validation.npz',*[f'train_seed{s}.npz' for s in [42,43,44]]]}
    assert all(sha==manifest['artifacts'][name] for name,sha in hashes.items())
    assert torch.cuda.is_available() and 'A100' in torch.cuda.get_device_name(0)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    configs=[]
    for seed in [42,43,44]:
        matches=[r for r in scale['rows'] if r['config']['seed']==seed and r['config']['budget']==5000]
        assert len(matches)==1
        teacher=run_student_stage.teacher_run(work,matches[0]['config'])
        configs += [student_lab.settings(c) for c in configs_for(base['selected'],teacher,seed,alpha)]
    assert all((runner.output_dir(work,c)/'metrics.json').exists() for c in configs[:2]), 'Reuse both seed42 fits'
    plan=dict(configs=configs,seeds=[42,43,44],new_run_limit=4,cached_seed42=True,
        data_sha256=hashes,variants=['baseline','size0.95','size1.05'],
        source_sha256={Path(p).name:runner.legacy.digest(p) for p in
            [__file__,student_lab.__file__,teacher_lab.__file__,runner.__file__,runner.legacy.__file__,
             pretrain_lab.__file__,generalization_lab.__file__,run_student_stage.__file__,
             __import__('run_student_followup').__file__,__import__('run_pretrain_followup').__file__]},
        input_sha256={name:runner.legacy.digest(work/name) for name in ['student_followup_summary.json','student_summary.json','scale_confirmation_summary.json']},
        selection='Existing selected width2/batch128/lr.003/tau2/alpha.5; February checkpoint selection only; stress is diagnostic',
        limit='Three downstream seeds; teachers use matched seed and same5000 labeled rows/class. No extra teacher-label advantage. Repeated February exploratory comparison.')
    report.mkdir(exist_ok=True)
    if (report/'plan.json').exists():
        assert read(report/'plan.json')==plan, 'Confirmation identity changed'
    else:
        runner.atomic_json(report/'plan.json',plan)
    with np.load(work/'validation.npz',allow_pickle=False) as a:
        val=dict(a)
    rows=[]; gains=[]; current=None
    try:
        for config in configs:
            current=config
            runner.atomic_json(report/'progress.json',dict(status='running',current=current,completed=len(rows),updated_unix=time.time()))
            record=student_lab.train_one(work,config)
            assert record['status']=='complete' and record['config']==config
            finite_numbers(record)
            out=runner.output_dir(work,config)
            with (out/'history.csv').open(newline='') as stream:
                finite_numbers([{k:float(v) for k,v in r.items()} for r in csv.DictReader(stream)])
            pretrain_lab.finite_state(torch.load(out/'best.pt',weights_only=True,map_location='cpu'))
            model,loaded,_=generalization_lab.load_run(work,out,'cuda')
            metrics={}; predictions=dict(id=val['id'],y=val['y'])
            for variant in plan['variants']:
                pred=generalization_lab.scores(model,val['X'],loaded,'cuda',variant).argmax(1).numpy()
                metrics[variant]=runner.metrics(val['y'],pred)
                predictions[variant]=pred
            assert metrics['baseline']['macro_f1']==record['val']['macro_f1']
            prediction_path=report/f'seed{config["seed"]}_{config["model"]}_predictions.npz'
            np.savez_compressed(prediction_path,**predictions)
            row=dict(config=config,val=record['val'],stress=metrics,initial_main_sha256=record['initial_main_sha256'],
                checkpoint_sha256=record['checkpoint_sha256'],run_dir=str(out),epochs_run=record['epochs_run'],
                optimization_seconds=record['optimization_seconds'],reused=config['seed']==42,
                predictions_sha256=runner.legacy.digest(prediction_path))
            finite_numbers(row); rows.append(row)
            if config['model']=='M5':
                gains.append(paired_gain(rows[-2],row))
            runner.atomic_json(report/'summary.json',dict(status='running',rows=rows,paired_gains=gains,plan=plan))
            print('STUDENT_SCALE_CONFIRMATION_RESULT',json.dumps(dict(seed=config['seed'],model=config['model'],
                f1={k:v['macro_f1'] for k,v in metrics.items()})),flush=True)
            del model
            torch.cuda.empty_cache()
        assert len(rows)==6 and len(gains)==3
        summary={}
        for variant in plan['variants']:
            groups={model:[r['stress'][variant]['macro_f1'] for r in rows if r['config']['model']==model] for model in ['M3','M5']}
            differences=[b-a for a,b in zip(groups['M3'],groups['M5'])]
            summary[variant]=dict(groups={k:dict(values=v,mean=statistics.mean(v),sd=statistics.stdev(v)) for k,v in groups.items()},
                paired_gain=dict(values=differences,mean=statistics.mean(differences),sd=statistics.stdev(differences),all_positive=all(x>0 for x in differences)))
        runner.atomic_json(report/'summary.json',dict(status='stage_complete',rows=rows,paired_gains=gains,plan=plan,conditions=summary))
        runner.atomic_json(report/'progress.json',dict(status='stage_complete',completed=6))
        print('STUDENT_SCALE_CONFIRMATION_COMPLETE',json.dumps(summary),flush=True)
    except Exception as error:
        runner.atomic_json(report/'summary.json',dict(status='failed',rows=rows,current=current,plan=plan,error=str(error)))
        raise


def self_check():
    import student_lab
    root=Path(__file__).parent/'current_runtime_results/expanded'
    read=lambda p:json.loads(p.read_text())
    original=read(root/'student_summary.json')
    followup=read(root/'student_followup_summary.json')
    scale=read(root/'scale_confirmation_summary.json')
    teacher=next(r for r in scale['rows'] if r['config']['seed']==42 and r['config']['budget']==5000)
    teacher=dict(config=teacher['config'],path=teacher['run_dir']+'/best.pt',sha256=teacher['checkpoint_sha256'])
    configs=[student_lab.settings(c) for c in configs_for(original['selected'],teacher,42,followup['selected']['alpha'])]
    for config in configs:
        saved=read(root/'runs/seed42_n5000'/config['name']/'metrics.json')
        assert config==saved['config'], 'Changed the existing seed42 condition'
    assert len({(c['model'],c['name']) for c in configs})==2
    assert json.loads(json.dumps(configs))==configs
    try:
        configs_for(original['selected'],teacher,43,.5)
    except AssertionError:
        pass
    else:
        raise AssertionError('Mismatched teacher seed accepted')
    print('PASS: actual saved seed42 CE/KD configs unchanged, distinct paths, JSON roundtrip and matched teacher seeds')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path)
    parser.add_argument('--self-check',action='store_true')
    args=parser.parse_args()
    if args.self_check:
        self_check()
    elif args.root is None:
        parser.error('--root required')
    else:
        main(args.root)
