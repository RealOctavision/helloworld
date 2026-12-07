"""Repeat the fixed 25% SIZE mixture against clean teachers on seeds43/44."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import statistics
import numpy as np

from run_size_augmentation import scale_flows, AUGMENTATION_SEED, VARIANTS
from run_size_mixture import mixed_data
from run_pretrain_followup import finite_numbers


def mixture(raw):
    factors = np.random.default_rng(AUGMENTATION_SEED).uniform(.95, 1.05, len(raw['X'])).astype(np.float32)
    jitter = dict(raw, X=scale_flows(raw['X'], factors))
    return mixed_data(raw, jitter, 50)


def main(root):
    import torch
    import runner, teacher_lab, pretrain_lab, generalization_lab as g
    root = root.resolve(); source = root/'expanded'; report = root/'size_mixture_confirmation'
    read = lambda p: json.loads(p.read_text())
    prior = read(root/'size_mixture/summary.json')
    assert prior['status'] == 'stage_complete'
    clean42 = next(r for r in prior['controls'] if r['role'] == 'clean')
    mix42 = next(r for r in prior['rows'] if r['augmented_per_class'] == 50)
    assert clean42['config']['seed'] == mix42['config']['seed'] == 42
    assert dict(clean42['config'], name=mix42['config']['name']) == mix42['config']
    manifest = read(source/'data_manifest.json')
    runner.legacy.CLASSES = manifest['classes']
    runner.legacy.CHECKPOINT = source/'30pktTCNET_256_CESNET_QUIC22_Week46_Domains.pth'
    assert runner.legacy.digest(runner.legacy.CHECKPOINT) == teacher_lab.PUBLIC_SHA256
    files = [source/f'train_seed{s}.npz' for s in [43,44]] + [source/'validation.npz']
    assert all(runner.legacy.digest(p) == manifest['artifacts'][p.name] for p in files)
    march = root/'evaluation/evaluation_202503.npz'
    assert runner.legacy.digest(march) == prior['plan']['input_sha256']['evaluation/evaluation_202503.npz']
    assert torch.cuda.is_available() and 'A100' in torch.cuda.get_device_name(0)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    plan = dict(seeds=[42,43,44], budget=200, augmented_per_class=50, new_run_limit=4,
        config=clean42['config'], selection='Clean February macro-F1; fixed25% mixture after seed42 screen',
        variants=VARIANTS, augmentation_seed=AUGMENTATION_SEED, mask_seed=20261002,
        source_sha256={Path(p).name:runner.legacy.digest(p) for p in [__file__,runner.__file__,runner.legacy.__file__,
            teacher_lab.__file__,pretrain_lab.__file__,g.__file__,__import__('run_size_mixture').__file__,
            __import__('run_size_augmentation').__file__,__import__('run_pretrain_followup').__file__]},
        input_sha256={str(p.relative_to(root)):runner.legacy.digest(p) for p in
            files + [march,root/'size_mixture/summary.json',Path(clean42['config']['encoder_path'])]},
        limit='Three downstream subset/initialization seeds; shared pretrained encoder. Fixed augmentation/mask RNG. Seed42 reused; February and March previously observed, not independent testing.')
    report.mkdir(exist_ok=True)
    if (report/'plan.json').exists():
        assert read(report/'plan.json') == plan
    else:
        runner.atomic_json(report/'plan.json',plan)
    with np.load(source/'validation.npz',allow_pickle=False) as a:
        val = dict(a)
    assert np.char.startswith(val['date'],'202502').all()
    rows=[]
    for role, old, directory in [('clean',clean42,root/'size_augmentation/clean'),
                                  ('mix25',mix42,root/'size_mixture/jitter50_of200')]:
        cached = teacher_lab.train_one(directory,old['config'])
        assert cached['checkpoint_sha256'] == old['checkpoint_sha256']
        rows.append(dict(seed=42,role=role,config=old['config'],reused=True,
            checkpoint_sha256=cached['checkpoint_sha256'],initial_sha256=cached['initial_sha256'],
            run_dir=str(runner.output_dir(directory,old['config'])),
            february=old['february'],march_reference=old['march_reference']))
    try:
        for seed in [43,44]:
            with np.load(source/f'train_seed{seed}.npz',allow_pickle=False) as a:
                raw = dict(a)
            assert np.char.startswith(raw['date'],'202501').all()
            assert len(np.unique(raw['id'])) == len(raw['id']) and not set(raw['id']) & set(val['id'])
            augmented, mask = mixture(raw)
            initial = None
            for role, data in [('clean',raw),('mix25',augmented)]:
                work=report/f'seed{seed}'/role; work.mkdir(parents=True,exist_ok=True)
                train=work/f'train_seed{seed}.npz'
                if train.exists():
                    with np.load(train,allow_pickle=False) as a:
                        assert set(a.files)==set(data) and all(np.array_equal(a[k],v) for k,v in data.items())
                elif role=='clean':
                    shutil.copyfile(source/train.name,train)
                else:
                    np.savez_compressed(train,**data)
                if not (work/'validation.npz').exists():
                    shutil.copyfile(source/'validation.npz',work/'validation.npz')
                assert runner.legacy.digest(work/'validation.npz')==manifest['artifacts']['validation.npz']
                derived=dict(classes=manifest['classes'],codes=manifest['codes'],role=role,seed=seed,
                    artifacts={p.name:runner.legacy.digest(p) for p in [train,work/'validation.npz']},
                    mask_sha256=hashlib.sha256(mask.tobytes()).hexdigest(),
                    original_sha256=manifest['artifacts'][train.name])
                if (work/'data_manifest.json').exists():
                    assert read(work/'data_manifest.json')==derived
                else:
                    runner.atomic_json(work/'data_manifest.json',derived)
                config=dict((clean42 if role=='clean' else mix42)['config'],seed=seed)
                runner.atomic_json(report/'progress.json',dict(status='running',current=config,completed=len(rows)))
                record=teacher_lab.train_one(work,config); finite_numbers(record)
                if role=='clean':
                    initial=record['initial_sha256']
                assert record['initial_sha256']==initial
                out=runner.output_dir(work,config)
                with (out/'history.csv').open(newline='') as f:
                    finite_numbers([{k:float(v) for k,v in r.items()} for r in csv.DictReader(f)])
                pretrain_lab.finite_state(torch.load(out/'best.pt',weights_only=True,map_location='cpu'))
                model,loaded,_=g.load_run(work,out,'cuda')
                predictions={v:g.scores(model,val['X'],loaded,'cuda',v).argmax(1).numpy() for v in VARIANTS}
                february={v:runner.metrics(val['y'],predictions[v]) for v in VARIANTS}
                assert february['baseline']['macro_f1']==record['val']['macro_f1']
                np.savez_compressed(out/'february_predictions.npz',id=val['id'],y=val['y'],**predictions)
                del model
                torch.cuda.empty_cache()
                ref=g.evaluate(work,out,march,variants=VARIANTS,save_predictions=False)
                row=dict(seed=seed,role=role,config=config,reused=False,run_dir=str(out),
                    checkpoint_sha256=record['checkpoint_sha256'],initial_sha256=initial,february=february,
                    march_reference={v:ref[v]['metrics']['natural'] for v in VARIANTS})
                finite_numbers(row); rows.append(row)
                runner.atomic_json(report/'summary.json',dict(status='running',rows=rows,plan=plan))
                print('SIZE_CONFIRMATION_RESULT',json.dumps(dict(seed=seed,role=role,
                    february={v:february[v]['macro_f1'] for v in VARIANTS})),flush=True)
        comparisons={}
        for period in ['february','march_reference']:
            comparisons[period]={}
            for variant in VARIANTS:
                scores={role:[r[period][variant]['macro_f1'] for r in rows if r['role']==role] for role in ['clean','mix25']}
                gain=[b-a for a,b in zip(scores['clean'],scores['mix25'])]
                comparisons[period][variant]=dict(groups={k:dict(values=v,mean=statistics.mean(v),sd=statistics.stdev(v)) for k,v in scores.items()},
                    paired_gain=dict(values=gain,mean=statistics.mean(gain),sd=statistics.stdev(gain)))
        assert len(rows)==6
        runner.atomic_json(report/'summary.json',dict(status='stage_complete',rows=rows,plan=plan,comparisons=comparisons))
        runner.atomic_json(report/'progress.json',dict(status='stage_complete',completed=6))
        print('SIZE_CONFIRMATION_COMPLETE',json.dumps(comparisons),flush=True)
    except Exception as error:
        runner.atomic_json(report/'summary.json',dict(status='failed',rows=rows,plan=plan,error=str(error)))
        raise


def self_check():
    root=Path(__file__).parent
    with np.load(root/'data/train_seed42.npz',allow_pickle=False) as a:
        raw=dict(a)
    data,mask=mixture(raw)
    expected=json.loads((root/'current_runtime_results/size_mixture/jitter50_of200/data_manifest.json').read_text())
    assert hashlib.sha256(mask.tobytes()).hexdigest()==expected['mask_sha256']
    assert int(np.any(data['X']!=raw['X'],axis=(1,2)).sum())==expected['changed_rows']
    for label in np.unique(raw['y']):
        assert mask[np.flatnonzero(raw['y']==label)[:200]].sum()==50
    assert all(np.array_equal(data[k],raw[k]) for k in raw if k!='X')
    assert np.array_equal(data['X'][~mask],raw['X'][~mask])
    assert np.array_equal(data['X'][:,:2],raw['X'][:,:2])
    assert np.array_equal(mixture(raw)[0]['X'],data['X'])
    print('PASS: saved seed42 mask/change count reproduced;50/class, unchanged IDs/meta/IPT/DIR/other rows; deterministic')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path)
    p.add_argument('--self-check',action='store_true')
    args=p.parse_args()
    if args.self_check:
        self_check()
    elif args.root is None:
        p.error('--root required')
    else:
        main(args.root)
