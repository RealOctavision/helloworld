"""Keep 75% or 50% of selected flows clean; reuse the saved jitter5 counterparts."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import time
import numpy as np

from run_pretrain_followup import finite_numbers
from run_size_augmentation import VARIANTS


def mixed_data(clean, jitter, count):
    assert count in [50, 100] and set(clean) == set(jitter)
    assert clean['X'].shape == jitter['X'].shape and clean['X'].shape[1:] == (3, 30)
    assert all(np.array_equal(clean[k], jitter[k]) for k in clean if k != 'X')
    assert np.array_equal(clean['X'][:, :2], jitter['X'][:, :2])
    assert not jitter['X'].transpose(0, 2, 1)[clean['X'][:, 1] == 0].any()
    rng, mask = np.random.default_rng(20261002), np.zeros(len(clean['X']), dtype=bool)
    for label in np.unique(clean['y']):
        selected = np.flatnonzero(clean['y'] == label)[:200]
        assert len(selected) == 200
        mask[rng.permutation(selected)[:count]] = True
        assert mask[selected].sum() == count
    result = {k: v.copy() for k,v in clean.items()}
    result['X'][mask] = jitter['X'][mask]
    assert np.array_equal(result['X'][~mask], clean['X'][~mask])
    assert np.array_equal(result['X'][mask], jitter['X'][mask])
    assert all(np.array_equal(result[k], clean[k]) for k in clean if k != 'X')
    return result, mask


def main(root):
    import torch
    import runner, teacher_lab, generalization_lab, pretrain_lab

    root = root.resolve()
    read = lambda p: json.loads(p.read_text())
    source, report = root / 'size_augmentation', root / 'size_mixture'
    prior, prior_plan = read(source / 'summary.json'), read(source / 'plan.json')
    assert prior['status'] == 'stage_complete'
    assert torch.cuda.is_available() and 'A100' in torch.cuda.get_device_name(0)
    assert prior_plan['versions']['torch'] == torch.__version__
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    manifest = read(source / 'clean/data_manifest.json')
    runner.legacy.CLASSES = manifest['classes']
    runner.legacy.CHECKPOINT = root / 'expanded/30pktTCNET_256_CESNET_QUIC22_Week46_Domains.pth'
    arrays, anchors = {}, {}
    for role in ['clean', 'jitter5']:
        directory = source / role
        config = next(r['config'] for r in prior['rows'] if r['role'] == role)
        anchors[role] = teacher_lab.train_one(directory, config)  # Immutable cache validation only.
        expected = read(directory / 'data_manifest.json')['artifacts']
        for name in ['train_seed42.npz', 'validation.npz']:
            assert runner.legacy.digest(directory / name) == expected[name]
        with np.load(directory / 'train_seed42.npz', allow_pickle=False) as archive:
            arrays[role] = dict(archive)
    clean = arrays['clean']
    assert len(np.unique(clean['y'])) == 20 and np.char.startswith(clean['date'], '202501').all()
    with np.load(source / 'clean/validation.npz', allow_pickle=False) as archive:
        validation = dict(archive)
    assert np.char.startswith(validation['date'], '202502').all()
    assert not set(clean['id'].tolist()) & set(validation['id'].tolist())
    march = root / 'evaluation/evaluation_202503.npz'
    assert runner.legacy.digest(march) == prior_plan['march_sha256']
    report.mkdir(exist_ok=True)
    plan = dict(augmented_per_class=[50,100], total_per_class=200, mask_seed=20261002,
        mixture='Replace a nested stratified subset with its exact saved jitter5 flow; no duplicate or extra training rows',
        source_sha256={Path(p).name:runner.legacy.digest(p) for p in
            [__file__, teacher_lab.__file__, runner.__file__, runner.legacy.__file__, generalization_lab.__file__,
             pretrain_lab.__file__, __import__('run_size_augmentation').__file__, __import__('run_pretrain_followup').__file__]},
        input_sha256={str(p.relative_to(root)):runner.legacy.digest(p) for p in
            [source/'plan.json',source/'summary.json',source/'clean/train_seed42.npz',source/'jitter5/train_seed42.npz',
             source/'clean/validation.npz',march]},
        checkpoint_selection='Clean February macro-F1, tie break CE',
        comparisons='Existing same-VM clean and all-flow jitter5 controls; fresh partial-jitter fits; original helpers unchanged',
        limit='Adaptive two-arm seed42 probe after observing clean loss. March is an already-seen reference, not independent testing.')
    if (report/'plan.json').exists():
        assert read(report/'plan.json') == plan
    else:
        runner.atomic_json(report/'plan.json',plan)
    rows = []
    try:
        for count in plan['augmented_per_class']:
            work = report / f'jitter{count}_of200'
            work.mkdir(exist_ok=True)
            data, mask = mixed_data(clean, arrays['jitter5'], count)
            train_path = work/'train_seed42.npz'
            if train_path.exists():
                with np.load(train_path, allow_pickle=False) as old:
                    assert set(old.files) == set(data) and all(np.array_equal(old[k],v) for k,v in data.items())
            else:
                np.savez_compressed(train_path,**data)
            if not (work/'validation.npz').exists():
                shutil.copyfile(source/'clean/validation.npz',work/'validation.npz')
            assert runner.legacy.digest(work/'validation.npz') == manifest['artifacts']['validation.npz']
            derived = dict(classes=manifest['classes'], codes=manifest['codes'], augmented_per_class=count,
                total_per_class=200, mask_sha256=hashlib.sha256(mask.tobytes()).hexdigest(),
                changed_rows=int(np.any(data['X'] != clean['X'],axis=(1,2)).sum()),
                artifacts={p.name:runner.legacy.digest(p) for p in [train_path,work/'validation.npz']})
            if (work/'data_manifest.json').exists():
                assert read(work/'data_manifest.json') == derived
            else:
                runner.atomic_json(work/'data_manifest.json',derived)
            config = dict(anchors['clean']['config'],name=f'SIZE_mix{count}of200_Transfer_P_domain_public')
            runner.atomic_json(report/'progress.json',dict(status='running',current=config,completed=len(rows),updated_unix=time.time()))
            record = teacher_lab.train_one(work,config)
            assert record['initial_sha256'] == anchors['clean']['initial_sha256']
            finite_numbers(record)
            out = runner.output_dir(work,config)
            with (out/'history.csv').open(newline='') as stream:
                finite_numbers([{k:float(v) for k,v in row.items()} for row in csv.DictReader(stream)])
            pretrain_lab.finite_state(torch.load(out/'best.pt',weights_only=True,map_location='cpu'))
            model, loaded, _ = generalization_lab.load_run(work,out,'cuda')
            february = {v:runner.metrics(validation['y'],generalization_lab.scores(model,validation['X'],loaded,'cuda',v).argmax(1).numpy()) for v in VARIANTS}
            assert abs(february['baseline']['macro_f1']-record['val']['macro_f1']) < 1e-12
            del model
            torch.cuda.empty_cache()
            reference = generalization_lab.evaluate(work,out,march,variants=VARIANTS,save_predictions=False)
            row = dict(augmented_per_class=count,config=config,run_dir=str(out),checkpoint_sha256=record['checkpoint_sha256'],
                february=february,march_reference={v:reference[v]['metrics']['natural'] for v in VARIANTS})
            finite_numbers(row)
            rows.append(row)
            runner.atomic_json(report/'summary.json',dict(status='running',rows=rows,plan=plan))
            print('SIZE_MIXTURE_RESULT',json.dumps(dict(augmented_per_class=count,february={v:february[v]['macro_f1'] for v in VARIANTS})),flush=True)
        for row in rows:
            row['february_vs_clean_pp']={v:100*(row['february'][v]['macro_f1']-prior['rows'][0]['february'][v]['macro_f1']) for v in VARIANTS}
        runner.atomic_json(report/'summary.json',dict(status='stage_complete',rows=rows,plan=plan,controls=prior['rows']))
        runner.atomic_json(report/'progress.json',dict(status='stage_complete',completed=len(rows)))
        print('SIZE_MIXTURE_COMPLETE',flush=True)
    except Exception as error:
        runner.atomic_json(report/'summary.json',dict(status='failed',rows=rows,plan=plan,error=str(error)))
        raise


def self_check():
    from run_size_augmentation import scale_flows
    x=np.zeros((900,3,30),dtype=np.int32)
    x[:,1,:3]=[1,-1,1]
    x[:,2,:3]=[100,500,1000]
    clean=dict(X=x,y=np.repeat(np.arange(3),300),id=np.arange(900),date=np.full(900,'20250101'))
    jitter={k:v.copy() for k,v in clean.items()}
    jitter['X']=scale_flows(x,np.full(900,1.04,dtype=np.float32))
    a,m50=mixed_data(clean,jitter,50); b,m100=mixed_data(clean,jitter,100)
    assert m50.sum()==150 and m100.sum()==300 and (m50 <= m100).all()
    for label in range(3):
        assert not m100[label*300+200:(label+1)*300].any()
    assert np.array_equal(a['X'][m50],b['X'][m50]) and not x[:,0].any()
    bad={k:v.copy() for k,v in jitter.items()}; bad['id'][0]=-1
    try:
        mixed_data(clean,bad,50)
    except AssertionError:
        pass
    else:
        raise AssertionError('Mismatched flow identity accepted')
    print('PASS: exact per-class ratios, nested masks, unchanged extra rows/IPT/DIR/padding/IDs/labels/dates')


if __name__ == '__main__':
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
