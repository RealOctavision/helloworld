"""Fresh matched n5000 teachers: clean versus fixed 25% SIZE augmentation."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import numpy as np

from run_size_augmentation import scale_flows, AUGMENTATION_SEED, VARIANTS
from run_pretrain_followup import finite_numbers


def mixture(raw, budget=5000):
    assert budget > 0 and budget % 4 == 0
    factors = np.random.default_rng(AUGMENTATION_SEED).uniform(.95, 1.05, len(raw['X'])).astype(np.float32)
    jitter = scale_flows(raw['X'], factors)
    rng, mask = np.random.default_rng(20261002), np.zeros(len(raw['X']), dtype=bool)
    for label in np.unique(raw['y']):
        selected = np.flatnonzero(raw['y'] == label)[:budget]
        assert len(selected) == budget
        mask[rng.permutation(selected)[:budget // 4]] = True
        assert mask[selected].sum() == budget // 4
    result = dict(raw, X=raw['X'].copy())
    result['X'][mask] = jitter[mask]
    assert np.array_equal(result['X'][:, :2], raw['X'][:, :2])
    assert np.array_equal(result['X'][~mask], raw['X'][~mask])
    assert not result['X'].transpose(0, 2, 1)[raw['X'][:, 1] == 0].any()
    return result, mask


def main(root, seed):
    import torch
    import runner, teacher_lab, pretrain_lab, generalization_lab as g
    root = root.resolve(); source = root/'expanded'; report = root/'scaled_size_mixture'/f'seed{seed}'
    read = lambda p: json.loads(p.read_text())
    anchor_dir = source/f'runs/seed{seed}_n5000/Scale_T_refined_bn1_cosine_lr0.001'
    anchor = read(anchor_dir/'metrics.json')
    base = anchor['config']
    assert all(base[k] == v for k,v in dict(model='M2',seed=seed,budget=5000,tap='refined',
        batch=256,lr=.001,bn_freeze=True,bn_affine_freeze=False,schedule='cosine').items())
    assert not base.get('encoder_path')
    manifest = read(source/'data_manifest.json')
    runner.legacy.CLASSES = manifest['classes']
    runner.legacy.CHECKPOINT = source/'30pktTCNET_256_CESNET_QUIC22_Week46_Domains.pth'
    assert runner.legacy.digest(runner.legacy.CHECKPOINT) == teacher_lab.PUBLIC_SHA256
    assert teacher_lab.train_one(source,base)['checkpoint_sha256'] == anchor['checkpoint_sha256']
    files = [source/f'train_seed{seed}.npz',source/'validation.npz']
    assert all(runner.legacy.digest(p) == manifest['artifacts'][p.name] for p in files)
    march = root/'evaluation/evaluation_202503.npz'
    assert runner.legacy.digest(march) == '9b50d20ae650208b15ce52530c17aaff9bf72cc69578f4865d49c893a81dad56'
    assert torch.cuda.is_available() and 'A100' in torch.cuda.get_device_name(0)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    for key,module in [('teacher_lab',teacher_lab),('runner',runner),('legacy',runner.legacy)]:
        assert runner.legacy.digest(module.__file__) == anchor['source_hashes'][key]
    plan = dict(seed=seed,budget=5000,augmented_per_class=1250,new_run_limit=2,config=base,
        selection='Clean February macro-F1; fixed 25% SIZE mixture after n200 exploration',
        variants=VARIANTS,augmentation_seed=AUGMENTATION_SEED,mask_seed=20261002,
        source_sha256={Path(p).name:runner.legacy.digest(p) for p in [__file__,runner.__file__,runner.legacy.__file__,
            teacher_lab.__file__,pretrain_lab.__file__,g.__file__,__import__('run_size_augmentation').__file__,
            __import__('run_pretrain_followup').__file__]},
        input_sha256={str(p.relative_to(root)):runner.legacy.digest(p) for p in files+[march,anchor_dir/'metrics.json']},
        torch_version=torch.__version__,gpu=torch.cuda.get_device_name(0),
        limit='Fresh clean/mix pair, same initialization and rows. February and March previously observed; synthetic SIZE stress is not independent deployment testing.')
    report.mkdir(parents=True,exist_ok=True)
    if (report/'plan.json').exists():
        assert read(report/'plan.json') == plan
    else:
        runner.atomic_json(report/'plan.json',plan)
    with np.load(files[0],allow_pickle=False) as a:
        raw = dict(a)
    with np.load(files[1],allow_pickle=False) as a:
        val = dict(a)
    assert np.array_equal(np.bincount(raw['y']),[5000]*20)
    assert np.char.startswith(raw['date'],'202501').all() and np.char.startswith(val['date'],'202502').all()
    assert len(np.unique(raw['id'])) == len(raw['id']) and not set(raw['id']) & set(val['id'])
    augmented, mask = mixture(raw)
    rows = []
    try:
        for role,data in [('clean',raw),('mix25',augmented)]:
            work = report/role; work.mkdir(exist_ok=True)
            train = work/files[0].name
            if train.exists():
                with np.load(train,allow_pickle=False) as a:
                    assert set(a.files) == set(data) and all(np.array_equal(a[k],v) for k,v in data.items())
            elif role == 'clean':
                shutil.copyfile(files[0],train)
            else:
                np.savez_compressed(train,**data)
            if not (work/'validation.npz').exists():
                shutil.copyfile(files[1],work/'validation.npz')
            assert runner.legacy.digest(work/'validation.npz') == manifest['artifacts']['validation.npz']
            derived = dict(classes=manifest['classes'],codes=manifest['codes'],role=role,seed=seed,
                original_sha256=manifest['artifacts'][train.name],
                artifacts={p.name:runner.legacy.digest(p) for p in [train,work/'validation.npz']},
                mask_sha256=hashlib.sha256(mask.tobytes()).hexdigest(),
                selected_augmented_rows=int(mask.sum()) if role == 'mix25' else 0,
                changed_rows=int(np.any(data['X'] != raw['X'],axis=(1,2)).sum()))
            if (work/'data_manifest.json').exists():
                assert read(work/'data_manifest.json') == derived
            else:
                runner.atomic_json(work/'data_manifest.json',derived)
            config = dict(base,name=f'Scaled_SIZE_{role}')
            runner.atomic_json(report/'progress.json',dict(status='running',current=config,completed=len(rows)))
            record = teacher_lab.train_one(work,config); finite_numbers(record)
            assert record['initial_sha256'] == anchor['initial_sha256']
            out = runner.output_dir(work,config)
            with (out/'history.csv').open(newline='') as f:
                finite_numbers([{k:float(v) for k,v in r.items()} for r in csv.DictReader(f)])
            pretrain_lab.finite_state(torch.load(out/'best.pt',weights_only=True,map_location='cpu'))
            model,loaded,_ = g.load_run(work,out,'cuda')
            predictions = {v:g.scores(model,val['X'],loaded,'cuda',v).argmax(1).numpy() for v in VARIANTS}
            february = {v:runner.metrics(val['y'],predictions[v]) for v in VARIANTS}
            assert february['baseline']['macro_f1'] == record['val']['macro_f1']
            np.savez_compressed(out/'february_predictions.npz',id=val['id'],y=val['y'],**predictions)
            del model
            torch.cuda.empty_cache()
            ref = g.evaluate(work,out,march,variants=VARIANTS,save_predictions=False)
            row = dict(seed=seed,role=role,config=config,run_dir=str(out),
                checkpoint_sha256=record['checkpoint_sha256'],initial_sha256=record['initial_sha256'],
                february=february,march_reference={v:ref[v]['metrics']['natural'] for v in VARIANTS})
            finite_numbers(row); rows.append(row)
            runner.atomic_json(report/'summary.json',dict(status='running',rows=rows,plan=plan))
            print('SCALED_SIZE_RESULT',json.dumps(dict(seed=seed,role=role,
                february={v:february[v]['macro_f1'] for v in VARIANTS})),flush=True)
        gains = {p:{v:100*(rows[1][p][v]['macro_f1']-rows[0][p][v]['macro_f1']) for v in VARIANTS}
                 for p in ['february','march_reference']}
        runner.atomic_json(report/'summary.json',dict(status='stage_complete',rows=rows,plan=plan,gain_pp=gains))
        runner.atomic_json(report/'progress.json',dict(status='stage_complete',completed=2))
        print('SCALED_SIZE_COMPLETE',json.dumps(gains),flush=True)
    except Exception as error:
        runner.atomic_json(report/'summary.json',dict(status='failed',rows=rows,plan=plan,error=str(error)))
        raise


def self_check():
    from run_size_mixture_confirmation import mixture as old_mixture
    with np.load(Path(__file__).parent/'data/train_seed42.npz',allow_pickle=False) as a:
        raw = dict(a)
    small,small_mask = mixture(raw,200)
    old,old_mask = old_mixture(raw)
    assert np.array_equal(small_mask,old_mask) and np.array_equal(small['X'],old['X'])
    large,mask = mixture(raw)
    assert mask.sum() == 25000 and all(mask[raw['y'] == c].sum() == 1250 for c in range(20))
    assert all(np.array_equal(large[k],raw[k]) for k in raw if k != 'X')
    assert np.array_equal(mixture(raw)[0]['X'],large['X'])
    print('PASS: exact n200 legacy equivalence; n5000 has1250/class, unchanged IDs/meta/IPT/DIR/padding/other rows; deterministic')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path)
    parser.add_argument('--seed',type=int,choices=[42,43,44],default=42)
    parser.add_argument('--self-check',action='store_true')
    args = parser.parse_args()
    if args.self_check:
        self_check()
    elif args.root is None:
        parser.error('--root required')
    else:
        main(args.root,args.seed)
