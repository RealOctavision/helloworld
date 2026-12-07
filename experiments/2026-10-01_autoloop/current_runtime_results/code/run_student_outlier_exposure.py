"""Matched continuation: width4 KD versus KD + uniform outlier exposure."""
import argparse
import csv
import json
import math
from pathlib import Path
import time
import numpy as np
import torch
from torch.nn import functional as F
import runner
import student_lab as s
import student_width4
import generalization_lab as g
from run_frozen_rejector import read_npz
from run_scaled_open_set import acceptance_by_app


def uniform_loss(logits):
    if logits.ndim != 2 or logits.shape[1] < 2 or not torch.isfinite(logits).all():
        raise ValueError('Expected finite multiclass logits')
    return -F.log_softmax(logits, dim=1).mean()


def train(work, config, initial, tensors, targets, identity):
    out = runner.output_dir(work, config); out.mkdir(parents=True, exist_ok=True)
    if (out/'metrics.json').exists():
        record = json.loads((out/'metrics.json').read_text())
        assert record['status'] == 'complete' and record['config'] == config and record['source_hashes'] == identity
        assert record['checkpoint_sha256'] == runner.legacy.digest(out/'best.pt')
        return record
    assert not (out/'history.csv').exists(), 'Incomplete training requires explicit recovery, not silent restart'
    runner.atomic_json(out/'config.json', config)
    tx, ty, vx, vy, negative = tensors
    torch.manual_seed(config['seed']); model = s.make_model(config).cuda()
    model.load_state_dict(initial, strict=True); initial_hash = s.parameter_digest(model)
    initial_main_hash = s.parameter_digest(model, adapter=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['lr'], weight_decay=config['weight_decay'])
    shuffle = torch.Generator().manual_seed(20261009)
    outside_rng = torch.Generator().manual_seed(20261010)
    best, history, started = (-1., float('-inf')), [], time.monotonic()
    for epoch in range(1, 21):
        model.train(); known_total = outside_total = 0.
        order = torch.randperm(len(ty), generator=shuffle)
        for indexes in order.split(config['batch']):
            indexes = indexes.cuda()
            known_loss = runner.legacy.loss_fn(model(tx[indexes]), ty[indexes], targets[indexes], config['alpha'], config['tau'])
            if config['oe_weight']:
                neg_indexes = torch.randint(len(negative), (len(indexes),), generator=outside_rng).cuda()
                extra = uniform_loss(model(negative[neg_indexes]))
            else:
                extra = known_loss.new_zeros(())
            loss = known_loss + config['oe_weight']*extra
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite objective')
            optimizer.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float('inf'), error_if_nonfinite=True)
            optimizer.step()
            known_total += float(known_loss.detach())*len(indexes)
            outside_total += float(extra.detach())*len(indexes)
        logits = runner.logits(model, vx); metrics = runner.metrics(vy.cpu().numpy(), logits.argmax(1).numpy())
        ce = float(F.cross_entropy(logits, vy.cpu())); assert math.isfinite(ce)
        key = (metrics['macro_f1'], -ce)
        history.append(dict(epoch=epoch, known_kd_loss=known_total/len(ty), outside_uniform_ce=outside_total/len(ty), val_f1=key[0], val_ce=ce))
        if key > best:
            best, selected_epoch = key, epoch
            torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()}, out/'best.tmp')
            (out/'best.tmp').replace(out/'best.pt')
        with (out/'history.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(history[0])); writer.writeheader(); writer.writerows(history)
        print('OUTLIER_EPOCH', json.dumps(dict(name=config['name'], **history[-1])), flush=True)
    model.load_state_dict(torch.load(out/'best.pt', weights_only=True, map_location='cpu'), strict=True)
    logits = runner.logits(model, vx)
    assert all(torch.isfinite(v).all() for v in model.state_dict().values())
    record = dict(status='complete', config=config, selected_epoch=selected_epoch, epochs_run=20,
        val=runner.metrics(vy.cpu().numpy(), logits.argmax(1).numpy()),
        initial_sha256=initial_hash, initial_main_sha256=initial_main_hash,
        checkpoint_sha256=runner.legacy.digest(out/'best.pt'), source_hashes=identity,
        inference_parameters=sum(p.numel() for p in model.parameters()), optimization_seconds=time.monotonic()-started,
        known_examples_per_epoch=len(ty), extra_negative_unique_rows=len(negative) if config['oe_weight'] else 0,
        extra_negative_draws_per_epoch=len(ty) if config['oe_weight'] else 0,
        negative_sampling='Uniform with replacement over frozen January10000 negatives; separate RNG from known shuffle',
        selection='Highest original February macro-F1 among epochs1..20; CE tie-break; no early stopping or March selection')
    np.savez_compressed(out/'validation_predictions.npz', y=vy.cpu().numpy(), pred=logits.argmax(1).numpy())
    runner.atomic_json(out/'metrics.json', record)
    print('OUTLIER_TRAIN_COMPLETE', json.dumps(dict(name=config['name'], selected_epoch=selected_epoch,
        val_f1=record['val']['macro_f1'], seconds=record['optimization_seconds'])), flush=True)
    return record


def main(root):
    root = root.resolve(); work = root/'expanded'; report = root/'student_outlier_exposure'; report.mkdir(exist_ok=True)
    read = lambda p: json.loads(p.read_text())
    capacity = read(root/'student_capacity/seed42/summary.json'); assert capacity['status'] == 'stage_complete'
    prior = next(r for r in capacity['rows'] if r['role'] == 'kd_mix25')
    checkpoint = Path(prior['run_dir'])/'best.pt'; assert runner.legacy.digest(checkpoint) == prior['checkpoint_sha256']
    data_manifest = read(work/'data_manifest.json'); runner.legacy.CLASSES = data_manifest['classes']
    negative_path = root/'rejector_data/january_rejector_train.npz'; negative_manifest = read(negative_path.with_name('data_manifest.json'))
    assert runner.legacy.digest(negative_path) == negative_manifest['npz_sha256'] == '34afcb804469b51fff4a37eb0ccc7db31cea218873b6ad4eb3223e89aca74e37'
    assert data_manifest['classes'] == negative_manifest['classes']
    identity = {p.name:runner.legacy.digest(p) for p in [Path(__file__), Path(s.__file__), Path(g.__file__), Path(s.teacher_lab.__file__),
        Path(runner.__file__), Path(runner.legacy.__file__), Path(student_width4.__file__),
        work/'train_seed42.npz', work/'validation.npz', negative_path, checkpoint]}
    assert all(identity[k] == data_manifest['artifacts'][k] for k in ['train_seed42.npz','validation.npz'])
    configs = [dict(prior['config'], name='OE_width4_'+role, lr=.0003, max_epochs=20, patience=0,
        oe_weight=weight, continuation_checkpoint_sha256=prior['checkpoint_sha256'],
        continuation_driver_sha256=identity[Path(__file__).name]) for role, weight in [('control',0.),('uniform01',.1)]]
    plan = dict(configs=configs, initial_checkpoint=str(checkpoint), source_and_data_sha256=identity,
        teacher_sha256=prior['config']['teacher_sha256'], known_train_rows=100000, extra_negative_rows=10000,
        protocol='Two20-epoch continuations; same initialization, optimizer, known batches and KD targets. Only uniform-negative CE weight differs:0 versus0.1.',
        checkpoint_selection='Original February known macro-F1 only, epochs1..20; report both arms even if worse than initial model.',
        calibration='Temperature and90% known-retention threshold fitted on February known validation only.',
        method_reference='https://arxiv.org/html/1812.04606v3#S3',
        limitations=negative_manifest['interpretation']+['Adaptive seed42 pilot; March already observed. This is not a reproduction of the paper unseen-outlier setting.',
            'Equal known-data passes and optimizer steps; exposure arm additionally processes100000 sampled negative rows per epoch. Compute and label budgets differ.',
            'Fixed20 epochs and0.1 weight chosen before this run; no negative validation or open-set checkpoint selection.'])
    if (report/'plan.json').exists():
        assert read(report/'plan.json') == plan
    else:
        runner.atomic_json(report/'plan.json', plan)
    assert torch.cuda.is_available() and 'A100' in torch.cuda.get_device_name(0)
    torch.set_num_threads(2); torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    train_data, val, tx, vx, ty, vy = runner.training_data(work,42,5000,'cuda')
    raw_negative = read_npz(negative_path); mask = raw_negative['y'] < 0
    assert mask.sum() == 10000 and np.char.startswith(raw_negative['date'][mask], '202501').all()
    eval_path = root/'evaluation/open_set_202503.npz'; evaluation = read_npz(eval_path)
    assert runner.legacy.digest(eval_path) == '69029b5d76ae117997e84a22fd20763802be5f7bd5f30421d301f8cc09545203'
    assert all(not np.intersect1d(raw_negative['id'][mask], other['id']).size for other in [train_data,val,evaluation])
    negative = torch.from_numpy(runner.clip(raw_negative['X'][mask])).cuda()
    teacher, teacher_sha = s.load_teacher(work, prior['config']); assert teacher_sha == plan['teacher_sha256']
    targets, _ = s.teacher_targets(teacher.cuda(), tx); del teacher
    initial = torch.load(checkpoint, weights_only=True, map_location='cpu'); rows = []; initial_hash = None
    with student_width4.enabled():
        for config in configs:
            config = s.settings(config)
            runner.atomic_json(report/'progress.json', dict(status='training', current=config['name'], completed=len(rows)))
            record = train(work, config, initial, (tx,ty,vx,vy,negative), targets, identity)
            initial_hash = record['initial_sha256'] if initial_hash is None else initial_hash
            assert record['initial_sha256'] == initial_hash
            out = runner.output_dir(work, config)
            model, _, loaded_record = g.load_run(work, out, 'cuda')
            february = {variant:runner.metrics(val['y'], g.scores(model,val['X'],config,'cuda',variant).argmax(1).numpy())
                for variant in ['baseline','size0.95','size1.05']}
            assert february['baseline']['macro_f1'] == loaded_record['val']['macro_f1']; del model
            evaluated = g.evaluate(work, out, eval_path, variants=['baseline'], save_predictions=True)
            directory = out/'generalization/open_set_202503'
            calibration = read(directory/'calibration.json'); predictions = read_npz(directory/'baseline_predictions.npz')
            assert all(np.array_equal(predictions[k],evaluation[k]) for k in ['id','y'])
            threshold = calibration['rejection_threshold']
            operating = next(r for r in evaluated['baseline']['rejection'] if r['threshold'] == threshold)
            breakdown = acceptance_by_app(evaluation['app'],evaluation['y'],predictions['confidence'],threshold,negative_manifest['app_names'])
            row = dict(config=config, record=record, run_dir=str(out), february=february, results=evaluated,
                calibration=calibration, operating=operating, breakdown=breakdown)
            rows.append(row); runner.atomic_json(report/'summary.json', dict(status='running',plan=plan,rows=rows))
            print('OUTLIER_EVALUATION',json.dumps(dict(name=config['name'],february_f1=record['val']['macro_f1'],
                march_known_f1=evaluated['baseline']['metrics']['natural']['macro_f1'],operating=operating,
                named_unknown_accept=breakdown['named_unknown_apps']['accept_rate'])),flush=True)
    assert runner.legacy.digest(checkpoint) == prior['checkpoint_sha256']
    runner.atomic_json(report/'summary.json',dict(status='stage_complete',plan=plan,rows=rows))
    runner.atomic_json(report/'progress.json',dict(status='stage_complete',completed=2))
    print('OUTLIER_STAGE_COMPLETE',2,flush=True)


def self_check():
    x=torch.tensor([[4.,0.,-1.]],requires_grad=True); value=uniform_loss(x)
    assert value > math.log(3)
    torch.testing.assert_close(value,uniform_loss(x+9))
    value.backward(); assert x.grad[0,0] > 0 and x.grad[0,2] < 0 and torch.isfinite(x.grad).all()
    torch.testing.assert_close(uniform_loss(torch.zeros(4,3)),torch.tensor(math.log(3)))
    a=torch.Generator().manual_seed(20261009); b=torch.Generator().manual_seed(20261009)
    negatives=torch.Generator().manual_seed(20261010)
    for _ in range(3):
        torch.randint(100,(100,),generator=negatives)
        assert torch.equal(torch.randperm(100,generator=a),torch.randperm(100,generator=b))
    print('PASS: uniform-target gradient direction, translation invariance and paired known-data shuffling')


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--root',type=Path);parser.add_argument('--self-check',action='store_true')
    args=parser.parse_args()
    if args.self_check:
        self_check()
    elif args.root:
        main(args.root)
    else:
        parser.error('--root required')
