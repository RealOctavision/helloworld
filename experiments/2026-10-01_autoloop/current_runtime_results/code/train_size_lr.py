"""Original OE trainer with only a separate SIZE lookup learning-rate group."""
import csv
import hashlib
import inspect
import json
import math
from pathlib import Path
import time
import numpy as np
import torch
from torch.nn import functional as F
import runner
import student_lab as s
import run_student_outlier_exposure as original
from run_student_outlier_exposure import uniform_loss


def source_sha256():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def optimizer_for(model, config):
    scale=config.get('size_lr_scale')
    if (config.get('size_lr_trainer_sha256')!=source_sha256() or isinstance(scale,bool)
            or not isinstance(scale,(int,float)) or not math.isfinite(scale) or not 0<scale<=1
            or config.get('input_encoding')!='selective_teacher' or config.get('lookup_trainable')!='size'):
        raise ValueError('Invalid or unbound SIZE learning-rate experiment')
    size=model.size_embedding.weight
    assert size.requires_grad and not model.ipt_embedding.weight.requires_grad
    parameters=list(model.parameters())
    others=[v for v in parameters if v is not size]
    assert len(others)+1==len(parameters) and len({id(v) for v in parameters})==len(parameters)
    return torch.optim.AdamW([dict(params=others,lr=config['lr']),dict(params=[size],lr=config['lr']*scale)],
        lr=config['lr'],weight_decay=config['weight_decay'])


def group_receipt(model, optimizer):
    names={id(v):name for name,v in model.named_parameters()}
    return [dict(lr=g['lr'],weight_decay=g['weight_decay'],names=[names[id(v)] for v in g['params']],
        parameters=sum(v.numel() for v in g['params']),trainable_parameters=sum(v.numel() for v in g['params'] if v.requires_grad))
        for g in optimizer.param_groups]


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
    optimizer = optimizer_for(model, config)
    runner.atomic_json(out/'optimizer_groups.json', group_receipt(model, optimizer))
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


def self_check():
    import student_selective_encoding as selective
    import student_trainable_encoding as trainable
    import student_teacher_encoding as encoding
    import student_width4
    assert hashlib.sha256(Path(original.__file__).read_bytes()).hexdigest()=='a81284646cadc1aed39534f10e32cbe16a594d127e055c899be117c024dbe23f'
    expected=inspect.getsource(original.train).replace("    optimizer = torch.optim.AdamW(model.parameters(), lr=config['lr'], weight_decay=config['weight_decay'])","    optimizer = optimizer_for(model, config)\n    runner.atomic_json(out/'optimizer_groups.json', group_receipt(model, optimizer))")
    assert inspect.getsource(train)==expected
    torch.set_num_threads(1)
    config=dict(model='M5',architecture='width4',seed=42,feature_weight=0.,lr=.0003,weight_decay=.0001,
        capacity_variant_sha256=student_width4.source_sha256(),input_encoding='selective_teacher',lookup_trainable='size',
        encoding_variant_sha256=encoding.source_sha256(),trainable_encoding_sha256=trainable.source_sha256(),
        selective_encoding_sha256=selective.source_sha256(),size_lr_trainer_sha256=source_sha256(),size_lr_scale=1.)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    with selective.enabled():
        a=s.make_model(config).to(device);b=s.make_model(config).to(device);b.load_state_dict(a.state_dict(),strict=True)
        low=s.make_model(config).to(device);low.load_state_dict(a.state_dict(),strict=True)
        before={k:v.clone() for k,v in a.state_dict().items()}
        optimizers=[torch.optim.AdamW(a.parameters(),lr=config['lr'],weight_decay=config['weight_decay']),
            optimizer_for(b,config),optimizer_for(low,dict(config,size_lr_scale=.1))]
        for model,opt in zip([a,b,low],optimizers):
            for v in model.parameters():
                if v.requires_grad:v.grad=torch.ones_like(v)
            opt.step()
        assert all(torch.equal(a.state_dict()[k],v) for k,v in b.state_dict().items())
        for k,v in low.state_dict().items():
            if k=='size_embedding.weight':torch.testing.assert_close(v,before[k]+.1*(a.state_dict()[k]-before[k]),rtol=1e-6,atol=5e-7)
            else:assert torch.equal(v,a.state_dict()[k])
        assert torch.equal(low.ipt_embedding.weight,before['ipt_embedding.weight'])
        x=torch.zeros(4,3,30,device=device);x[:3,1,:12]=1;x[:3,2,:12]=500;x[:3,0,1:12]=25
        for model,opt in zip([a,b],optimizers[:2]):
            opt.zero_grad(set_to_none=True);F.cross_entropy(model(x),torch.arange(4,device=device)).backward();opt.step()
        assert all(torch.equal(a.state_dict()[k],v) for k,v in b.state_dict().items())
        for overrides in [dict(size_lr_scale=0),dict(size_lr_scale=float('nan')),dict(size_lr_scale=True),
                          dict(lookup_trainable='ipt'),dict(size_lr_trainer_sha256='bad')]:
            try:optimizer_for(low,dict(config,**overrides))
            except ValueError:pass
            else:raise AssertionError('Invalid optimizer configuration accepted')
    print('PASS: original training body preserved; LR1 grouped optimizer exact parity; only SIZE update scaled0.1; frozen IPT unchanged; invalid settings rejected')


if __name__=='__main__':self_check()
