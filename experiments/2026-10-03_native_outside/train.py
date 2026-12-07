"""One native-OE replacement fit from A; reuse immutable full C as control."""
from collections import Counter
from pathlib import Path
import json
import sys
import time
import numpy as np
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent/'2026-10-03_domain_adaptation'))
import train_pilot as base


def main():
    plan_path = HERE/'plan.json'
    plan = base.READ(plan_path)
    assert plan['status']=='registered_before_training' and plan['steps']==100
    for rel, digest in plan['sources_sha256'].items():
        base.verified(ROOT/rel, digest)
    path = lambda name: ROOT/plan['paths'][name]
    assert path('trainer') == Path(__file__)
    previous = base.READ(path('original_training_summary'))
    original_design = base.READ(path('original_design'))
    readiness = base.READ(path('data_readiness'))
    assert previous['status']=='complete' and readiness['status']=='ready_for_execution_registration'
    assert not any(readiness['train_development_collisions'].values())
    assert not any(readiness['contradictory_training_inputs'].values())
    protocol = base.READ(path('protocol'))
    base.r.runner.legacy.CLASSES = protocol['class_order']
    old_manifest, new_manifest = base.READ(path('old_manifest')), base.READ(path('new_manifest'))
    assert old_manifest['class_order']==new_manifest['class_order']==protocol['class_order']
    assert base.SHA(path('old_inputs'))==old_manifest['inputs_sha256']
    assert base.SHA(path('new_inputs'))==new_manifest['inputs_sha256']
    with np.load(path('old_inputs'),allow_pickle=False) as f:
        old_x,old_y=f['X'],f['y']
    with np.load(path('new_inputs'),allow_pickle=False) as f:
        new_x,new_y=f['X'],f['y']
    assert old_x.shape==(33,3,30) and new_x.shape==(29,3,30)
    assert np.array_equal(old_y,[r['y'] for r in old_manifest['rows']])
    assert np.array_equal(new_y,[r['y'] for r in new_manifest['rows']])
    data = base.load_sources(original_design)
    with np.load(path('original_schedule'),allow_pickle=False) as f:
        draws={k:f[k] for k in f.files}
    classes=sorted(protocol['class_order'].index(x) for x in ['youtube','snapchat','instagram','spotify'])
    expected=base.schedule(data['y'].numpy(),old_manifest['rows'],classes,len(data['outside']),plan['rng_seeds'])
    assert set(draws)==set(expected) and all(np.array_equal(draws[k],expected[k]) for k in draws)
    services=['cloudflare','discord','python']
    pools={service:[i for i,r in enumerate(new_manifest['rows']) if r['split']=='train' and r['service']==service]
           for service in services}
    assert all(len(ids)==4 for ids in pools.values())
    assert all(len({new_manifest['rows'][i]['capture_id'] for i in ids})==4 for ids in pools.values())
    assert all(new_y[i]==-1 for ids in pools.values() for i in ids)
    service_draws=np.arange(1600,dtype=np.int64)%3
    np.random.default_rng(plan['outside_service_seed']).shuffle(service_draws)
    service_draws=service_draws.reshape(100,16)
    outside_draws=np.empty((100,16),dtype=np.int64)
    rng=np.random.default_rng(plan['outside_session_seed'])
    for index in np.ndindex(outside_draws.shape):
        outside_draws[index]=rng.choice(pools[services[int(service_draws[index])]])
    assert all(new_manifest['rows'][int(i)]['split']=='train' for i in outside_draws.flat)
    counts=np.bincount(service_draws.ravel(),minlength=3)
    assert counts.max()-counts.min()==1
    folder=HERE/plan['output_dir'];folder.mkdir(exist_ok=False)
    np.savez_compressed(folder/'native_oe_schedule.npz',indices=outside_draws,service_indices=service_draws)
    base.write(folder/'native_oe_schedule_manifest.json',dict(services=services,counts=dict(zip(services,map(int,counts))),
        session_draws=dict(Counter(new_manifest['rows'][int(i)]['capture_id'] for i in outside_draws.flat)),
        preserved_source_oe_slots='original schedule[:, :48]',native_oe_slots='48:64',
        source_oe_draws=4800,native_oe_draws=1600,unique_native_training_connections=len(np.unique(outside_draws)),
        no_development_rows=True,services_excluded=['bing']))
    identity=dict(plan_sha256=base.SHA(plan_path),trainer_sha256=base.SHA(Path(__file__)),
        original_schedule_sha256=base.SHA(path('original_schedule')),
        native_oe_schedule_sha256=base.SHA(folder/'native_oe_schedule.npz'))
    config=previous['config']
    assert config['freeze']=='none' and config['bn_freeze'] and not config['bn_affine_freeze']
    initial_path=ROOT/original_design['initial_model']['checkpoint_path']
    base.verified(initial_path,original_design['initial_model']['checkpoint_sha256'])
    initial=torch.load(initial_path,map_location='cpu',weights_only=True)
    model=base.teacher.make_model(config);model.load_state_dict(initial,strict=True)
    assert base.state_digest(model.state_dict())==previous['arms']['C']['initial_state_sha256']
    assert sum(p.numel() for p in model.parameters() if p.requires_grad)==897641
    bn={n:p.clone() for n,p in model.named_buffers() if n.endswith(('running_mean','running_var','num_batches_tracked'))}
    model.train()
    assert all(not m.training for m in model.modules() if isinstance(m,torch.nn.modules.batchnorm._BatchNorm))
    old_history_path=path('original_training_summary').parent/'C/history.json'
    base.verified(old_history_path,previous['arms']['C']['history_sha256'])
    old_history=base.READ(old_history_path)
    register=dict(status='registered_before_optimizer_execution',registered_utc=base.NOW(),identity=identity,
        config=config,initial_state_sha256=base.state_digest(initial),control_checkpoint_sha256=previous['arms']['C']['checkpoint_sha256'],
        runtime=dict(torch=torch.__version__,device='cpu',dtype='float32',threads=1,interop_threads=1,nnpack=False),
        source_equivalence=data['equivalence'],new_neural_fits=1,new_calibrations=0,new_evaluations=0,
        oe_loss='One64row forward, uniform_loss whole-batch mean *.1; first48source andlast16native',
        known_schedule_unchanged=True,source_oe_first48_unchanged=True)
    base.write(folder/'training_register.json',register)
    identity['training_register_sha256']=base.SHA(folder/'training_register.json')
    optimizer=torch.optim.AdamW(model.parameters(),lr=1e-5,weight_decay=1e-4,betas=(.9,.999),eps=1e-8)
    old_tensor=torch.from_numpy(base.r.runner.clip(old_x));new_tensor=torch.from_numpy(base.r.runner.clip(new_x))
    seeds=plan['rng_seeds'];torch.manual_seed(seeds['known_dropout'])
    history=[];started=time.monotonic()
    for step in range(100):
        x=torch.cat([data['source'][draws['common_source'][step]],old_tensor[draws['native'][step]]])
        y=torch.from_numpy(np.concatenate([draws['common_labels'][step],draws['native_labels'][step]]))
        rng_before=base.ARRAY_SHA(torch.get_rng_state().numpy(),'uint8')
        known=F.cross_entropy(model(x),y)
        after=torch.get_rng_state().clone();rng_after=base.ARRAY_SHA(after.numpy(),'uint8')
        assert rng_before==old_history[step]['known_rng_before_sha256']
        assert rng_after==old_history[step]['known_rng_after_sha256']
        if step==0:assert float(known.detach())==old_history[0]['known_ce']
        # One unchanged64row shape preserves original OE dropout draw ordering.
        ox=torch.cat([data['outside'][draws['outside'][step,:48]],new_tensor[outside_draws[step]]])
        assert ox.shape==(64,3,30)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seeds['outside_dropout_base']+step)
            outside=base.uniform_loss(model(ox))
        assert torch.equal(torch.get_rng_state(),after)
        loss=known+.1*outside;assert torch.isfinite(loss)
        optimizer.zero_grad(set_to_none=True);loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),float('inf'),error_if_nonfinite=True)
        optimizer.step()
        history.append(dict(step=step+1,known_ce=float(known.detach()),outside_uniform_ce=float(outside.detach()),
            objective=float(loss.detach()),gradient_norm=float(norm),known_rng_before_sha256=rng_before,
            known_rng_after_sha256=rng_after))
        if step==0 or (step+1)%10==0:
            base.write(folder/'history.json',history)
            base.write(folder/'progress.json',dict(status='training',arm='D',step=step+1,updated_utc=base.NOW()))
            print(json.dumps(dict(arm='D',step=step+1,known_ce=history[-1]['known_ce'],outside_ce=history[-1]['outside_uniform_ce'],elapsed=time.monotonic()-started)),flush=True)
    state={n:p.detach().cpu().clone() for n,p in model.state_dict().items()}
    assert all(torch.isfinite(p).all() for p in state.values())
    assert all(torch.equal(dict(model.named_buffers())[n],p) for n,p in bn.items())
    assert any(not torch.equal(state[n],p) for n,p in initial.items())
    torch.save(state,folder/'last.pt.tmp');(folder/'last.pt.tmp').replace(folder/'last.pt')
    base.write(folder/'history.json',history)
    for rel,digest in plan['sources_sha256'].items():base.verified(ROOT/rel,digest)
    metrics=dict(status='complete',arm='D',steps=100,config=config,identity=identity,
        checkpoint_path=str((folder/'last.pt').relative_to(ROOT)),checkpoint_sha256=base.SHA(folder/'last.pt'),
        history_sha256=base.SHA(folder/'history.json'),initial_state_sha256=base.state_digest(initial),
        final_state_sha256=base.state_digest(state),bn_buffers_unchanged=True,finite_state=True,
        paired_known_rng_exact=True,first_step_known_loss_exact=True,trainable_parameters=897641,
        optimization_seconds=time.monotonic()-started,known_draws=6400,native_known_draws=1600,
        source_oe_draws=4800,native_oe_draws=1600,selection='Last100; no validation/early selection')
    base.write(folder/'metrics.json',metrics)
    base.write(folder/'summary.json',dict(status='complete',completed_utc=base.NOW(),identity=identity,
        config=config,arms={'D':metrics},new_neural_fits=1,evaluations_performed=0))
    base.write(folder/'progress.json',dict(status='complete',arm='D',step=100))
    print('NATIVE_OE_TRAINING_COMPLETE',folder/'summary.json',flush=True)


if __name__=='__main__':
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    with torch.backends.nnpack.flags(enabled=False):main()
