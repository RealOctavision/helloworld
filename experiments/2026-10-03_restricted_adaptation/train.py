"""Repeat the saved100-step pairs with only the preregistered parameter mask changed."""
from pathlib import Path
import json
import sys
import time
import numpy as np
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = HERE.parent/'2026-10-03_domain_adaptation'
sys.path.insert(0,str(BASE))
import train_pilot as base


def train_arm(arm, folder, initial, config, data, native_x, schedule, plan, identity, previous_history):
    folder.mkdir(exist_ok=False)
    model = base.teacher.make_model(config)
    model.load_state_dict(initial,strict=True)
    assert config['freeze'] == 'none' and config['bn_freeze'] and not config['bn_affine_freeze']
    trainable, frozen = [], []
    for name,p in model.named_parameters():
        enabled = name.startswith(tuple(plan['trainable_prefixes']))
        p.requires_grad_(enabled)
        (trainable if enabled else frozen).append(name)
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == plan['expected_trainable_parameters']
    assert base.state_digest(model.state_dict()) == base.state_digest(initial)
    buffers = {n:p.clone() for n,p in model.named_buffers() if n.endswith(('running_mean','running_var','num_batches_tracked'))}
    model.train()
    assert all(not m.training for m in model.modules() if isinstance(m,torch.nn.modules.batchnorm._BatchNorm))
    # Keep the inherited train/dropout modes; the legacy freeze='last' changes those too.
    probe = base.teacher.make_model(config).train()
    modes = {n:m.training for n,m in model.named_modules()}
    assert modes == {n:m.training for n,m in probe.named_modules()}
    del probe
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params,lr=1e-5,weight_decay=1e-4,betas=(.9,.999),eps=1e-8)
    seeds = plan['rng_seeds']
    torch.manual_seed(seeds['known_dropout'])
    history = []
    started = time.monotonic()
    for step in range(100):
        begin = time.monotonic()
        shared = data['source'][schedule['common_source'][step]]
        changed = data['source'][schedule['substitute_source'][step]] if arm == 'B_last' else native_x[schedule['native'][step]]
        x = torch.cat([shared,changed])
        y = torch.from_numpy(np.concatenate([schedule['common_labels'][step],schedule['native_labels'][step]]))
        before = base.ARRAY_SHA(torch.get_rng_state().numpy(),'uint8')
        known = F.cross_entropy(model(x),y)
        after = torch.get_rng_state().clone()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seeds['outside_dropout_base']+step)
            outside = base.uniform_loss(model(data['outside'][schedule['outside'][step]]))
        assert torch.equal(torch.get_rng_state(),after)
        # Same dropout draws as the saved full-layer arm, at every optimizer step.
        after_sha = base.ARRAY_SHA(after.numpy(),'uint8')
        assert before == previous_history[step]['known_rng_before_sha256']
        assert after_sha == previous_history[step]['known_rng_after_sha256']
        if step == 0:
            assert float(known.detach()) == previous_history[0]['known_ce']
            assert float(outside.detach()) == previous_history[0]['outside_uniform_ce']
        loss = known + .1*outside
        assert torch.isfinite(loss)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params,float('inf'),error_if_nonfinite=True)
        assert all(p.grad is None for n,p in model.named_parameters() if n in frozen)
        optimizer.step()
        history.append(dict(step=step+1,known_ce=float(known.detach()),outside_uniform_ce=float(outside.detach()),
            objective=float(loss.detach()),gradient_norm=float(norm),seconds=time.monotonic()-begin,
            known_rng_before_sha256=before,known_rng_after_sha256=after_sha))
        if (step+1)%10 == 0 or step == 0:
            base.write(folder/'history.json',history)
            base.write(folder.parent/'progress.json',dict(status='training',arm=arm,step=step+1,updated_utc=base.NOW()))
            print(json.dumps(dict(arm=arm,step=step+1,known_ce=history[-1]['known_ce'],elapsed_seconds=time.monotonic()-started)),flush=True)
    state = {n:p.detach().cpu().clone() for n,p in model.state_dict().items()}
    assert all(torch.isfinite(p).all() for p in state.values())
    assert all(torch.equal(state[n],initial[n]) for n in frozen)
    assert all(torch.equal(dict(model.named_buffers())[n],p) for n,p in buffers.items())
    delta = {n:dict(changed_elements=int(torch.count_nonzero(state[n]!=initial[n])),
                   max_abs_delta=float((state[n]-initial[n]).abs().max())) for n in trainable+frozen}
    assert any(delta[n]['changed_elements'] for n in trainable)
    assert all(delta[n]['changed_elements']==0 for n in frozen)
    torch.save(state,folder/'last.pt.tmp');(folder/'last.pt.tmp').replace(folder/'last.pt')
    base.write(folder/'history.json',history)
    base.write(folder/'parameter_changes.json',delta)
    metrics = dict(status='complete',arm=arm,steps=100,identity=identity,config=config,
        checkpoint_path=str((folder/'last.pt').relative_to(ROOT)),checkpoint_sha256=base.SHA(folder/'last.pt'),
        history_sha256=base.SHA(folder/'history.json'),parameter_changes_sha256=base.SHA(folder/'parameter_changes.json'),
        initial_state_sha256=base.state_digest(initial),final_state_sha256=base.state_digest(state),
        trainable_parameters=plan['expected_trainable_parameters'],frozen_parameters=897641-plan['expected_trainable_parameters'],
        trainable_names=trainable,frozen_names=frozen,frozen_parameters_unchanged=True,bn_buffers_unchanged=True,
        finite_state=True,training_modes_match_full=True,dropout_rng_matches_full=True,first_step_losses_match_full=True,
        optimization_seconds=time.monotonic()-started,selection='Last100, no model evaluation or checkpoint selection')
    base.write(folder/'metrics.json',metrics)
    return metrics


def main():
    path = HERE/'plan.json';plan = base.READ(path)
    assert plan['status']=='registered_before_training' and plan['steps']==100
    base.verified(Path(__file__),plan['trainer_sha256'])
    for field in ['base_plan','base_readout','base_schedule','base_design','input_manifest','inputs','base_trainer','base_summary']:
        base.verified(ROOT/plan[field+'_path'],plan[field+'_sha256'])
    previous_plan = base.READ(ROOT/plan['base_plan_path'])
    previous = base.READ(ROOT/plan['base_summary_path'])
    assert previous['status']=='complete' and previous['identity']['training_plan_sha256']==plan['base_plan_sha256']
    assert previous_plan['advance_criterion']==plan['advance_criterion']
    design = base.READ(ROOT/plan['base_design_path'])
    for relative,digest in design['sources_sha256'].items():base.verified(ROOT/relative,digest)
    protocol_path = ROOT/design['initial_model']['protocol_path']
    base.verified(protocol_path,design['initial_model']['protocol_sha256'])
    protocol = base.READ(protocol_path)
    for module in [base.r,base.r.g,base.r.runner,base.teacher,base.r.runner.legacy,__import__('run_one_second_input')]:
        p=Path(module.__file__);entry=protocol['sources'].get(str(p.relative_to(ROOT)))
        if entry:base.verified(p,entry['sha256'])
        elif module is base.r:base.verified(p,'8bf9b302a539c55118976124d61cd99c0e644a3d29acd791590f0c187bba2e19')
        else:raise AssertionError('Unregistered module: '+str(p))
    manifest = base.READ(ROOT/plan['input_manifest_path'])
    assert manifest['class_order']==protocol['class_order']
    for relative,digest in manifest['source_sha256'].items():base.verified(ROOT/relative,digest)
    base.r.runner.legacy.CLASSES=protocol['class_order']
    initial_path=ROOT/design['initial_model']['checkpoint_path'];base.verified(initial_path,design['initial_model']['checkpoint_sha256'])
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    data=base.load_sources(design)
    with np.load(ROOT/plan['inputs_path'],allow_pickle=False) as a:raw,y=a['X'],a['y']
    assert np.array_equal(y,[x['y'] for x in manifest['rows']])
    assert raw.shape==(33,3,30)
    normalized=base.r.runner.clip(raw);split_check=base.leakage_check(raw,normalized,manifest['rows'])
    with np.load(ROOT/plan['base_schedule_path'],allow_pickle=False) as a:schedule={k:a[k] for k in a.files}
    native_classes=sorted(protocol['class_order'].index(x) for x in ['youtube','snapchat','instagram','spotify'])
    expected=base.schedule(data['y'].numpy(),manifest['rows'],native_classes,len(data['outside']),plan['rng_seeds'])
    assert set(schedule)==set(expected) and all(np.array_equal(schedule[k],expected[k]) for k in schedule)
    assert np.array_equal(data['y'].numpy()[schedule['substitute_source']],y[schedule['native']])
    output=HERE/plan['output_dir'];output.mkdir(exist_ok=False)
    identity=dict(plan_sha256=base.SHA(path),trainer_sha256=plan['trainer_sha256'],base_schedule_sha256=plan['base_schedule_sha256'],
                  base_design_sha256=plan['base_design_sha256'],input_manifest_sha256=plan['input_manifest_sha256'],inputs_sha256=plan['inputs_sha256'])
    register=dict(status='registered_before_optimizer_execution',registered_utc=base.NOW(),identity=identity,
        runtime=dict(torch=torch.__version__,device='cpu',precision='FP32',threads=1,interop_threads=1,nnpack=False,deterministic=True),
        trainable_prefixes=plan['trainable_prefixes'],trainable_parameters=plan['expected_trainable_parameters'],
        reused_schedule_exact=True,source_equivalence=data['equivalence'],split_check=split_check,
        config=previous['config'],new_fits=2,evaluations_performed=0)
    base.write(output/'training_register.json',register)
    identity['training_register_sha256']=base.SHA(output/'training_register.json')
    initial=torch.load(initial_path,map_location='cpu',weights_only=True)
    arms={}
    for arm,old_arm in [('B_last','B'),('C_last','C')]:
        old_metrics=previous['arms'][old_arm]
        history_path=BASE/previous_plan['output_dir']/old_arm/'history.json'
        base.verified(history_path,old_metrics['history_sha256'])
        arms[arm]=train_arm(arm,output/arm,initial,previous['config'],data,torch.from_numpy(normalized),schedule,plan,identity,base.READ(history_path))
    base.verified(initial_path,design['initial_model']['checkpoint_sha256'])
    result=dict(status='complete',completed_utc=base.NOW(),identity=identity,config=previous['config'],
        arms=arms,new_neural_fits=2,total_optimizer_steps=200,evaluations_performed=0,
        selection='Last100 per arm; exact saved data/schedule, mask alone changed')
    base.write(output/'summary.json',result);base.write(output/'progress.json',dict(status='complete',steps=200))
    print('RESTRICTED_TRAINING_COMPLETE',output/'summary.json',flush=True)


if __name__=='__main__':
    with torch.backends.nnpack.flags(enabled=False):
        assert not torch._C._get_nnpack_enabled()
        main()
