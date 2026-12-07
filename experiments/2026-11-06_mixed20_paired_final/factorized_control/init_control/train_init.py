"""Repeat the original compact student's fit loop, separating initial coefficients from shape."""
import argparse
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
PARENT=HERE.parent
sys.path.insert(0,str(PARENT))
import fit as original
from factor_model import CompactTC, load_compact

SEEDS=tuple(range(201,206))
ARMS=('R_CE_20','R_KD_20','R_KD_50','I_KD_50')


def read(p): return json.loads(p.read_text())


def state_hash(model):
    h=hashlib.sha256()
    for name,tensor in sorted(model.state_dict().items()):
        h.update(name.encode()); h.update(tensor.contiguous().numpy().tobytes())
    return h.hexdigest()


def freeze():
    p=HERE/'design_lock.json'
    if p.exists(): raise FileExistsError(p)
    parents={}
    for s in SEEDS:
        d=PARENT/'runs'/f's{s}'; m=read(d/'done.json'); cal=read(d/'calibration.json')
        parents[str(s)]=dict(D0=m['outputs']['D0']['sha256'],inherited={a:m['outputs'][a]['sha256'] for a in ['D_CE','D_KD']},params=m['n_params'],train_ids_sha256=cal['train_ids_sha256'],val_ids_sha256=cal['validation_ids_sha256'],source_teacher_sha256=m['teacher_sha256'])
    original.write(p,dict(frozen_utc=datetime.now(timezone.utc).isoformat(),seeds=SEEDS,arms=ARMS,protocol_sha256=original.sha(HERE/'PROTOCOL.md'),fit_source_sha256=original.sha(Path(__file__)),parent_source_sha256={name:original.sha(PARENT/name) for name in ['fit.py','factor_model.py','design_lock.json']},selection='Feb f1, lower CE, earlier epoch; include epoch0',parent_states=parents))


def train_arm(arm,initial_path,seed,folder,x,y,logits,vx,vy):
    model=load_compact(initial_path)
    epochs=50 if arm.endswith('_50') else 20
    warm=5 if epochs==50 else 2
    lr=.003 if epochs==50 else .0002
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=.0001)
    def lr_scale(i):
        if i<warm*32: return (i+1)/(warm*32)
        return .5*(1+math.cos(math.pi*(i-warm*32)/((epochs-warm)*32)))
    scheduler=torch.optim.lr_scheduler.LambdaLR(opt,lr_scale)
    initial=original.val(model,vx,vy); hist=[dict(epoch=0,**initial)]; best=(initial['f1'],-initial['ce'],0)
    path=folder/f'{arm}.pt'; original.save(path,model,seed,0,arm)
    started=time.monotonic(); sequence=hashlib.sha256(); steps=0
    for epoch in range(1,epochs+1):
        g=torch.Generator().manual_seed(seed*100000+epoch-1)
        order=torch.randperm(len(x),generator=g); sequence.update(order.numpy().tobytes())
        model.train()
        for idx in order.split(128):
            z=model(x[idx]); loss=original.kd_loss(z,y[idx],logits[idx],.5,2) if 'KD' in arm else F.cross_entropy(z,y[idx]); assert torch.isfinite(loss)
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),5,error_if_nonfinite=True)
            opt.step(); scheduler.step(); steps+=1
        value=original.val(model,vx,vy); hist.append(dict(epoch=epoch,**value)); key=(value['f1'],-value['ce'],-epoch)
        if key>best: best=key; original.save(path,model,seed,epoch,arm)
    assert steps==epochs*32
    best_model=load_compact(path); best_epoch=-best[-1]; assert hist[best_epoch]==dict(epoch=best_epoch,**original.val(best_model,vx,vy))
    original.write(folder/f'{arm}_val.json',hist)
    return dict(arm=arm,sha256=original.sha(path),initial_sha256=original.sha(initial_path),epoch=best_epoch,selected_val=hist[best_epoch],initial_val=hist[0],steps=steps,batch_indices_sha256=sequence.hexdigest(),epochs=epochs,learning_rate=lr,warmup=warm,seconds=time.monotonic()-started,selected_state_sha256=state_hash(best_model))


def run(seed):
    lock=read(HERE/'design_lock.json'); assert lock['fit_source_sha256']==original.sha(Path(__file__))
    p=PARENT/'runs'/f's{seed}'; dest=HERE/'runs'/f's{seed}'; dest.mkdir(parents=True,exist_ok=True)
    if (dest/'done.json').exists(): raise FileExistsError(dest)
    teacher=lock['parent_states'][str(seed)]
    warm_path=p/'D0.pt'; assert original.sha(warm_path)==teacher['D0']
    for name,h in lock['parent_source_sha256'].items(): assert original.sha(PARENT/name)==h
    train=original.read_split('google_included20',f'main_seed{seed}',200); validation=original.read_split('google_included20','validation')
    src=original.INPUTS/f'google_included20_s{seed}.npz'
    with np.load(src) as z:
        for k in ['id','y','X']: assert np.array_equal(z[k],train[k])
        logits=torch.from_numpy(z['teacher_logits']).float()
    assert (original.arrsha(train['id']),original.arrsha(validation['id']))==(teacher['train_ids_sha256'],teacher['val_ids_sha256'])
    x=torch.from_numpy(train['X']).float(); y=torch.from_numpy(train['y']).long(); vx=torch.from_numpy(validation['X']).float(); vy=torch.from_numpy(validation['y']).long()
    inherited=load_compact(warm_path); torch.manual_seed(20261106+seed)
    cold=CompactTC(inherited.ranks,len(inherited.ipt_bins)); cold.ipt_bins.copy_(inherited.ipt_bins)
    assert list(dict(cold.named_buffers()))==['ipt_bins']
    assert all(c.shape==w.shape and cn==wn for (cn,c),(wn,w) in zip(cold.named_parameters(),inherited.named_parameters(),strict=True))
    assert sum(t.numel() for t in cold.parameters())==teacher['params']; assert torch.equal(cold.ipt_bins,inherited.ipt_bins)
    assert cold.p.item()==3. and not (cold.packet_size.weight[0].any() or cold.packet_ipt.weight[0].any())
    exact_learned=[n for (n,c),(_,w) in zip(cold.named_parameters(),inherited.named_parameters(),strict=True) if torch.equal(c,w)]
    assert not (set(exact_learned)-{'p'})
    cold_path=dest/'R0.pt'; original.save(cold_path,cold,seed,0,'R0')
    ic=original.val(inherited,vx,vy); cc=original.val(cold,vx,vy)
    cal=read(p/'calibration.json'); assert ic==cal['initial_val']
    initial=dict(graph='factor_model.CompactTC',ranks=inherited.ranks,n_params=teacher['params'],buffers=list(dict(cold.named_buffers())),identifier_bins_sha256=original.arrsha(cold.ipt_bins.numpy()),cold_sha256=original.sha(cold_path),inherited_sha256=original.sha(warm_path),cold_state_sha256=state_hash(cold),inherited_state_sha256=state_hash(inherited),same_learned_tensors=exact_learned,cold_val=cc,inherited_val=ic,raw_fit_file_sha256=original.sha(src))
    original.write(dest/'initial.json',initial)
    results={}
    for arm in ARMS:
        ini=warm_path if arm.startswith('I') else cold_path
        result=train_arm(arm,ini,seed,dest,x,y,logits,vx,vy); results[arm]=result
        print(seed,arm,result['epoch'],round(result['selected_val']['f1'],4),round(result['seconds'],1),flush=True)
    assert results['R_CE_20']['batch_indices_sha256']==results['R_KD_20']['batch_indices_sha256'] and results['R_KD_50']['batch_indices_sha256']==results['I_KD_50']['batch_indices_sha256']
    if seed==SEEDS[0]:
        arm='parity_I_KD_20'; parity=train_arm(arm,warm_path,seed,dest,x,y,logits,vx,vy)
        old=read(p/'D_KD_val.json'); new=read(dest/f'{arm}_val.json'); assert new==old
        assert parity['selected_state_sha256']==state_hash(load_compact(p/'D_KD.pt'))
        original.write(dest/'fit_loop_parity.json',dict(epochs_compared=len(old),selected_model_tensors_identical=True,selected_state_sha256=parity['selected_state_sha256'],selected_epoch=parity['epoch']))
    original.write(dest/'done.json',dict(seed=seed,design_sha256=original.sha(HERE/'design_lock.json'),outputs=results,initial=initial))


def seal():
    lock=read(HERE/'design_lock.json'); allruns={}
    for seed in SEEDS:
        d=HERE/'runs'/f's{seed}'; out=read(d/'done.json'); assert out['design_sha256']==original.sha(HERE/'design_lock.json') and set(out['outputs'])==set(ARMS)
        assert out['initial']['n_params']==lock['parent_states'][str(seed)]['params']
        for a,v in out['outputs'].items(): assert v['sha256']==original.sha(d/f'{a}.pt')
        allruns[str(seed)]=out['outputs']
    parity=read(HERE/'runs/s201/fit_loop_parity.json'); assert parity['selected_model_tensors_identical'] and parity['epochs_compared']==21
    original.write(HERE/'training_lock.json',dict(utc=datetime.now(timezone.utc).isoformat(),design_sha256=original.sha(HERE/'design_lock.json'),outputs=allruns,parity=parity))

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('stage',choices=['freeze','fit','seal']); p.add_argument('--seed',type=int,choices=SEEDS); args=p.parse_args()
    torch.set_num_threads(1); torch.set_num_interop_threads(1); torch.set_default_dtype(torch.float32)
    if args.stage=='freeze': freeze()
    elif args.stage=='fit': run(args.seed)
    else: seal()
