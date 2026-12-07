"""Continue the original full-rank teacher on the matched compact-student KD schedule."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
INIT=HERE.parent
FACTOR=INIT.parent
sys.path.insert(0,str(FACTOR))
import fit as original
SEEDS=tuple(range(201,206)); ARM='M2_KD_50'


def read(p):return json.loads(p.read_text())


def freeze():
    p=HERE/'design_lock.json'
    if p.exists():raise FileExistsError(p)
    initdesign=read(INIT/'design_lock.json')
    ckpts={str(s):initdesign['parent_states'][str(s)] for s in SEEDS}
    original.write(p,dict(utc=datetime.now(timezone.utc).isoformat(),arm=ARM,seed_order=SEEDS,source_sha256={str(x.relative_to(original.ROOT)):original.sha(x) for x in [HERE/'PROTOCOL.md',Path(__file__),FACTOR/'fit.py',original.SCHOOL/'models.py',INIT/'training_lock.json']},original_parents=ckpts))


def make(seed):return original.make_model('M2',20,seed,original.load_config(),load_pretrained=False)


def load_full(path):
    ck=torch.load(path,map_location='cpu',weights_only=True)
    model=make(ck['seed']); model.load_state_dict(ck['model'],strict=True); return model.eval()


def save(path,model,seed,epoch):
    tmp=path.with_suffix('.tmp'); torch.save(dict(model=model.state_dict(),seed=seed,epoch=epoch,arm=ARM),tmp); tmp.replace(path)


def buffer_hash(model):
    h=hashlib.sha256()
    for n,t in sorted(model.named_buffers()):h.update(n.encode());h.update(t.contiguous().numpy().tobytes())
    return h.hexdigest()


def fit(seed):
    if not (INIT/'evaluation_verified.json').is_file(): raise RuntimeError('Preceding compact experiment must finish first')
    design=read(HERE/'design_lock.json'); assert all(original.sha(original.ROOT/k)==v for k,v in design['source_sha256'].items())
    compact=read(INIT/'training_lock.json')['outputs'][str(seed)]['I_KD_50']; assert compact['learning_rate']==.003 and compact['steps']==1600 and compact['warmup']==5
    parent=design['original_parents'][str(seed)]; train=original.read_split('google_included20',f'main_seed{seed}',200); val=original.read_split('google_included20','validation')
    assert original.arrsha(train['id'])==parent['train_ids_sha256'] and original.arrsha(val['id'])==parent['val_ids_sha256']
    source=original.INPUTS/f'google_included20_s{seed}.npz'
    with np.load(source) as d:
        assert all(np.array_equal(d[k],train[k]) for k in ['id','y','X']); logits=torch.from_numpy(d['teacher_logits']).float()
    x=torch.from_numpy(train['X']).float();y=torch.from_numpy(train['y']).long();vx=torch.from_numpy(val['X']).float();vy=torch.from_numpy(val['y']).long()
    p=original.CPROOT/f'M2_s{seed}_n200/best.pt'; assert original.sha(p)==parent['source_teacher_sha256']
    m=make(seed); original_state=torch.load(p,map_location='cpu',weights_only=True)['model'];m.load_state_dict(original_state,strict=True)
    assert all(torch.equal(t,original_state[n]) for n,t in m.state_dict().items()); del original_state
    params=sum(t.numel() for t in m.parameters()); assert params==695593 and all(t.requires_grad for t in m.parameters())
    m.eval(); initial_buffers=buffer_hash(m); assert not any(m0.training for m0 in m.modules())
    with torch.no_grad(): ck=m(x[::100]); err=(ck-logits[::100]).abs().max().item(); assert err<.01
    rec=original.val(m,vx,vy); dest=HERE/'runs'/f's{seed}';dest.mkdir(exist_ok=True,parents=True)
    if (dest/'done.json').exists():raise FileExistsError(dest)
    path=dest/f'{ARM}.pt';save(path,m,seed,0); hist=[dict(epoch=0,**rec)]; best=(rec['f1'],-rec['ce'],0)
    opt=torch.optim.AdamW(m.parameters(),lr=.003,weight_decay=.0001)
    def lr_fun(i):
        if i<160:return (i+1)/160
        return .5*(1+math.cos(math.pi*(i-160)/1440))
    scheduler=torch.optim.lr_scheduler.LambdaLR(opt,lr_fun)
    idxdigest=hashlib.sha256(); steps=0; start=time.monotonic()
    print('seed',seed,'initial',rec,'starting',flush=True)
    for epoch in range(1,51):
        g=torch.Generator().manual_seed(seed*100000+epoch-1); order=torch.randperm(len(x),generator=g); idxdigest.update(order.numpy().tobytes())
        for idx in order.split(128):
            z=m(x[idx]); loss=original.kd_loss(z,y[idx],logits[idx],.5,2); assert torch.isfinite(loss)
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5,error_if_nonfinite=True);opt.step();scheduler.step();steps+=1
        vr=original.val(m,vx,vy); hist.append(dict(epoch=epoch,**vr)); key=(vr['f1'],-vr['ce'],-epoch)
        if key>best:best=key;save(path,m,seed,epoch)
        if epoch%5==0: print(seed,epoch,round(vr['f1'],4),round(time.monotonic()-start,1),flush=True)
    assert steps==compact['steps'] and idxdigest.hexdigest()==compact['batch_indices_sha256'] and buffer_hash(m)==initial_buffers
    selected=-best[-1]; replay=original.val(load_full(path),vx,vy);assert hist[selected]==dict(epoch=selected,**replay)
    original.write(dest/'val_history.json',hist)
    original.write(dest/'done.json',dict(seed=seed,arm=ARM,params=params,steps=steps,batch_indices_sha256=idxdigest.hexdigest(),epoch=selected,score=hist[selected],initial_score=hist[0],sha256=original.sha(path),raw_input_sha256=original.sha(source),source_M2_sha256=original.sha(p),cached_logit_spot_max_abs=err,buffer_sha256=initial_buffers,comparison_state_sha256=compact['sha256'],design_sha256=original.sha(HERE/'design_lock.json'),seconds=time.monotonic()-start))


def seal():
    out={}
    for s in SEEDS:
        p=HERE/'runs'/f's{s}'; r=read(p/'done.json');assert r['sha256']==original.sha(p/f'{ARM}.pt') and r['design_sha256']==original.sha(HERE/'design_lock.json');out[str(s)]=r
    original.write(HERE/'training_lock.json',dict(utc=datetime.now(timezone.utc).isoformat(),design_sha256=original.sha(HERE/'design_lock.json'),outputs=out))


def fit_one(s):
    with (HERE/f's{s}.log').open('w') as log:subprocess.run([sys.executable,str(Path(__file__).resolve()),'fit','--seed',str(s)],stdout=log,stderr=subprocess.STDOUT,check=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['freeze','fit','queue','seal']);p.add_argument('--seed',type=int,choices=SEEDS);args=p.parse_args();torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.set_default_dtype(torch.float32);torch.backends.nnpack.set_flags(False)
    if args.stage=='freeze':freeze()
    elif args.stage=='fit':fit(args.seed)
    elif args.stage=='seal':seal()
    else:
        if not (INIT/'evaluation_verified.json').is_file():raise RuntimeError('Previous evaluation is still running')
        with ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(fit_one,SEEDS))
        seal()
