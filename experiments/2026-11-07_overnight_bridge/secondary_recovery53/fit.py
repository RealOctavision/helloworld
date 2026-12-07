"""Fit the fixed 800-update full / compressed pairs, without reading their confirmation data."""
import hashlib
import math
import time
from datetime import datetime, timezone

from model import *
from torch.nn import functional as F
from student_predictor import make_predictor

STEPS = 800
FITTED = ('full_kd','rank_kd','rank_ce')


def store(path,value):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,indent=2,sort_keys=True,ensure_ascii=False)+'\n')
    tmp.replace(path)


def batches(seed, history_n, march_y):
    gen=np.random.default_rng(seed+20261107)
    h=gen.integers(history_n,size=(STEPS,80))
    labels=gen.integers(53,size=(STEPS,32))
    recent=np.empty_like(labels)
    for c in range(53):
        loc=labels==c
        recent[loc]=gen.choice(np.flatnonzero(march_y==c),size=loc.sum(),replace=True)+history_n
    return np.concatenate((h,recent),axis=1)


def frozen_buffers(net):
    vals={k:v for k,v in net.state_dict().items() if k.endswith(('running_mean','running_var','num_batches_tracked'))}
    return tensors_sha(vals)


def train(seed):
    assert seed in (501,502)
    here=HERE
    assert not (here/f'seed_{seed}.json').exists()
    p.core.setup(1)
    x,y,hist,march=p.original.dataset()
    meta=p.core.read(p.HERE/f'targets_{seed}.json')
    assert meta['order_input_hash']==p.digest_array(x)
    assert (len(hist),len(march['y']))==(meta['history'],meta['march'])
    src=p.HERE/f'targets_{seed}.npz'
    assert p.core.sha(src)==meta['sha256']
    with np.load(src) as z:q=torch.from_numpy(z['fusion'])
    torch.testing.assert_close(q.sum(1),torch.ones(len(y)),rtol=1e-5,atol=1e-6)
    # Compare cached T=2 targets to live fusion on both history and March.
    ix=np.r_[np.arange(12),len(hist)+np.arange(12)]
    pp=p.fusion.make_pair_predictor(seed)({'X':x[ix]})[1]
    softened=np.sqrt(pp.clip(1e-30));softened/=softened.sum(1,keepdims=True)
    direct_error=float(abs(softened-q[ix].numpy()).max())
    np.testing.assert_allclose(softened,q[ix].numpy(),atol=7e-6,rtol=2e-4)
    data=torch.as_tensor(np.ascontiguousarray(x,dtype='f4'))
    idx=batches(seed,len(hist),march['y'])
    row_hash=p.digest_array(idx)
    start_utc=datetime.now(timezone.utc).isoformat()
    record=dict(seed=seed,start_utc=start_utc,
                files={pname:p.core.sha(here/pname) for pname in ('PLAN.md','model.py','fit.py')},
                teacher_lock=p.core.sha(p.LEGACY/'teacher/FROZEN.json'),student_lock=p.core.sha(p.LEGACY/'students/selected.json'),
                source=SPEC['runs'][str(seed)],teacher_target_file=meta['sha256'],teacher_target_values=p.digest_array(q.numpy()),
                live_teacher_target_max_error=direct_error,historical_index=p.digest_array(hist),
                order_input=p.digest_array(x),order_label=p.digest_array(y.numpy()),rows=len(y),
                draws=row_hash,unique_drawn_rows=len(np.unique(idx)),presentations=idx.size,
                drawn_by_class=np.bincount(y.numpy()[idx.ravel()],minlength=53).tolist(),arms={})
    parity_net=load_variant(seed,'original')
    px=x[np.linspace(0,len(y)-1,257,dtype='i8')]
    with torch.no_grad():
        prob=torch.cat([parity_net(torch.as_tensor(px[i:i+256],dtype=torch.float32)).softmax(1) for i in range(0,len(px),256)]).numpy()
        legacy=make_predictor(seed,{'model':NAME})({'X':px})
        assert np.array_equal(prob,legacy)
    record['parity']=dict(rows=len(px),hard_discrepancies=0,max_probability_error=0.0)
    del parity_net
    for arm in FITTED:
        net=Standalone(seed,low_rank=arm!='full_kd')
        initial=tensors_sha(net.state_dict())
        bn_initial=frozen_buffers(net)
        net.fit_mode()
        opt=torch.optim.AdamW(net.parameters(),lr=.00006,weight_decay=.00015)
        gen=torch.Generator().manual_seed(seed+746212)
        torch.manual_seed(seed+728013)
        timers=time.monotonic()
        augment_hash=hashlib.sha256(); rng_hash=hashlib.sha256()
        logs=[]
        for i,rows in enumerate(idx):
            xb=data[rows].clone()
            if i%2==0:
                noise=torch.randint(-8,9,(len(rows),30),generator=gen)
                xb[:,2]=torch.where(xb[:,1]!=0,(xb[:,2]+noise).clamp(1,1500),0)
            augment_hash.update(xb.numpy().tobytes())
            rng_hash.update(torch.get_rng_state().numpy().tobytes())
            lr=.000015 + (.00006-.000015)*.5*(1+math.cos(math.pi*i/(STEPS-1)))
            opt.param_groups[0]['lr']=lr
            pred=net(xb)
            ce=F.cross_entropy(pred,y[rows],label_smoothing=.015)
            if arm=='rank_ce':
                loss=ce
            else:
                kl=F.kl_div((pred/2).log_softmax(1),q[rows],reduction='batchmean')
                loss=.65*ce+.35*4*kl
            opt.zero_grad(set_to_none=True);loss.backward()
            if i==0:assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in net.parameters())
            norm=torch.nn.utils.clip_grad_norm_(net.parameters(),3,error_if_nonfinite=True)
            opt.step()
            if i in (0,199,399,599,799):
                logs.append(dict(step=i+1,lr=lr,loss=loss.item(),grad_norm=float(norm)))
                print('fit',seed,arm,i+1,round(time.monotonic()-timers,1),flush=True)
        assert bn_initial==frozen_buffers(net)
        net.eval()
        cp=here/f'{arm}_{seed}.pt'
        torch.save(net.state_dict(),cp)
        record['arms'][arm]=dict(initial=initial,final=tensors_sha(net.state_dict()),checkpoint_sha=p.core.sha(cp),
                                  batch_sha=row_hash,augmented_input_sha=augment_hash.hexdigest(),dropout_sha=rng_hash.hexdigest(),
                                  input_target_count=idx.size,active_params=count(net),bn_initial_final=bn_initial,
                                  seconds=round(time.monotonic()-timers,2),steps=logs,SVD=net.factorization)
    rows=list(record['arms'].values())
    for field in ('batch_sha','augmented_input_sha','dropout_sha','bn_initial_final'):
        assert len({v[field] for v in rows})==1,field
    assert record['arms']['rank_ce']['initial']==record['arms']['rank_kd']['initial']
    assert record['arms']['rank_kd']['final']!=record['arms']['rank_ce']['final']
    record['end_utc']=datetime.now(timezone.utc).isoformat()
    store(here/f'seed_{seed}.json',record)


if __name__=='__main__':
    train(int(sys.argv[1]))
