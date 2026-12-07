"""Five matched controls for privileged and decoupled distillation in 53-way students."""
import copy,math,sys
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import paired as p
from readout import StudentFamily
from decisions import confirm
ARMS=('stats_KL','ppi_shuffled','stats_shuffled','ppi_DKD','stats_DKD')

def dkd(z,q,y,check=False):
    logp=(z/2).log_softmax(1)
    i=torch.arange(len(y))
    trueq=q[i,y].clamp(1e-8,1-1e-7)
    truep=logp[i,y].exp().clamp(1e-8,1-1e-7)
    binary=trueq*(trueq.log()-truep.log())+(1-trueq)*(torch.log1p(-trueq)-torch.log1p(-truep))
    mask=F.one_hot(y,53).bool()
    # Explicitly renormalize non-targets, without subtracting two nearly equal log probabilities.
    conditional=(z/2).masked_fill(mask,-1e9).log_softmax(1)
    nq=q.masked_fill(mask,0.)
    nq=nq/nq.sum(1,keepdim=True).clamp_min(1e-30)
    rest=(nq*(nq.clamp_min(1e-30).log()-conditional)).sum(1)
    if check:
        standard=F.kl_div(logp,q,reduction='none').sum(1)
        torch.testing.assert_close(binary+(1-trueq)*rest,standard,rtol=2e-4,atol=2e-5)
    return (binary+2*rest).mean()

def targets(seed,x,y,hidx,march):
    src=p.original.OLD/'data_m/expanded'
    stats=np.concatenate((np.load(src/'stats.npy',mmap_mode='r')[hidx],march['stats']))
    month=np.r_[np.load(src/'month.npy',mmap_mode='r')[hidx],np.full(len(march['y']),202503)]
    oldq=p.prepare_targets(seed,x,hidx,march)['march']
    source=p.original.PREVIOUS/'march_refresh/teacher/stats_march/selected.json'
    rec=p.core.read(source)['runs'][str(seed)]
    assert p.core.sha(rec['path'])==rec['sha256']
    model=p.original.StatsJointPredictor(rec['path'])
    assert model.use_stats
    q=model.prob({'X':x,'stats':stats}).astype('f4')
    np.testing.assert_allclose(q.sum(1),1.,atol=2e-5)
    temp=torch.from_numpy(q).clamp_min(1e-30).sqrt()
    temp/=temp.sum(1,keepdim=True)
    perm=np.arange(len(x))
    rng=np.random.default_rng(seed+77511)
    for m in np.unique(month):
        for c in range(53):
            loc=np.flatnonzero((month==m)&(y.numpy()==c))
            if len(loc)>1:
                order=rng.permutation(loc)
                perm[order]=np.roll(order,1)
    assert np.array_equal(month,month[perm]) and torch.equal(y,y[perm])
    assert np.array_equal(np.sort(perm),np.arange(len(perm)))
    p.receipt(f'privileged/target_{seed}.json',dict(stats_source=p.core.sha(source),stats_model=rec['sha256'],
            x_hash=p.digest_array(x),y_hash=p.digest_array(y.numpy()),stats_hash=p.digest_array(stats),
            target_hash=p.digest_array(temp.numpy()),perm_hash=p.digest_array(perm),
            agreement=float((temp.argmax(1)==oldq.argmax(1)).float().mean()),
            moved=int((perm!=np.arange(len(perm))).sum()),rows=len(perm)))
    return {'stats_KL':temp,'ppi_shuffled':oldq[perm], 'stats_shuffled':temp[perm],'ppi_DKD':oldq,'stats_DKD':temp}

def train(seed):
    p.core.setup(1)
    bindings=p.core.read(p.HERE/'design_lock.json')
    p.receipt('privileged/design.json',dict(base=p.freeze_design(),arms=list(ARMS),code=p.core.sha(__file__),
                protocol=p.core.sha(HERE/'PLAN.md'),seeds=list(p.SEEDS)))
    x,y,hidx,march=p.original.dataset()
    qq=targets(seed,x,y,hidx,march)
    batches=p.original.draw(seed,len(hidx),march)
    vals={m:p.core.load_data(f'val_{m}') for m in p.original.MONTHS}
    for name in p.NAMES:
        file=HERE/f'{name}_{seed}.json'
        if file.exists():continue
        _,base,feats,codes,valid,mean,std=p.get_inputs(seed,name,x,vals)
        torch.manual_seed(seed+59123)
        init=p.original.PatternReadout(name,feats.shape[1])
        result={}
        for arm in ARMS:
            net=copy.deepcopy(init)
            ema=copy.deepcopy(init).eval().requires_grad_(False)
            opt=torch.optim.AdamW(net.parameters(),weight_decay=.002)
            for step,ix in enumerate(batches,1):
                delta=net(feats[ix],codes[ix])
                z=base[ix]+delta
                target=qq[arm][ix]
                if arm.endswith('_DKD'):
                    soft=dkd(z,target,y[ix],check=step in (1,len(batches)))
                else:soft=F.kl_div((z/2).log_softmax(1),target,reduction='batchmean')
                loss=.65*F.cross_entropy(z,y[ix],label_smoothing=.01)+.35*4*soft+.003*delta.square().mean()
                lr=.0015*(.15+.85*.5*(1+math.cos(math.pi*(step-1)/len(batches))))
                p.original.step_optimizer(net,ema,opt,loss,lr)
            ck=HERE/f'{name}_{seed}_{arm}.pt'
            torch.save(dict(model=ema.state_dict(),mean=mean,std=std),ck)
            scores={}
            with torch.no_grad():
                for m,(b,f,_,c) in valid.items():
                    d=torch.cat([ema(f[i:i+512],c[i:i+512]) for i in range(0,len(f),512)])
                    scores[str(m)]=p.original.score(vals[m],(b+p.FRACTION[name]*d).argmax(1))
            result[arm]=dict(file=ck.name,sha256=p.core.sha(ck),validation=scores)
            print(seed,name,arm,scores,flush=True)
        p.core.dump(file,result)

if __name__=='__main__':
    for seed in p.SEEDS:train(seed)
