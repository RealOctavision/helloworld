"""A single folded output-row update for the real 595134-parameter student."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import math
import sys
import time
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
STUDY=HERE.parent
D=STUDY.parent
ROOT=D.parents[1]
sys.path.insert(0,str(D/'secondary_recovery53'))
import model as m
sys.path.insert(0,str(D/'secondary_route53'))
from assess import order_by_hash
p=m.p
CODES=np.array([36,40,25,31,48,26,27,35,50,32,37,43,28])
SALT=20261107053
ARMS=('self','special')

def stamp():return datetime.now(timezone.utc).isoformat()
def sha(f):
    with Path(f).open('rb') as fd:return hashlib.file_digest(fd,'sha256').hexdigest()
def read(f):return json.loads(Path(f).read_text())
def write(name,rec):
    dest=HERE/name;assert not dest.exists(),dest
    t=dest.with_suffix('.tmp')
    t.write_text(json.dumps(rec,indent=2,ensure_ascii=False,allow_nan=False)+'\n');t.replace(dest)
def layer(net):
    lin=net.head.head.net[-1]
    assert isinstance(lin,torch.nn.Linear) and lin.weight.shape==(53,64) and lin.bias.shape==(53,)
    return lin
def load(seed,arm):
    assert seed in (501,502) and arm in ('self','special','original')
    net=m.Standalone(seed,False)
    if arm!='original':
        doc=read(HERE/f'seed_{seed}.json')['arms'][arm]
        f=HERE/f'{arm}_{seed}.pt';assert sha(f)==doc['checkpoint']
        net.load_state_dict(torch.load(f,weights_only=True,map_location='cpu'))
        assert m.tensors_sha(net.state_dict())==doc['final']
    return net.eval()

def inputs():
    dest=HERE/'inputs.npz'
    assert not dest.exists()
    legacy=ROOT/'side_experiments/2026-11-06_specificity53/students'
    refs=read(legacy/'training_s501.json')
    bank=ROOT/'side_experiments/2026-11-06_overnight53/data_m'
    cfg=read(bank/'expanded_manifest.json')
    idxsrc=ROOT/'side_experiments/2026-11-06_drift_followup/students/train_indices.npy'
    march=ROOT/'side_experiments/2026-11-05_all_services/benchmark/data/val_202503.npz'
    assert sha(idxsrc)==refs['history_index_sha'] and sha(march)==refs['march_sha']
    for n in ('expanded/id.npy','expanded/X.npy'):assert sha(bank/n)==cfg['files'][n]
    ix=np.load(idxsrc)
    with np.load(march) as z:mx=z['X'];mi=z['id']
    hx=np.load(bank/'expanded/X.npy',mmap_mode='r')
    hi=np.load(bank/'expanded/id.npy',mmap_mode='r')[ix]
    ids=np.concatenate((hi,mi));assert len(ids)==138317 and not len(np.intersect1d(hi,mi))
    unique_id,first=np.unique(ids,return_index=True)
    take=first[order_by_hash(unique_id,SALT)[:32768]];early=take<len(ix)
    x=np.empty((len(take),3,30),dtype='f4');x[early]=hx[ix[take[early]]];x[~early]=mx[take[~early]-len(ix)]
    np.savez_compressed(dest,X=x,id=ids[take],source_index=take)
    write('inputs.json',dict(utc=stamp(),plan=sha(HERE/'PLAN.md'),code=sha(__file__),file=sha(dest),
          src_ids=cfg['files']['expanded/id.npy'],src_x=cfg['files']['expanded/X.npy'],student_historical_indices=sha(idxsrc),
          march_source=sha(march),history_pool=len(hi),march_pool=len(mi),unique_candidate_ids=len(unique_id),original_history_repeated_indices=len(ix)-len(np.unique(ix)),history_chosen=int(early.sum()),march_chosen=int((~early).sum()),
          id_order=p.digest_array(ids[take]),x_order=p.digest_array(x),fields=['X','id'],labels_read=0))

@torch.no_grad()
def parts(net,x):
    hidden=[];lo=[]
    hook=layer(net).register_forward_pre_hook(lambda mod,args:hidden.append(args[0].detach().cpu()))
    try:
        for k in range(0,len(x),256):lo.append(net(torch.as_tensor(np.ascontiguousarray(x[k:k+256],dtype='f4'))).detach().cpu())
    finally:hook.remove()
    return torch.cat(lo),torch.cat(hidden)

def features(seed):
    p.core.setup(1)
    rec=read(HERE/'inputs.json');assert rec['file']==sha(HERE/'inputs.npz')
    with np.load(HERE/'inputs.npz') as z:x=z['X'];ids=z['id']
    net=load(seed,'original')
    z,h=parts(net,x)
    assert h.shape==(len(ids),64)
    prob=z.softmax(1).numpy()
    from student_predictor import make_predictor
    ref=make_predictor(seed,{'model':m.NAME})({'X':x[:256]})
    np.testing.assert_array_equal(prob[:256],ref)
    gate=np.flatnonzero(np.isin(prob.argmax(1),CODES))
    f=HERE/f'features_{seed}.npz'
    np.savez_compressed(f,logits=z.numpy(),hidden=h.numpy(),ix=gate,id=ids)
    write(f'features_{seed}.json',dict(utc=stamp(),features=sha(f),inputs=rec['file'],rows=len(ids),routed=len(gate),
         base=m.SPEC['runs'][str(seed)],initial=m.tensors_sha(net.state_dict()),live_256_probability_parity=True))

def train(seed):
    p.core.setup(1);tic=time.monotonic();rng=np.random.default_rng(seed+4500)
    src=read(HERE/f'features_{seed}.json');expert=read(HERE/f'expert_{seed}.json')
    f=HERE/f'features_{seed}.npz';ef=HERE/f'expert_{seed}.npz'
    assert sha(f)==src['features']==expert['features'] and sha(ef)==expert['file']
    with np.load(f) as a:
        logits=torch.tensor(a['logits'],dtype=torch.float64);hidden=torch.tensor(a['hidden'],dtype=torch.float64);ix=a['ix'];ids=a['id']
    with np.load(ef) as a:
        np.testing.assert_array_equal(a['id'],ids[ix]);exp=torch.as_tensor(a['prob'],dtype=torch.float64)
    assert len(logits)==32768 and len(ix)==expert['routed']
    q0=logits.softmax(1);q1=q0.clone();rows=torch.as_tensor(ix[:,None]);cols=torch.as_tensor(CODES[None,:])
    entries=q0[rows,cols];mass=entries.sum(1,keepdims=True)
    exp=exp/exp.sum(1,keepdims=True)
    local=.5*entries+.5*mass*exp
    q1[rows,cols]=local
    torch.testing.assert_close(q1.sum(1),torch.ones(len(q1),dtype=q1.dtype))
    np.testing.assert_array_equal(q0.argmax(1).numpy()[ix],CODES[entries.argmax(1).numpy()])
    same=torch.ones_like(q0,dtype=torch.bool);same[rows,cols]=False
    assert torch.equal(q0[same],q1[same])
    flat=q0.argmax(1).numpy();hard=flat.copy();hard[ix]=CODES[local.argmax(1).numpy()]
    schedule=np.concatenate([rng.permutation(len(ids)) for _ in range(4)]).reshape(-1,256)
    assert schedule.shape==(512,256)
    record=dict(utc_start=stamp(),seed=seed,inputs_ref=sha(HERE/'inputs.json'),prereg=sha(HERE/'PLAN.md'),source_ref=sha(HERE/f'features_{seed}.json'),
         expert_ref=sha(HERE/f'expert_{seed}.json'),n=len(ids),routed=len(ix),route_parent_disagreements=int(np.sum(hard!=flat)),
         full_soft_argmax_versus_forced_route=int(np.sum(q1.argmax(1).numpy()!=hard)),batch_hash=p.digest_array(schedule),
         parent_target_hash=p.digest_array(q0.numpy()),special_target_hash=p.digest_array(q1.numpy()),buffered_torch_threads=torch.get_num_threads(),arms={})
    for arm,targ in [('self',q0),('special',q1)]:
        net=load(seed,'original')
        initial=net.state_dict();begin=m.tensors_sha(initial);assert begin==src['initial']
        w=torch.nn.Parameter(torch.zeros((13,64),dtype=torch.float64));b=torch.nn.Parameter(torch.zeros(13,dtype=torch.float64))
        opt=torch.optim.AdamW([w,b],lr=.002,weight_decay=0)
        trace=[];ss=time.monotonic()
        for step,ii in enumerate(schedule):
            opt.param_groups[0]['lr']=.0002+(.002-.0002)*.5*(1+math.cos(math.pi*step/511))
            cur=logits[ii].clone()
            cur[:,CODES]=cur[:,CODES]+.85*torch.nn.functional.linear(hidden[ii],w,b)
            logt=cur.log_softmax(1);pr=cur.detach().softmax(1);target=targ[ii]
            g=(pr-target)/len(ii)
            if step==0:
                check=torch.autograd.grad(torch.nn.functional.kl_div(logt,target,reduction='batchmean'),cur,retain_graph=True)[0]
                torch.testing.assert_close(check,g,atol=1e-14,rtol=1e-10)
            regular=.1*(w.square().sum()+b.square().sum())/(13*65)
            opt.zero_grad(set_to_none=True)
            torch.autograd.backward((cur,regular),(g,torch.ones_like(regular)))
            gn=torch.nn.utils.clip_grad_norm_([w,b],1,error_if_nonfinite=True)
            opt.step()
            if step in (0,127,255,383,511):
                trace.append(dict(step=step+1,kl=float(torch.nn.functional.kl_div(logt.detach(),target,reduction='batchmean')),
                                  reg=float(regular.detach()),grad=float(gn)))
        with torch.no_grad():
            affine=layer(net);nw=affine.weight.detach().clone();nb=affine.bias.detach().clone()
            nw[CODES]+=w.float();nb[CODES]+=b.float()
            affine.weight.copy_(nw);affine.bias.copy_(nb)
        orig=load(seed,'original')
        changed={}
        for (n,t),(n0,u) in zip(net.state_dict().items(),orig.state_dict().items()):
            assert n==n0
            if torch.any(t!=u):
                changed[n]=int((t!=u).sum())
                assert n in ('head.head.net.4.weight','head.head.net.4.bias')
                untouched=np.setdiff1d(np.arange(53),CODES)
                assert torch.equal(t[untouched],u[untouched])
        assert (not changed) if arm=='self' else (len(changed)==2 and sum(changed.values())<=845)
        with np.load(HERE/'inputs.npz') as z:trial=z['X'][:512]
        actual,_=parts(net,trial)
        reconstructed=logits[:len(trial)].clone();reconstructed[:,CODES]+=.85*torch.nn.functional.linear(hidden[:len(trial)],w,b)
        err=float((actual.double()-reconstructed.detach()).abs().max())
        assert err<1e-4 and torch.equal(actual.argmax(1),reconstructed.argmax(1))
        cp=HERE/f'{arm}_{seed}.pt';torch.save(net.state_dict(),cp)
        record['arms'][arm]=dict(initial=begin,final=m.tensors_sha(net.state_dict()),checkpoint=sha(cp),active=m.count(net),
          trainable=845,changed=changed,trace=trace,max_logit_fold_error=err,bn_and_other_weights_identical=True,seconds=time.monotonic()-ss)
        print(seed,arm,changed,err,flush=True)
    record['total_seconds']=time.monotonic()-tic;record['utc_end']=stamp()
    write(f'seed_{seed}.json',record)

if __name__=='__main__':
    if sys.argv[1]=='inputs':inputs()
    else:{'features':features,'train':train}[sys.argv[1]](int(sys.argv[2]))
