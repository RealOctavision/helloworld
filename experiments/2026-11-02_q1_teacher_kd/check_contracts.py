"""Focused CPU contract checks: tiny isolated updates, never formal training."""
import copy
import json
import torch
from torch.nn import functional as F
from campaign import HERE, canonical_model, load_inputs, dump, state_digest
from models import augment, weighted_loss


def main():
    torch.set_num_threads(1)
    protocol=json.loads((HERE/'protocol.json').read_text())
    cejob=next(j for j in protocol['jobs'] if j['variant']=='student_ce')
    kdjob=next(j for j in protocol['jobs'] if j['variant']=='student_kd')
    teacherjob=next(j for j in protocol['jobs'] if j['variant']=='teacher')
    train,_,_=load_inputs(cejob,protocol)
    x=torch.tensor(train['X'][:32]);y=torch.tensor(train['y'][:32])
    a,ai=canonical_model(cejob,20);b,bi=canonical_model(kdjob,20)
    assert ai['initial_state_sha256']==bi['initial_state_sha256']
    teacher,_=canonical_model(teacherjob,20);teacher.eval().requires_grad_(False)
    ga=torch.Generator().manual_seed(40301);gb=torch.Generator().manual_seed(40301)
    xa=augment(x,ga);torch.rand(1000);xb=augment(x,gb)
    assert torch.equal(xa,xb), 'Independent augmentation stream changed'
    assert torch.equal(x[:,0],xa[:,0]) and torch.equal(x[:,1],xa[:,1])
    mask=x[:,1]!=0
    assert torch.equal(x[:,2][~mask],xa[:,2][~mask])
    assert (xa[:,2][mask]>=1).all() and (xa[:,2][mask]<=1500).all()
    saved=ga.get_state();next_a=augment(x,ga);ga.set_state(saved)
    assert torch.equal(next_a,augment(x,ga)), 'Augmentation resume differs'
    w=torch.arange(1,21,dtype=torch.float32);w/=w.mean()
    opa=torch.optim.AdamW(a.parameters(),lr=.003,weight_decay=.0001)
    opb=torch.optim.AdamW(b.parameters(),lr=.003,weight_decay=.0001)
    with torch.no_grad():tl=teacher(xa)
    za=a(xa);zb=b(xb)
    la=F.cross_entropy(za,y,weight=w);lb=weighted_loss(zb,y,w,tl,alpha=0)
    torch.testing.assert_close(la,lb,rtol=1e-6,atol=1e-6)
    la.backward();lb.backward();opa.step();opb.step()
    for name,value in a.state_dict().items():torch.testing.assert_close(value,b.state_dict()[name],rtol=1e-5,atol=1e-6)
    assert all(p.grad is None for p in teacher.parameters())
    z=torch.randn(20,20,requires_grad=True);yy=torch.arange(20);tt=torch.randn(20,20,requires_grad=True)
    loss=weighted_loss(z,yy,w,tt,.5,1.)
    ref_ce=F.cross_entropy(z,yy,weight=w)
    ref_kl=(F.kl_div(z.log_softmax(1),tt.detach().softmax(1),reduction='none').sum(1)*w[yy]).sum()/w[yy].sum()
    torch.testing.assert_close(loss,.5*(ref_ce+ref_kl))
    loss.backward();assert tt.grad is None and torch.isfinite(z.grad).all()
    teacher.requires_grad_(True).train()
    before={n:v.clone() for n,v in teacher.named_buffers() if 'running_' in n or 'num_batches_tracked' in n}
    output=teacher(xa);tiny=weighted_loss(output,y,w);tiny.backward()
    assert all(torch.isfinite(p.grad).all() for p in teacher.parameters() if p.grad is not None)
    for name,value in teacher.named_buffers():
        if name in before:assert torch.equal(value,before[name]),name
    result=dict(passed=True,formal_fits=0,local_scope='32-example isolated contract checks only, no fit/epochs or production checkpoint',
                parameters_teacher=sum(p.numel() for p in teacher.parameters()),parameters_student=sum(p.numel() for p in a.parameters()),
                student_initial_sha256=ai['initial_state_sha256'],
                checks=['same CE/KD initial state','shared jitter values and mask','independent RNG stream','jitter resume state',
                        'alpha0 loss and optimizer-step equivalence','weighted KL normalization','teacher gradient detached in KD',
                        'teacher BN statistics fixed','finite teacher forward/backward'])
    dump(HERE/'local_contract_checks.json',result)
    print(json.dumps(result))


if __name__=='__main__':main()
