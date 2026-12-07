"""Bounded local checks: four-update/two-pass fitting and exact interruption resume.

Uses synthetic 20-class data; never evaluates research test months. Existing
teacher checkpoints, if present, are used only for a four-row forward parity check.
"""
import argparse
import importlib.util
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from models import Teacher, augment, make_student, objective
from train_campaign import array_digest, digest, dump, fit, state_digest

HERE = Path(__file__).resolve().parent


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();out=args.output.resolve()
    if out.exists():
        raise FileExistsError('Preserve earlier smoke: '+str(out))
    out.mkdir(parents=True)
    torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    checks={}
    old=load_module('autonomous_smoke_previous_student',HERE.parent/'2026-11-02_student_followup/followup_models.py')
    model=make_student(20,401);prior=old.make_model(20,'hybrid',401)
    assert state_digest(model)==state_digest(prior)
    checks['legacy_student_initial_exact']=True
    rng=np.random.default_rng(20261105)
    def data(n,offset):
        x=np.zeros((n,3,30),np.float32)
        x[:,0,:12]=rng.integers(0,100,(n,12));x[:,0,0]=0
        x[:,1,:12]=rng.choice([-1,1],(n,12))
        x[:,2,:12]=rng.integers(1,1501,(n,12))
        return dict(X=x,y=np.arange(n,dtype=np.int64)%20,id=np.arange(offset,offset+n,dtype=np.int64))
    train,val=data(40,1000),data(20,2000)
    np.savez_compressed(out/'train.npz',**train);np.savez_compressed(out/'validation.npz',**val)
    x=torch.tensor(train['X'])
    with torch.no_grad():
        model.eval();prior.eval();assert torch.equal(model(x),prior(x))
    checks['legacy_student_forward_exact']=True
    a=augment(x,torch.Generator().manual_seed(40401));b=augment(x,torch.Generator().manual_seed(40401))
    assert torch.equal(a,b) and torch.equal(a[:,:2],x[:,:2]) and torch.equal(a[:,2][x[:,1]==0],x[:,2][x[:,1]==0])
    checks['paired_jitter_and_padding']=True
    logits=torch.randn(5,20,requires_grad=True);tl=torch.randn(5,20);y=torch.tensor([0,1,2,2,3]);w=torch.linspace(.2,2.,20)
    ce=(F.cross_entropy(logits,y,reduction='none')*w[y]).sum()/w[y].sum()
    zero,_=objective(logits,y,w,teacher_logits=tl,alpha=0)
    assert torch.equal(ce,zero)
    kl=(F.kl_div(F.log_softmax(logits/2,1),F.softmax(tl/2,1),reduction='none').sum(1)*w[y]).sum()/w[y].sum()*4
    loss,_=objective(logits,y,w,teacher_logits=tl,alpha=.5,temperature=2)
    assert torch.allclose(loss,.5*ce+.5*kl,atol=1e-7,rtol=0)
    checks['weighted_kd_formula_and_alpha_zero']=True
    now=datetime.now(timezone.utc)
    deadlines={k:(now+timedelta(minutes=m)).isoformat() for k,m in [('no_new_job_utc',10),('training_stop_utc',11),('recovery_deadline_utc',12)]}
    job=dict(id='fit',train_path='train.npz',validation_path='validation.npz',seed=401,variant='ce',
             max_updates=4,warmup_updates=1,eval_every=2,checkpoint_every=2,batch_size=20,
             lr=.003,weight_decay=.0001,gamma=1.,selection_metric='uniform_macro_f1')
    protocol=dict(classes=[f'class{i}' for i in range(20)],jobs=[job],deadlines=deadlines,allow_cpu_smoke=True)
    dump(out/'protocol.json',protocol)
    with torch.backends.nnpack.flags(enabled=False):
        direct=fit(job,protocol,out,out/'uninterrupted',torch.device('cpu'))
        try:
            fit(job,protocol,out,out/'resumed',torch.device('cpu'),stop_after_updates=2)
        except TimeoutError:
            pass
        else:
            raise AssertionError('Simulated interruption did not stop')
        resumed=fit(job,protocol,out,out/'resumed',torch.device('cpu'),resume=True)
    ca=torch.load(out/'uninterrupted/fit/last.pt',map_location='cpu',weights_only=True)
    cb=torch.load(out/'resumed/fit/last.pt',map_location='cpu',weights_only=True)
    assert all(torch.equal(v,cb['model'][k]) for k,v in ca['model'].items())
    assert direct['completed_updates']==resumed['completed_updates']==4
    assert direct['examples_seen']==resumed['examples_seen']==80
    for name in ['training','validation']:
        a=np.load(out/f'uninterrupted/fit/{name}_predictions.npz');b=np.load(out/f'resumed/fit/{name}_predictions.npz')
        assert all(np.array_equal(a[k],b[k]) for k in ['id','y','logits'])
    checks['two_pass_80_examples_four_updates']=True
    checks['exact_resume_weights_logits_and_selection']=True
    teacher_path=HERE.parent/'2026-11-02_q1_teacher_kd/recovered/google_q1matched5000_teacher_e500_s301/best.pt'
    if teacher_path.exists():
        legacy_dir=HERE.parent/'2026-11-02_q1_teacher_kd';sys.path.insert(0,str(legacy_dir))
        legacy=load_module('autonomous_smoke_previous_teacher',legacy_dir/'models.py')
        cp=torch.load(teacher_path,map_location='cpu',weights_only=True)
        new=Teacher(20).eval();new.load_state_dict(cp['model'],strict=True)
        old_teacher=legacy.make_model(20,'teacher',301).eval();old_teacher.load_state_dict(cp['model'],strict=True)
        with torch.inference_mode(),torch.backends.nnpack.flags(enabled=False):
            a,b=new(x[:4]),old_teacher(x[:4])
        assert torch.equal(a,b)
        assert sum(p.numel() for p in new.parameters())==695593
        checks['legacy_stable_teacher_exact_four_row_forward']=True
    checks.update(passed=True,formal_fits=0,scope='Synthetic bounded CPU validation only; no research quality claim',
                  torch=str(torch.__version__),source_sha256={n:digest(HERE/n) for n in ['models.py','train_campaign.py','tests_or_smoke.py']})
    dump(out/'checks.json',checks);print(json.dumps(checks,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
