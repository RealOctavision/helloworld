"""Real MPS GeM gradients and dropout checkpoint continuation; no quality claim."""
import json,sys,tempfile
from pathlib import Path
import numpy as np
import torch
root=Path(sys.argv[1]).resolve();sys.path.insert(0,str(root))
import run_experiment as run
from model import StableGeM,prepare_inputs

def main():
 device=run.configure_device('mps',2)
 # Catch accidentally detached CPU GeM transfers, FP32 pooling, or missing p gradient.
 torch.manual_seed(123)
 x=(torch.rand(4,16,30)*8).requires_grad_()
 cpu=StableGeM(1,p=2.3,learnable_p=True)
 a=cpu(x);a.square().mean().backward()
 gpu=StableGeM(1,p=2.3,learnable_p=True).to(device)
 z=x.detach().to(device).requires_grad_();b=gpu(z);b.square().mean().backward()
 torch.testing.assert_close(a,b.cpu(),rtol=1e-5,atol=1e-6)
 torch.testing.assert_close(x.grad,z.grad.cpu(),rtol=1e-5,atol=1e-6)
 torch.testing.assert_close(cpu.p.grad,gpu.p.grad.cpu(),rtol=1e-5,atol=1e-6)
 # Use real inputs, small synthetic labels. Teacher dropout exercises MPS RNG.
 with np.load(root/'data/train_seed42.npz',allow_pickle=False) as source:
  x=torch.from_numpy(prepare_inputs(source['X'][:12]))
 def split(lo,hi):
  y=np.arange(lo,hi)%4
  return dict(x=x[lo:hi],y=y,labels=torch.from_numpy(y),id=np.arange(lo,hi),date=np.full(hi-lo,'fixture'))
 train,validation=split(0,8),split(8,12)
 config=dict(name='mps_resume_check',epochs=3,seed=42,batch=4,lr=.001,weight_decay=.0001,patience=0,selection='macro_f1',alpha=.5,tau=2.)
 identity=dict(fixture='real PPI, synthetic labels, not a model quality evaluation')
 classes=['a','b','c','d']
 with tempfile.TemporaryDirectory(prefix='mps_resume_check_') as tmp:
  tmp=Path(tmp)
  run.stage_train(tmp/'full',run.build_teacher('base',4,42),train,validation,classes,config,identity,device)
  original=run.log
  def interrupt(event,**values):
   if event=='epoch' and values['epoch']==1: raise KeyboardInterrupt('simulated interruption after atomic save')
  run.log=interrupt
  try:
   run.stage_train(tmp/'resumed',run.build_teacher('base',4,42),train,validation,classes,config,identity,device)
  except KeyboardInterrupt: pass
  else: raise AssertionError('Did not exercise interruption')
  finally:run.log=original
  checkpoint=torch.load(tmp/'resumed/last.pt',map_location='cpu',weights_only=True)
  assert checkpoint['epoch']==1 and checkpoint['mps_rng'].dtype==torch.uint8
  torch.rand(100,device=device) # Deliberately disturb MPS RNG before restore.
  restored_model=run.build_teacher('base',4,42)
  observed=[]
  def before_first_batch(module,inputs):
   if observed: return
   assert torch.equal(torch.mps.get_rng_state(),checkpoint['mps_rng'])
   for name,value in module.state_dict().items():
    assert torch.equal(value.cpu(),checkpoint['model'][name]),name
   observed.append(True)
  hook=restored_model.register_forward_pre_hook(before_first_batch)
  run.stage_train(tmp/'resumed',restored_model,train,validation,classes,config,identity,device)
  hook.remove();assert observed
  full=torch.load(tmp/'full/last.pt',map_location='cpu',weights_only=True)
  resumed=torch.load(tmp/'resumed/last.pt',map_location='cpu',weights_only=True)
  run.stage_train(tmp/'repeat',run.build_teacher('base',4,42),train,validation,classes,config,identity,device)
  repeat=torch.load(tmp/'repeat/last.pt',map_location='cpu',weights_only=True)
  def difference(other):
   return max((value.double()-other['model'][key].double()).abs().max().item() for key,value in full['model'].items())
  print(json.dumps(dict(diagnostic='MPS repeatability',resume_max_abs=difference(resumed),uninterrupted_repeat_max_abs=difference(repeat),full_objectives=[h['train_objective'] for h in full['history']],repeat_objectives=[h['train_objective'] for h in repeat['history']],resumed_objectives=[h['train_objective'] for h in resumed['history']])),flush=True)
  assert full['steps']==resumed['steps']==6
  assert torch.equal(full['mps_rng'],resumed['mps_rng'])
  # Independent uninterrupted repeats also differ on MPS. Assert exact restore
  # at the boundary above, then useful short-run agreement instead of bit equality.
  objectives=lambda state:np.array([h['train_objective'] for h in state['history']])
  np.testing.assert_allclose(objectives(full),objectives(resumed),rtol=0,atol=1e-4)
  np.testing.assert_allclose(objectives(full),objectives(repeat),rtol=0,atol=1e-4)
  result=dict(passed=True,check='CPU FP64 GeM forward/gradients; weights and MPS RNG restored exactly before next batch; continued objectives within 1e-4',
              quality_evaluated=False,parameter_bit_equality=False,resume_max_abs=difference(resumed),uninterrupted_repeat_max_abs=difference(repeat),
              source_sha256={name:run.digest(root/name) for name in ['model.py','run_experiment.py']})
 (root.parent/'mps_resume_check.json').write_text(json.dumps(result,indent=2)+'\n')
 print(json.dumps(result))
if __name__=='__main__':main()
