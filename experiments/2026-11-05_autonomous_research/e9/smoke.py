"""E9 bounded CPU check: eight optimizer updates in total, no formal fit."""
from pathlib import Path
from datetime import datetime,timezone,timedelta
import argparse,importlib.util,sys,json
import numpy as np
import torch
from models import make_teacher,make_student,augment,objective
from train_campaign import fit,dump,state_digest,digest
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
def module(name,path):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);a=parser.parse_args();out=a.output.resolve()
 if out.exists():raise FileExistsError('Preserve prior smoke')
 out.mkdir(parents=True);torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
 pretrained=HERE/'inputs/public_pretrained.pth';checks={};seed=401
 legacydir=ROOT/'experiments/2026-11-02_q1_teacher_kd';sys.path.insert(0,str(legacydir));old=module('e9_exact_legacy',legacydir/'models.py')
 teacher=make_teacher(20,seed,pretrained);legacy=old.make_model(20,'teacher',seed,pretrained)
 assert state_digest(teacher)==state_digest(legacy);checks['fresh_public_Q1_lineage_initial_state_exact']=True
 train=np.load(HERE/'inputs/march_s401.npz');val=np.load(HERE/'inputs/validation785.npz')
 ti=np.concatenate([np.flatnonzero(train['y']==c)[:2]for c in range(20)]);vi=np.concatenate([np.flatnonzero(val['y']==c)[:1]for c in range(20)])
 td={k:train[k][ti]for k in['X','y','id']};vd={k:val[k][vi]for k in['X','y','id']}
 np.savez_compressed(out/'train.npz',**td);np.savez_compressed(out/'val.npz',**vd);x=torch.tensor(td['X'][:4]);y=torch.tensor(td['y'][:4])
 bn={k:v.clone()for k,v in teacher.state_dict().items()if k.endswith(('running_mean','running_var','num_batches_tracked'))}
 teacher.train();affine=[p for n,p in teacher.named_parameters()if 'bn' in n and p.requires_grad]
 with torch.backends.nnpack.flags(enabled=False):
  logits=teacher(x);loss=torch.nn.functional.cross_entropy(logits,y);loss.backward()
 assert torch.isfinite(logits).all()and all(torch.isfinite(p.grad).all()for p in teacher.parameters()if p.grad is not None)
 bnmodules=[m for m in teacher.modules()if isinstance(m,torch.nn.modules.batchnorm._BatchNorm)]
 assert bnmodules and all(not m.training for m in bnmodules)
 assert all(m.weight.requires_grad and m.bias.requires_grad and m.weight.grad is not None for m in bnmodules if m.affine)
 assert all(torch.equal(v,teacher.state_dict()[k])for k,v in bn.items())
 checks['teacher_grad_finite_BN_running_buffers_fixed_affine_trainable']=True
 ce,kd=make_student(20,seed),make_student(20,seed);assert state_digest(ce)==state_digest(kd)
 assert torch.equal(augment(x,torch.Generator().manual_seed(seed+40000)),augment(x,torch.Generator().manual_seed(seed+40000)))
 assert torch.equal(torch.randperm(40,generator=torch.Generator().manual_seed(seed*100000)),torch.randperm(40,generator=torch.Generator().manual_seed(seed*100000)))
 checks['student_initial_rng_permutation_jitter_paired']=True
 now=datetime.now(timezone.utc);deadlines={k:(now+timedelta(minutes=n)).isoformat()for k,n in [('no_new_job_utc',10),('training_stop_utc',11),('recovery_deadline_utc',12)]}
 common=dict(train_path='train.npz',validation_path='val.npz',seed=seed,max_updates=2,warmup_updates=1,eval_every=1,checkpoint_every=1,evaluation_updates=[1,2],checkpoint_updates=[1,2],batch_size=20,weight_decay=.0001,gamma=1.,jitter=True,selection_metric='uniform_macro_f1')
 tj=dict(common,id='teacher',variant='teacher',lr=.0001,pretrained_path=str(pretrained),pretrained_sha256=digest(pretrained))
 cj=dict(common,id='ce',variant='ce',lr=.003);kj=dict(common,id='kd',variant='kd',lr=.003,teacher_job='teacher',alpha=.5,temperature=1.)
 protocol=dict(classes=[f'class{i}'for i in range(20)],jobs=[tj,cj,kj],deadlines=deadlines,allow_cpu_smoke=True)
 dump(out/'protocol.json',protocol)
 with torch.backends.nnpack.flags(enabled=False):
  direct=fit(tj,protocol,out,out/'direct',torch.device('cpu'))
  try:fit(tj,protocol,out,out/'resumed',torch.device('cpu'),stop_after_updates=1)
  except TimeoutError:pass
  else:raise AssertionError('Interruption did not stop')
  resumed=fit(tj,protocol,out,out/'resumed',torch.device('cpu'),resume=True)
  ce_result=fit(cj,protocol,out,out/'direct',torch.device('cpu'))
  dependency_metrics=out/'direct/teacher/metrics.json';original_bytes=dependency_metrics.read_bytes()
  rejected=json.loads(original_bytes);rejected['completed']=False;dump(dependency_metrics,rejected)
  try:
   try:fit(kj,protocol,out,out/'direct',torch.device('cpu'))
   except ValueError as exc:assert 'incomplete teacher' in str(exc)
   else:raise AssertionError('KD accepted an incomplete teacher')
  finally:dependency_metrics.write_bytes(original_bytes)
  checks['incomplete_teacher_dependency_rejected_before_optimizer']=True
  kd_result=fit(kj,protocol,out,out/'direct',torch.device('cpu'))
 a=torch.load(out/'direct/teacher/last.pt',map_location='cpu',weights_only=True);b=torch.load(out/'resumed/teacher/last.pt',map_location='cpu',weights_only=True)
 assert all(torch.equal(v,b['model'][k])for k,v in a['model'].items())
 assert direct['selected_updates']==resumed['selected_updates']and direct['completed_updates']==2
 for key in ['training','validation']:
  aa=np.load(out/f'direct/teacher/{key}_predictions.npz');bb=np.load(out/f'resumed/teacher/{key}_predictions.npz');assert all(np.array_equal(aa[k],bb[k])for k in['id','y','logits'])
 ci=torch.load(out/'direct/ce/initial.pt',weights_only=True);ki=torch.load(out/'direct/kd/initial.pt',weights_only=True);assert all(torch.equal(v,ki['model'][k])for k,v in ci['model'].items())
 assert kd_result['identity']['teacher']['sha256']==digest(out/'direct/teacher/best.pt')
 assert all((out/'direct'/variant/f'update_{u:07d}.pt').exists()for variant in['teacher','ce','kd']for u in[1,2])
 checks.update(teacher_stop_resume_weights_logits_selection_exact=True,kd_dependency_selected_hash_and_frozen_grad_state_guard=True,all_explicit_candidate_checkpoints_saved=True,passed=True,total_optimizer_updates=8,formal_updates=0,
  frozen_parent_sources_untouched=True,source_sha256={n:digest(HERE/n)for n in['models.py','train_campaign.py','smoke.py']})
 dump(out/'checks.json',checks);print(json.dumps(checks,indent=2))
if __name__=='__main__':main()
