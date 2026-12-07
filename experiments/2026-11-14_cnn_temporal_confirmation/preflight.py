from pathlib import Path
import sys,json,numpy as np,torch
from run import O,R,transform,statehash,dump
from model import Teacher
sys.path.insert(0,str(R/'experiments/2026-10-30_midterm_restart'));from models import make_model
cfg=json.loads((R/'experiments/2026-10-30_midterm_restart/config.json').read_text());torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
z=dict(np.load(O/'prepared/train_202501_s801.npz'));small=z['X'][:64];q=z['qp'][:64];a=transform(small,q,'drop_long')
for i in range(len(small)):
 keep=(small[i,1]!=0)&((q[i].astype(int)&31)==0);n=int(keep.sum());assert np.array_equal(a[i,:,:n],small[i][:,keep]);assert not a[i,:,n:].any()
assert np.array_equal(transform(small,q,'raw'),small)
z8=transform(small,q,'zero8');assert not z8[:,:,:8].any();assert np.array_equal(z8[:,:,8:],small[:,:,8:])
x=torch.tensor(np.concatenate([small,a,np.zeros((2,3,30),dtype=small.dtype)]),dtype=torch.float32);original=make_model('M2',20,801,cfg).eval();m=Teacher(R/cfg['pretrained_checkpoint'],801).eval();assert statehash(original)==statehash(m)
with torch.no_grad():diff=float(abs(original(x)-m(x)).max())
assert diff<.002;cpu=m(x).detach();m=m.to('mps');xm=x.to('mps')
with torch.no_grad():device_diff=float(abs(m(xm).cpu()-cpu).max())
assert device_diff<.002;m.train();loss=torch.nn.functional.cross_entropy(m(xm),torch.zeros(len(xm),dtype=torch.long,device='mps'));loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),float('inf'),error_if_nonfinite=True)
ev=np.load(O/'prepared/eval_202504.npz');base=np.load(R/'experiments/2026-10-30_midterm_restart/prepared/google_included20/evaluation_202504.npz');ii=np.argsort(ev['id']);jj=np.argsort(base['id']);assert np.array_equal(ev['id'][ii],base['id'][jj]);assert np.array_equal(ev['y'][ii],base['y'][jj]);assert np.array_equal(ev['X'][ii],base['X'][jj])
result={'mask_selection_and_padding_verified':True,'original_M2_initial_state_identical':True,'stable_gem_max_logit_difference':diff,'CPU_MPS_max_logit_difference':device_diff,'allzero_and_nonempty_backward_finite':True,'april_full_baseline_ids_labels_inputs_identical':True,'torch_version':str(torch.__version__),'mps':True};dump(O/'preflight.json',result);print(result)
