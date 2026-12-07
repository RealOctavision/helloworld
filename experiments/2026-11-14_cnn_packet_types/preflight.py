import json, time
import numpy as np
import torch
from torch.nn import functional as F
from model import Teacher, BaseTeacher, type_features
from run import O,R,PREVIOUS,dump,statehash,arrayhash

torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
checkpoint=R/'research/2026-09-22_plan_support/models/30pktTCNET_256_CESNET_QUIC22_Week46_Domains.pth'
z=dict(np.load(O/'prepared/train_202501_s801.npz'));original=z['X'].copy()
true=type_features(z['X'],z['qp'],'typed',801,2025011)
shuf=type_features(z['X'],z['qp'],'shuffled',801,2025011)
zero=type_features(z['X'],z['qp'],'raw',801,2025011)
valid=z['X'][:,1]!=0
assert np.array_equal(z['X'],original) and not true.transpose(0,2,1)[~valid].any()
assert np.array_equal(true.sum(2),shuf.sum(2))
assert not np.array_equal(true,shuf) and not zero.any()
assert np.array_equal(shuf,type_features(z['X'],z['qp'],'shuffled',801,2025011))
assert not np.array_equal(shuf,type_features(z['X'],z['qp'],'shuffled',801,2025012))
base=BaseTeacher(checkpoint,801).eval();m=Teacher(checkpoint,801).eval()
assert statehash(base)==statehash(m,True)
x=torch.tensor(z['X'][:64],dtype=torch.float32);t=torch.tensor(true[:64]);y=torch.tensor(z['y'][:64],dtype=torch.long)
with torch.no_grad():
    expected=base(x);actual=m(x,t);cpu_difference=float(abs(expected-actual).max())
assert cpu_difference==0
m.to('mps');xx=x.to('mps');tt=t.to('mps');yy=y.to('mps')
with torch.no_grad():device_difference=float(abs(expected-m(xx,tt).cpu()).max())
assert device_difference<.002
# A raw forward/training step with a dormant branch matches the original recipe.
base.to('mps');base.train();m.train()
opt0=torch.optim.AdamW(base.parameters(),lr=1e-4,weight_decay=1e-4)
opt1=torch.optim.AdamW(m.parameters(),lr=1e-4,weight_decay=1e-4)
torch.manual_seed(30801);loss0=F.cross_entropy(base(xx),yy);loss0.backward();opt0.step()
torch.manual_seed(30801);loss1=F.cross_entropy(m(xx,torch.zeros_like(tt)),yy);loss1.backward();opt1.step()
step_difference=max(float(abs(v-m.state_dict()[k]).max().cpu()) for k,v in base.state_dict().items())
assert step_difference<2e-6 and not m.type_embedding.weight.detach().any()
opt1.zero_grad(set_to_none=True);loss=F.cross_entropy(m(xx,tt),yy);loss.backward()
grad=float(m.type_embedding.weight.grad.norm().cpu());assert grad>0 and torch.isfinite(loss)
torch.nn.utils.clip_grad_norm_(m.parameters(),float('inf'),error_if_nonfinite=True);opt1.step()
with torch.no_grad():signal=float(abs(m(xx,tt)-m(xx,torch.zeros_like(tt))).max().cpu())
assert signal>0
result={'unchanged_ppi':True,'multi_bit_vectors_and_per_flow_type_counts_preserved':True,'padding_zero':True,'shuffle_reproducible_and_split_independent':True,'changed_valid_positions_fraction':float(np.any(true!=shuf,axis=1)[valid].mean()),'raw_parameter_count':sum(v.numel() for v in base.parameters()),'typed_parameter_count':sum(v.numel() for v in m.parameters()),'initial_base_state_identical':True,'initial_CPU_logit_difference':cpu_difference,'CPU_MPS_logit_difference':device_difference,'zero_type_one_step_max_state_difference':step_difference,'type_gradient_norm':grad,'type_signal_after_update':signal,'torch_version':str(torch.__version__),'device':'mps','completed_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}
dump(O/'preflight.json',result);print(json.dumps(result,indent=2))
