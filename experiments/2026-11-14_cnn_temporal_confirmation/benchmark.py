from pathlib import Path
import sys,time,torch,numpy as np,json
R=Path(__file__).resolve().parents[2];sys.path.insert(0,str(R/'experiments/2026-11-14_main'));from cnn_comparison import Classifier
checkpoint=R/'research/2026-09-22_plan_support/models/30pktTCNET_256_CESNET_QUIC22_Week46_Domains.pth'
z=np.load(R/'experiments/2026-11-14_main/cnn_bundle/validation.npz');x=torch.tensor(z['X'][:128]);y=torch.tensor(z['y'][:128],dtype=torch.long);torch.set_num_threads(2)
c=Classifier(checkpoint,801,'with_ipt').eval()
with torch.no_grad():cpu=c(x)
m=c.to('mps');xx=x.to('mps');yy=y.to('mps')
with torch.no_grad():out=m(xx).cpu()
print('forward_max_abs_diff',float(abs(out-cpu).max()),flush=True)
torch.use_deterministic_algorithms(True);opt=torch.optim.AdamW(m.parameters(),lr=1e-4,weight_decay=1e-4);m.train()
start=time.perf_counter()
for i in range(25):
 opt.zero_grad(set_to_none=True);loss=torch.nn.functional.cross_entropy(m(xx),yy);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),float('inf'),error_if_nonfinite=True);opt.step()
 if i==4:torch.mps.synchronize();start=time.perf_counter()
torch.mps.synchronize();print('batch_sec',(time.perf_counter()-start)/20,'loss',float(loss),flush=True)
