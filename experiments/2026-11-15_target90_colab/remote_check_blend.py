from pathlib import Path
import sys,json
r=Path('/content/target90');sys.path.insert(0,str(r))
from hybrid_core import *
setup(2);b=r/'runs/continue_mlp_30000_no_ipt_s1815';s=r/'stats_runs/no_ipt'
bc=torch.load(b/'best.pt',weights_only=True,map_location='cpu');sc=torch.load(s/'best.pt',weights_only=True,map_location='cpu')
m=StatsBlend(bc['config'],sc['config'],.1);m.cnn.load_state_dict(bc['state']);m.stats.load_state_dict(sc['state']);m.cuda().eval()
d=load_arrays();ix=np.load(DATA/'calibration_indices.npy')[:1024];st=np.load(DATA/'flowstats37.npy',mmap_mode='r')
x=torch.as_tensor(np.array(d['X'][ix],dtype='f4'),device='cuda');ss=torch.as_tensor(np.array(st[ix],dtype='f4'),device='cuda')
with torch.inference_mode():cz=m.cnn(x).cpu().numpy();sz=m.stats(ss).cpu().numpy();z=m(x,ss).cpu().numpy()
cc=np.load(r/'full_calibration'/b.name/'logits.npy',mmap_mode='r')[:1024];cs=np.load(r/'stats_full/no_ipt/calibration.npy',mmap_mode='r')[:1024]
print(json.dumps(dict(cnn_max=float(abs(cz-cc).max()),stats_max=float(abs(sz-cs).max()),blend_max=float(abs(z-(.9*cc+.1*cs)).max()),predictions_match=float((z.argmax(1)==(.9*cc+.1*cs).argmax(1)).mean()))))
