"""Teacher logits on the 1.3M-row training pool (labels not used). One file per member."""
import argparse
from common import *
from evaluate import load_model

p=argparse.ArgumentParser();p.add_argument('--arm',default='no_ipt');p.add_argument('--device',default='mps')
p.add_argument('--source',default='medium');p.add_argument('--cap',type=int,default=30000);a=p.parse_args()
setup(4);X=np.load(BASE/a.source/'X.npy',mmap_mode='r');ix=np.load(BASE/a.source/f'train_cap{a.cap}.npy');tag='' if a.source=='medium' else f'{a.source}{a.cap}_'
(OUT/'teacher').mkdir(exist_ok=True)
for run,_ in TEACHERS[a.arm]:
    f=OUT/'teacher'/f'{tag}{Path(run).name}.npy'
    if f.exists():continue
    t=time.monotonic();m,_,_=load_model(BASE/run,a.device)
    z=infer(m,X,ix,a.device,batch=2048);np.save(f,z.astype('f2'))
    print(run,z.shape,round(time.monotonic()-t,1),flush=True)
print('DONE')
