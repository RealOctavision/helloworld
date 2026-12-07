import sys,torch,numpy as np,json
sys.path.insert(0,'/content/weak8')
from prototypes import PrototypeClassifier
from core import setup
setup(2)
x=torch.from_numpy(np.array(np.load('/content/weak8/data/train/X.npy',mmap_mode='r')[:16],dtype='f4'))
result=[]
for arm in ['no_ipt','with_ipt']:
 for k in [1,4]:
  m=PrototypeClassifier(arm,k).eval()
  with torch.inference_mode():
   z=m(x);assert z.shape==(16,53) and torch.isfinite(z).all()
   if arm=='no_ipt':
    xx=x.clone();xx[:,0]=65000;assert torch.equal(z,m(xx))
  result.append({'arm':arm,'centers':k,'shape':list(z.shape),'parameters':sum(p.numel() for p in m.parameters())})
print(json.dumps(result))
