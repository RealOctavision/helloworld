"""Transfer only the packet encoder to the original five-service UC Davis task."""
from chron_model import Compact,OUT
from shared import *
from sequence import tokenize
sys.path.insert(0,str(DATA))
import ucd

def run(names):
    dst=P/'other_network';dst.mkdir(exist_ok=True);ucd.OUT=dst
    x,y,splits,labels=ucd.dataset()
    with np.load(DATA/'ucd/splits.npz') as ref:
        assert all(np.array_equal(splits[k],ref[k]) for k in ref if k in splits)
    results={}
    for name in names:
        ck=torch.load(OUT/(name+'.pt'),weights_only=True);net=Compact(len(ck['avg']));net.load_state_dict(ck['state']);net.eval()
        with torch.inference_mode():
            feats=[]
            for raw in x.split(512):
                t=torch.from_numpy(tokenize(raw.numpy()).astype('i8'))
                # The packet branch a is computed before any flow-stat fusion.
                a,_=net.encode(t,torch.zeros((len(t),len(ck['avg']))));feats.append(a)
            h=torch.cat(feats).clone()
        # PyTorch inference tensors must be materialized as ordinary tensors for a trainable linear head.
        h=torch.from_numpy(h.numpy().copy())
        results[name]=[ucd.probe(h,y,splits,name,seed) for seed in range(3)]
    dump(dst/'results.json',dict(labels=labels,split_counts={k:len(v) for k,v in splits.items()},runs=results))

if __name__=='__main__':
    setup(2)
    with threadpool_limits(limits=2):run(sys.argv[1:])
