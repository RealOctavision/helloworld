"""Extract the frozen public classifier's pre-logit state for competing flows."""
from shared import *
from sequence import source
from classify import transform
import fcntl
@torch.inference_mode()
def hidden(net,x,s,e,device='cpu'):
    a,b=transform(x,s,e)
    h=net.forward_features(torch.from_numpy(a).to(device),torch.from_numpy(b).to(device))
    return h.cpu().numpy()
def active(b):
    top=np.partition(b,-2,axis=1)[:,-2:]
    return top[:,1]-top[:,0]<8
def extract(part,net,device):
    f=P/'cache'/part;flag=f/'hidden_ready.json'
    with (f/'hidden_lock').open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX)
        if flag.exists():return
        scores=read(f,'score');rows=np.concatenate([lo+np.flatnonzero(active(scores[lo:lo+16384])) for lo in range(0,len(scores),16384)])
        if part=='spare':ix=np.arange(len(scores));x=read(f,'X');s=read(f,'s');e=read(f,'extra')
        else:ix,x,s,e=source(part)
        store={}
        for lo in range(0,len(rows),512):
            ids=ix[rows[lo:lo+512]];v=hidden(net,x[ids].astype('f4'),s[ids],e[rows[lo:lo+512] if part=='confirm' else ids],device)
            save_block(store,f,'hidden',lo,v.astype('f2'),len(rows))
        store['hidden'].flush();np.save(f/'hidden_rows.npy',rows.astype('i4'))
        dump(flag,dict(rows=len(rows),columns=v.shape[1],split=part,device=device,input='frozen public component, active flows before correction'))
        print('pre-logit representation',part,len(rows),v.shape[1],flush=True)
if __name__=='__main__':
    setup(2);device=sys.argv[1]
    with threadpool_limits(limits=2):
        ref=ApplicationClassifier();net=ref.public.eval().to(device)
        for part in sys.argv[2:]:extract(part,net,device)
