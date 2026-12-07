"""Predict future flows with the previous-month/domain representation and no destination identifier."""
from shared import *
from hosting_shift import D,Network
from chron_model import HIST,OUT
from chron_data import month
from flights import geometry,ledger,headers
from v2 import model as public2022,transform
def prior():
    file=D/'training_log_prior.npy'
    if file.exists():return np.load(file)
    counts=np.ones(53,'i8');total=0
    for m in HIST:
        a=read(D,m)%10<7;y=read(OUT/m,'y')[a];counts+=np.bincount(y,minlength=53);total+=len(y)
    value=np.log(counts/(total+53)).astype('f4');np.save(file,value);return value
class FutureClassifier:
    def __init__(self,method='cross_host',seed=37219):
        torch.manual_seed(8082);self.encoder=public2022().eval()
        with np.load(D/'normalization.npz') as k:self.scales=[k[x] for x in ('hm','hs','fm','fs')]
        self.head=Network(len(self.scales[0]),len(self.scales[2]));ck=torch.load(D/f'{method}_{seed}.pt',map_location='cpu',weights_only=True)
        self.head.load_state_dict(ck['state']);self.head.eval();self.bias=ck['choice']['tilt']*prior()
    @torch.inference_mode()
    def predict(self,x,s,e,q,events):
        if x.shape[1:]!=(3,30) or s.shape!=(len(x),37) or e.shape!=(len(x),6) or q.shape!=(len(x),9) or events.shape!=(len(x),30):
            raise ValueError('Expected canonical packet, flow, and public header arrays')
        out=[];hm,hs,fm,fs=self.scales
        for lo in range(0,len(x),512):
            sl=slice(lo,lo+512);xx,ss,ee=x[sl],s[sl],e[sl]
            tx,tf=transform(xx,ss,ee);h=self.encoder.forward_features(torch.from_numpy(tx),torch.from_numpy(tf));z=self.encoder.classifier(h).half().float()
            hh=h.half().float().numpy();f=np.column_stack([geometry(xx,ss,ee),ledger(xx,ss),headers(q[sl],events[sl])]).astype('f4')
            a=torch.from_numpy(np.clip((hh-hm)/hs,-8,8));b=torch.from_numpy(np.clip((f-fm)/fs,-8,8))
            logits=self.head.finish(self.head.packet(a),self.head.flow(b),z).numpy();out.append((logits-self.bias).argmax(1))
        return np.concatenate(out) if out else np.empty(0,'i8')
def verify():
    mo='202505';raw=month(mo,'test',True);pref=read(D,mo);rows=np.flatnonzero(pref%10>=8);sel=np.linspace(0,len(rows)-1,1024,dtype='i8');ids=rows[sel]
    c=FutureClassifier();p=c.predict(*[raw[k][ids] for k in ['x','s','e','q','ev']])
    saved=read(D,'cross_host_37219_'+mo+'_unseen')[sel];n=int((p!=saved).sum());assert n<=4,n
    dump(D/'runtime.json',dict(checked=len(p),mismatches=n,inputs='first 30 timed packet directions and sizes, 37 statistics, 6 flow summaries, public QUIC header/event summaries; no addresses or date'))
    print('future raw prediction matches',len(p)-n,'/',len(p),flush=True)
if __name__=='__main__':
    setup(2)
    with threadpool_limits(limits=2):verify()
