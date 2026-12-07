"""Future-month generalization on disjoint anonymized destination prefixes."""
from shared import *
from chron_model import HIST,DEV,FUTURE,OUT
from chron_data import M
from temporal_projection import DEST as EMB
from torch import nn
from torch.nn import functional as F
import tables,hashlib,datetime

D=P/'hosting_shift';D.mkdir(exist_ok=True)
def metadata():
    if (D/'split.json').exists():return
    a=np.random.default_rng(481933);b=np.random.default_rng(42980);months={};cache={}
    with tables.open_file(M) as h:
        for node in sorted(h.root.flows._f_iter_nodes(),key=lambda v:v.name):
            mo=node.name[1:7];y=node.col('APP');natural=np.sort(a.choice(len(y),min(len(y),9000),replace=False))
            ids=[natural]
            if mo in HIST:
                for c in np.unique(y):
                    rows=np.flatnonzero(y==c);ids.append(a.choice(rows,min(42,len(rows)),replace=False))
            ids=np.unique(np.concatenate(ids));prefix=node.col('DST_IP_SUBNET')[ids];uk,inv=np.unique(prefix,return_inverse=True)
            for v in uk:
                if v not in cache:cache[v]=int.from_bytes(hashlib.blake2b(bytes(v) if isinstance(v,(bytes,np.bytes_)) else str(v).encode(),digest_size=8,person=b'quic53-hosting').digest(),'little')
            pref=np.array([cache[v] for v in uk],dtype='u8')[inv]
            months.setdefault(mo,[]).append((pref,y[ids]))
    info={}
    for mo in HIST+DEV+FUTURE:
        pref,y=[np.concatenate(q) for q in zip(*months[mo])]
        with np.load(P/'chron'/(mo+'.npz')) as src:
            assert np.array_equal(src['y'],y)
            keys=src['key'];group=keys%10
            keep=(group<7) if mo in HIST else (group==7 if mo in DEV else group>=8)&src['natural']
            row=np.flatnonzero(keep)
            if mo in HIST:row=row[np.sort(b.choice(len(row),min(139000,len(row)),replace=False))]
            assert np.array_equal(keys[row],read(OUT/mo,'key')) and np.array_equal(y[row],read(OUT/mo,'y'))
            pref=pref[row];np.save(D/(mo+'.npy'),pref)
            info[mo]=[len(pref),len(np.unique(pref))]
    dump(D/'split.json',dict(months=info,source='reconstructed using original sampling seed, checked every label and signed-packet key',
        rule='hash of destination prefix modulo 10: 0–6 historical adaptation; 7 development; 8–9 new-infrastructure test. Source network is CESNET throughout.'))
    print('joined hosting groups',info,flush=True)

def arrays(mos,mask_fn):
    parts=[]
    for i,mo in enumerate(mos):
        pref=read(D,mo);mask=mask_fn(pref);idx=np.flatnonzero(mask)
        parts.append([read(EMB/mo,'h')[idx],read(OUT/mo,'f')[idx],read(EMB/mo,'z')[idx],
            read(OUT/mo,'y')[idx],pref[idx],np.full(len(idx),i,'i4'),read(OUT/mo,'day')[idx]])
    return [np.concatenate(v) for v in zip(*parts)]

class Network(nn.Module):
    def __init__(self,width,context):
        super().__init__()
        self.packet=nn.Sequential(nn.Linear(width,160),nn.LayerNorm(160),nn.SiLU(),nn.Linear(160,80))
        self.flow=nn.Sequential(nn.Linear(context,112),nn.LayerNorm(112),nn.SiLU(),nn.Linear(112,56))
        self.head=nn.Sequential(nn.Linear(136,112),nn.LayerNorm(112),nn.SiLU(),nn.Dropout(.14),nn.Linear(112,53))
    def finish(self,p,f,z):return self.head(torch.cat([p,f],1))+.25*z

def normalize(x,avg,std):return torch.from_numpy(np.clip((x.astype('f4')-avg)/std,-8,8))
@torch.inference_mode()
def scores(net,group,stats):
    h,f,z,y,*_=group;hm,hs,fm,fs=stats;net.eval();out=[]
    for lo in range(0,len(y),1024):
        s=slice(lo,lo+1024);out.append(net.finish(net.packet(normalize(h[s],hm,hs)),net.flow(normalize(f[s],fm,fs)),torch.from_numpy(z[s].astype('f4'))).numpy())
    return np.concatenate(out)

def fit(name,seed):
    dest=D/f'{name}_{seed}';locked=dest.with_suffix('.pt');rng=np.random.default_rng(seed+419);torch.manual_seed(seed)
    historical=arrays(HIST,lambda p:p%10<7);valid=arrays(DEV,lambda p:p%10==7)
    h,f,z,y,pref,mo,day=historical;hs=h[::4].astype('f4');ff=f[::4].astype('f4')
    stats=[hs.mean(0),np.maximum(.025,hs.std(0)),ff.mean(0),np.maximum(.025,ff.std(0))]
    scale_path=D/'normalization.npz'
    if not scale_path.exists():np.savez(scale_path,hm=stats[0],hs=stats[1],fm=stats[2],fs=stats[3])
    h=normalize(h,*stats[:2]);f=normalize(f,*stats[2:]);z=torch.from_numpy(z.astype('f4'));lab=torch.from_numpy(y.astype('i8'))
    host=torch.from_numpy(np.unique(pref,return_inverse=True)[1].astype('i8'));month=torch.from_numpy(mo)
    tr_pref=np.unique(pref);assert not np.intersect1d(tr_pref,np.unique(valid[4])).size
    lp=np.log((np.bincount(y,minlength=53)+1)/(len(y)+53)).astype('f4');vmo=valid[5]
    net=Network(h.shape[1],f.shape[1]);op=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.015);best=-1.;choice=None
    if not locked.exists():
        for epoch in range(9):
            net.train();op.param_groups[0]['lr']=.001*(.16+.84*(1+np.cos(epoch*np.pi/9))/2)
            for _ in range(325):
                ix=rng.integers(len(y),size=384);pp=net.packet(h[ix]);fl=net.flow(f[ix]);raw=net.finish(pp,fl,z[ix]);yy=lab[ix]
                loss=F.cross_entropy(raw,yy)
                if name!='plain':
                    same=yy[:,None]==yy[None,:];diff_m=month[ix][:,None]!=month[ix][None,:]
                    match=same.clone() if name=='only_host' else same&diff_m
                    if name in ('cross_host','random_host','only_host'):match &= host[ix][:,None]!=host[ix][None,:]
                    nearest=F.normalize(h[ix],dim=1);sim=(nearest@nearest.T if name!='random_host' else torch.from_numpy(rng.random(match.shape,dtype='f4')))
                    ok=match.any(1);j=sim.masked_fill(~match,-5).argmax(1)
                    w=torch.from_numpy(rng.uniform(.25,.75,(len(ix),1)).astype('f4'));alt=net.finish(pp,(1-w)*fl+w*fl[j],z[ix])
                    if ok.any():loss+=.4*F.cross_entropy(alt[ok],yy[ok])
                op.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),4);op.step()
            if epoch in [1,3,5,8]:
                sc=scores(net,valid,stats);options=[]
                for tilt in (-.4,-.1,.15,.4,.65):
                    pred=(sc-tilt*lp).argmax(1)
                    m=[measure(valid[3][vmo==j],pred[vmo==j]) for j in (0,1)]
                    options.append(dict(tilt=tilt,epoch=epoch+1,acc=np.mean([j['accuracy'] for j in m]),f1=np.mean([j['macro_f1'] for j in m])))
                win=max(options,key=lambda a:a['f1'])
                if win['f1']>best:
                    best=win['f1'];choice=win;torch.save(dict(state=net.state_dict(),choice={k:float(v) for k,v in win.items()}),locked)
    ck=torch.load(locked,weights_only=True);net.load_state_dict(ck['state']);choice=ck['choice'];out={}
    del h,f,z,historical
    for m in FUTURE:
        out[m]={}
        for domain,fn in [('unseen',lambda p:p%10>=8),('seen',lambda p:np.isin(p,tr_pref))]:
            q=arrays([m],fn);sc=scores(net,q,stats);pred=(sc-choice['tilt']*lp).argmax(1);v=measure(q[3],pred)
            pr=np.unique(q[4]);overlap=len(np.intersect1d(pr,tr_pref));assert overlap==(len(pr) if domain=='seen' else 0)
            present=np.unique(q[3])
            out[m][domain]=dict(rows=len(pred),classes=int(len(present)),prefixes=len(pr),overlap=overlap,accuracy=v['accuracy'],
                macro_f1=v['macro_f1'],macro_present=float(np.asarray(v['class_f1'])[present].mean()))
            np.save(D/f'{name}_{seed}_{m}_{domain}.npy',pred.astype('u1'))
    dump(dest.with_suffix('.json'),dict(choice=choice,train_rows=len(y),training_prefixes=len(tr_pref),train_classes=len(np.unique(y)),months=out));print('future hosting',name,[(mo,round(x['unseen']['macro_f1'],3)) for mo,x in out.items()],flush=True)
if __name__=='__main__':
    setup(2)
    with threadpool_limits(limits=2):
        metadata()
        args=sys.argv[1:];seed=int(args.pop(0)) if args and args[0].isdigit() else 37219
        for name in args:fit(name,seed)
