"""Run the frozen March design on every eligible April/May original-cohort flow."""
from collections import Counter,defaultdict
from pathlib import Path
import json,time
import numpy as np
import torch,xgboost as xgb
from compare import D,R,prior,load,head_fit,write
from pair_repair import fit_packet_update,PairRepair,MonthlyUpdate,tokens
import sys
sys.path.insert(0,str(R.parent.resolve()))
from features import stats69
from core import setup

def main():
    # Match the convolution backend and thread settings used for the cached support.
    setup(3)
    from context_model import ContextClassifier
    features=R.parent/'fresh'
    arr={k:np.load(features/f'{k}.npy',mmap_mode='r') for k in ('X','s','y','month','day')}
    lock=json.loads((D/'locked.json').read_text())[0]
    assert lock=='pair_packet_0.5'
    rows={}; daytables=defaultdict(list); switches=defaultdict(Counter)
    for mo in (202504,202505):
        ix=np.flatnonzero(arr['month']==mo); y=arr['y'][ix].astype('i8')
        days,day=np.unique(arr['day'][ix],return_inverse=True)
        for path in sorted(R.glob('results*/past/whole/model.pt')):
            seed=path.parents[2].name
            s=load(mo-1,'quota',seed);o=load(202412,'quota',seed)
            ck=torch.load(path,weights_only=True,map_location='cpu')
            model=ContextClassifier(ck['config'],'with_ipt')
            model.load_state_dict(ck['state']);model.eval()
            tree=xgb.Booster();tree.load_model(path.with_name('tree.ubj'))
            bias=np.array(json.loads(path.with_name('frozen.json').read_text())['selected']['bias'],dtype='f4')
            head=head_fit(s,prior);packet=fit_packet_update(s,prior)
            # A global packet adapter can access the same archive and current support.
            both={k:np.concatenate([s[k],o[k]]) for k in ('h','z','y','t')}
            pooled=fit_packet_update(both,prior)
            repair=PairRepair(s,o,prior)
            current=PairRepair(s,o,prior,use_shift=False)
            # Within each true class, shuffle which of the same old/current examples
            # form the "archive". Controls whether correct temporal identity matters.
            rg=np.random.default_rng(20517)
            null_archive=both['t'].copy()
            for c in range(53):
                where=np.flatnonzero(both['y']==c);null_archive[where]=both['t'][rg.permutation(where)]
            placebo=PairRepair(s,{'t':null_archive[len(s['y']):],'y':o['y']},prior)
            prod=MonthlyUpdate(packet,repair,.5)
            if seed=='results' and mo==202505:
                file=D/'may_update_seed9511.npz';prod.save(file)
                saved=MonthlyUpdate.load(file)
                probe=load(202505,'test',seed)
                p=(probe['h'][:64],probe['z'][:64],probe['x'][:64])
                np.testing.assert_allclose(saved.predict_logits(*p),prod.predict_logits(*p))
            preds=defaultdict(list)
            start=time.monotonic()
            with torch.inference_mode():
                for j in range(0,len(ix),2048):
                    ids=ix[j:j+2048];raw=np.array(arr['X'][ids],dtype='f4')
                    f=stats69(arr['s'][ids],'with_ipt');hs=[];zs=[]
                    for i in range(0,len(ids),256):
                        h=model.base.features(torch.from_numpy(raw[i:i+256]))
                        v=torch.cat([model.packet(h),model.metadata(torch.from_numpy(f[i:i+256]))],1)
                        hs.append(v);zs.append(model.base.head(h)+model.residual(v))
                    h=torch.nn.functional.normalize(torch.cat(hs))*4
                    z=.75*torch.cat(zs).numpy()+.25*tree.predict(xgb.DMatrix(f,nthread=2),output_margin=True)+bias
                    h=h.numpy();t=tokens(raw);g=packet.predict(h,z,t)
                    scores={'frozen':z,'head':head({'h':h,'z':z}),'packet':g,
                            'pooled_packet':pooled.predict(h,z,t),'recent_pair':current.predict(t,g,.5),
                            'shuffled_time':placebo.predict(t,g,.5),'proposed':repair.predict(t,g,.5)}
                    for name,val in scores.items():preds[name].append(val.argmax(1))
            preds={k:np.concatenate(v) for k,v in preds.items()}
            route=preds['packet'];p=preds['proposed']
            for a,b,c in zip(route[p!=route],p[p!=route],y[p!=route]):
                switches[mo][(int(a),int(b),'fixed' if c==b else 'broken' if c==a else 'both_wrong')]+=1
            key=f'{mo}_{seed}';rows[key]={'n':len(y),'days':len(days),'edges':len(repair.edges),'seconds':round(time.monotonic()-start,1),'models':{}}
            for name,p in preds.items():
                cm=np.bincount(day*2809+y*53+p,minlength=len(days)*2809).reshape(-1,53,53)
                tp=cm.diagonal(axis1=1,axis2=2);den=cm.sum(1)+cm.sum(2)
                daytables[mo,name].append(np.stack([tp,den],axis=-1));f1=200*tp.sum(0)/den.sum(0).clip(1)
                rows[key]['models'][name]=dict(f1=float(f1.mean()),accuracy=float(100*tp.sum()/len(y)),class_f1=f1.tolist())
            write('population.json',rows)
            print(key,len(y),'pairs',len(repair.edges),{k:round(v['f1'],2) for k,v in rows[key]['models'].items()},flush=True)
    output={}
    for mo in [202504,202505]:
        n=daytables[mo,'proposed'][0].shape[0]
        w=np.random.default_rng(33118).multinomial(n,np.full(n,1/n),size=2000)
        def boot(k):
            a=np.array(daytables[mo,k]);return (200*(w@a[:,:,:,0])/np.maximum(1,w@a[:,:,:,1])).mean((0,2))
        output[mo]={k:np.quantile(boot('proposed')-boot(k),[.025,.975]).tolist() for m,k in daytables if mo==m}
    write('population_intervals.json',output)
    write('pair_switches.json',{m:[dict(old=a,new=b,event=c,count_all_seeds=n) for (a,b,c),n in v.most_common()] for m,v in switches.items()})
if __name__=='__main__':main()

