"""Evaluate packet-order comparisons on Android package ground truth from MIRAGE-2019."""
from shared import *
from exchange import aligned
from chron_model import Compact as ChronCompact,OUT
from sequence import tokenize
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix
from sklearn.pipeline import make_pipeline
from scipy.special import logsumexp
from itertools import combinations
from crossfit import solve,EDGES
import lightgbm as lgb
import tarfile
import hashlib
import re
import time
import datetime
from pathlib import PurePosixPath
from models import old_student

DEST=P/'mirage19';DEST.mkdir(exist_ok=True)
ARCH=Path(sys.argv[1]) if len(sys.argv)>1 else Path('/private/tmp/quic53-mirage19.tar.gz')
MD5='9a69d6d496023f67f75a7d7efd8bba31'
def prep():
    # Opening the compressed file only after checking its published digest keeps
    # truncated or partial captures out of every device split.
    with ARCH.open('rb') as fd:assert hashlib.file_digest(fd,'md5').hexdigest()==MD5
    x=[];classes=[];devices=[];groups=[];protocols=[];months=[];byte_counts=[];inputs=0;foreign=0;short=0
    with tarfile.open(ARCH,'r|gz') as f:
        for item in f:
            if not item.isfile() or not item.name.endswith('.json') or '/._' in item.name:continue
            path=PurePosixPath(item.name);m=re.match(r'^([0-9]+)_(.+?)_MIRAGE-',path.name)
            if not m:continue
            stamp,name=m.groups();device=re.sub(r'(?:_[0-9a-fA-F]{2}){6}$','',path.parent.name)
            dt=datetime.datetime.fromtimestamp(int(stamp),datetime.timezone.utc)
            month=100*dt.year+dt.month
            cap=int.from_bytes(hashlib.blake2b(item.name.encode(),digest_size=8,person=b'mirage-cap').digest(),'little')
            d=json.load(f.extractfile(item))
            for key,row in d.items():
                inputs+=1;md=row['flow_metadata'];label=md['BF_label']
                if label!=name:foreign+=1;continue
                packet=row['packet_data'];size=np.asarray(packet['L4_payload_bytes']);di=np.asarray(packet['packet_dir'])
                times=np.cumsum(np.asarray(packet['iat'],dtype='f8'))*1000
                ok=np.flatnonzero(size>0)[:30]
                if len(ok)<3:short+=1;continue
                ar=np.zeros((3,30),'i4');at=times[ok];gaps=np.r_[0,np.diff(at)]
                ar[0,:len(ok)]=np.rint(gaps).clip(0,65000);ar[1,:len(ok)]=np.where(di[ok]==0,1,-1)
                ar[2,:len(ok)]=size[ok].clip(1,1500)
                x.append(ar);classes.append(label);devices.append(device);groups.append(cap);protocols.append(int(key.rsplit(',',1)[-1]))
                months.append(month);byte_counts.append(int(md['BF_IP_packet_bytes']))
    labels,y=np.unique(classes,return_inverse=True);dev,device=np.unique(devices,return_inverse=True)
    assert len(labels)>=15 and len(dev)>=2
    np.savez(DEST/'flows.npz',X=np.stack(x),y=y.astype('i4'),device=device.astype('u1'),capture=np.array(groups,'u8'),proto=np.array(protocols,'u1'),month=np.array(months,'i4'),bytes=np.array(byte_counts,'u8'))
    dump(DEST/'source.json',dict(url='https://zenodo.org/records/23158592',md5=MD5,labels=labels.tolist(),device_models=dev.tolist(),all_biflows=inputs,foreign=foreign,too_short=short,rows=len(y),captures=len(np.unique(groups)),support=np.bincount(y),class_device=[[int(((y==c)&(device==i)).sum()) for i in range(len(dev))] for c in range(len(labels))]))
    print('MIRAGE',len(y),len(labels),len(dev),flush=True)

def features(x):
    d=x[:,1];size=x[:,2];t=x[:,0];f=np.column_stack([d,np.log1p(size)*d,np.log1p(t),((d>0).sum(1)),((d<0).sum(1))]).astype('f4')
    shape=[]
    for i in range(0,len(x),2048):shape.append(aligned(x[i:i+2048]))
    return f,np.concatenate(shape)

@torch.inference_mode()
def embedding(x,name):
    if name=='old':
        net=old_student().eval();fn=lambda v:net.features(torch.from_numpy(v.astype('f4')))
    else:
        ck=torch.load(OUT/(name+'_1973.pt'),weights_only=True);net=ChronCompact(len(ck['avg']));net.load_state_dict(ck['state']);net.eval()
        fn=lambda v:net.encode(torch.from_numpy(tokenize(v).astype('i8')),torch.zeros((len(v),len(ck['avg']))))[0]
    return torch.cat([fn(v) for v in np.array_split(x,max(1,len(x)//512))]).numpy()

def meas(y,p,n):
    cm=confusion_matrix(y,p,labels=np.arange(n));den=cm.sum(1)+cm.sum(0);f=2*cm.diagonal()/np.maximum(1,den)
    return dict(accuracy=float((y==p).mean()),macro_all=float(f.mean()),macro_present=float(f[cm.sum(1)>0].mean()),support=cm.sum(1).tolist(),confusion=cm.tolist())

def base_predict(h,y,train,test,nclass):
    m=make_pipeline(StandardScaler(),LogisticRegression(C=.2,max_iter=450,solver='lbfgs'))
    m.fit(h[train],y[train]);z=np.full((len(test),nclass),-35.,'f4')
    z[:,m[-1].classes_]=m.decision_function(h[test]);return z

def edges(z,y,shape,nclass):
    top=np.argsort(-z,axis=1,kind='stable')[:,:4];values=np.take_along_axis(z,top,1);values-=values[:,:1];data={}
    for e,(a,b) in enumerate(EDGES):
        left=top[:,a];right=top[:,b];key=np.minimum(left,right)*nclass+np.maximum(left,right)
        for k in np.unique(key):
            ii=np.flatnonzero((key==k)&(values[:,b]>-13));direction=np.where(left[ii]<right[ii],1,-1)
            i,j=divmod(int(k),nclass);marg=z[ii,i]-z[ii,j];ranks=np.column_stack([np.where(direction>0,a,b),np.where(direction>0,b,a),values[ii]])
            data.setdefault(k,[]).append((ii,np.full(len(ii),e),direction,np.column_stack([marg,ranks,shape[ii]])))
    return top,values,data

def fit_edges(z,y,shape,nclass):
    _,_,groups=edges(z,y,shape,nclass);nets={}
    for key,parts in groups.items():
        rows=np.concatenate([v[0] for v in parts]);x=np.concatenate([v[3] for v in parts]);i,j=divmod(int(key),nclass)
        ok=(y[rows]==i)|(y[rows]==j);lab=y[rows][ok]==i
        if min(lab.sum(),(~lab).sum())<18:continue
        xx=x[ok].astype('f4');ds=lgb.Dataset(xx,label=lab.astype('i4'),init_score=xx[:,0].astype('f8'))
        net=lgb.train(dict(objective='binary',num_leaves=9,min_data_in_leaf=max(8,min(40,len(lab)//35)),num_threads=2,
            max_bin=39,learning_rate=.055,feature_fraction=.65,bagging_fraction=.9,bagging_freq=1,
            verbosity=-1,force_col_wise=True,seed=4319),ds,num_boost_round=95)
        n=min(lab.sum(),(~lab).sum());nets[key]=(net,n/(n+40))
    return nets

def corrections(z,shape,nclass,nets):
    top,vals,groups=edges(z,None,shape,nclass)
    d=np.zeros((len(z),6),'f4');w=np.zeros_like(d)
    for k,parts in groups.items():
        if k not in nets:continue
        net,rate=nets[k]
        for rows,edges_,direction,xx in parts:
            if not len(rows):continue
            d[rows,edges_]=direction*net.predict(xx,raw_score=True,num_threads=1);w[rows,edges_]=rate
    delta=solve((np.arange(len(z)),top,vals,d,w),'closest',.5)
    return top,vals,delta

def evaluation():
    with np.load(DEST/'flows.npz') as q:x,y,dev,cap,proto=[q[k] for k in ('X','y','device','capture','proto')]
    nclass=int(y.max())+1;basic,shape=features(x)
    h={k:embedding(x,k) for k in ('old','plain','paired')};h['packet']=basic
    keys=np.ascontiguousarray(x[:,1]*x[:,2],dtype='<i2').view('V60').ravel()
    result={};rng=np.random.default_rng(91132)
    for held in np.unique(dev):
        test=np.flatnonzero(dev==held);pool=np.flatnonzero(dev!=held)
        # Capture groups and even exact signed packet-length patterns are held
        # apart; make the stricter partition by removing duplicates from source.
        before=len(pool);pool=pool[~np.isin(keys[pool],np.unique(keys[test]))];traincaps=np.unique(cap[pool]);rng.shuffle(traincaps)
        vals=traincaps[:max(1,int(.22*len(traincaps)))];v=pool[np.isin(cap[pool],vals)]
        tr=pool[~np.isin(cap[pool],vals)];tr=tr[~np.isin(keys[tr],np.unique(keys[v]))]
        assert not np.intersect1d(cap[tr],cap[test]).size
        cols=np.unique(cap[tr]);rng.shuffle(cols);fold=np.zeros(len(tr),'i4')
        for j,cs in enumerate(np.array_split(cols,3)):fold[np.isin(cap[tr],cs)]=j
        rows={}
        def record(name,p):
            rows[name]=meas(y[test],p,nclass)
            np.save(DEST/f'device_{held}_{name}.npy',p.astype('u1'))
            for tag,mask in [('tcp',proto[test]==6),('udp',proto[test]==17)]:
                if mask.any():rows[name][tag]=dict(count=int(mask.sum()),accuracy=float((p[mask]==y[test][mask]).mean()))
        for name in ('packet','old','plain','paired'):
            z=base_predict(h[name],y,tr,test,nclass);record(name,z.argmax(1))
        h0=h['old'];oof=np.zeros((len(tr),nclass),'f4')
        for j in range(3):oof[fold==j]=base_predict(h0,y,tr[fold!=j],tr[fold==j],nclass)
        vv=base_predict(h0,y,tr,v,nclass);zz=base_predict(h0,y,tr,test,nclass)
        for mode,features_ in [('geometry',basic),('aligned',np.column_stack([basic,shape]))]:
            models=fit_edges(oof,y[tr],features_[tr],nclass);t,z,d=corrections(vv,features_[v],nclass,models)
            choices=[]
            for w in [0,.35,.7,1.,1.3]:
                p=t[np.arange(len(t)),(z+w*d).argmax(1)]
                metric=meas(y[v],p,nclass);choices.append(dict(w=w,f1=metric['macro_all'],acc=metric['accuracy']))
            choice=max(choices,key=lambda q:q['f1']);t,z,d=corrections(zz,features_[test],nclass,models)
            entry='old_'+mode;pp=t[np.arange(len(t)),(z+choice['w']*d).argmax(1)];record(entry,pp)
            rows[entry].update(choice=choice,edges=len(models))
        result[str(held)]=dict(train=len(tr),valid=len(v),test=len(test),source_before_dedup=before,source_apps=len(np.unique(y[tr])),target_apps=len(np.unique(y[test])),models=rows)
        dump(DEST/'results.json',result);print('device',held,len(test),[(k,round(v['macro_all'],3)) for k,v in rows.items()],flush=True)
if __name__=='__main__':
    setup(2)
    with threadpool_limits(limits=2):
        if not (DEST/'source.json').exists():prep()
        evaluation()
