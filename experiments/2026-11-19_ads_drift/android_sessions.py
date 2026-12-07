"""Recognize the foreground Android package from multiple unfiltered flows per controlled app session."""
from mirage_transfer import DEST, MD5, meas
from domain_pair import encoder,embedding
from shared import setup,threadpool_limits,np,dump
from pathlib import Path,PurePosixPath
from sklearn.cluster import MiniBatchKMeans
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from scipy.special import softmax
import tarfile,json,re,hashlib
HERE=DEST/'sessions';HERE.mkdir(exist_ok=True)
def load():
    path=HERE/'raw.npz'
    if not path.is_file():
        arc=Path('/private/tmp/capstone-audit-mirage2019-complete.tar.gz')
        with arc.open('rb') as f:assert hashlib.file_digest(f,'md5').hexdigest()==MD5
        old=json.loads((DEST/'source.json').read_text());names=old['labels'];devices=old['device_models'];fields=[[] for _ in range(4)]
        x,lab,dev,grp=fields;seen=0
        with tarfile.open(arc,'r|gz') as fh:
            for item in fh:
                if not item.isfile() or not item.name.endswith('.json') or '/._' in item.name:continue
                fn=PurePosixPath(item.name);m=re.match(r'^([0-9]+)_(.+?)_MIRAGE-',fn.name)
                if not m:continue
                name=m.group(2);phone=re.sub(r'(?:_[0-9a-fA-F]{2}){6}$','',fn.parent.name)
                cap=int.from_bytes(hashlib.blake2b(item.name.encode(),digest_size=8,person=b'mirage-cap').digest(),'little')
                data=json.load(fh.extractfile(item))
                for rec in data.values():
                    seen+=1
                    # The per-flow Android process label and endpoints never enter selection or features.
                    pkt=rec['packet_data'];size=np.asarray(pkt['L4_payload_bytes']);ix=np.flatnonzero(size>0)[:30]
                    if len(ix)<3:continue
                    time=(np.cumsum(np.asarray(pkt['iat']))*1000)[ix];di=np.asarray(pkt['packet_dir'])[ix]
                    flow=np.zeros((3,30),'i2');flow[1,:len(ix)]=np.where(di==0,1,-1);flow[2,:len(ix)]=size[ix].clip(1,1500)
                    # Preserve original gaps in a wider output type.
                    flow=flow.astype('i4');flow[0,:len(ix)]=np.rint(np.r_[0,np.diff(time)]).clip(0,65000)
                    x.append(flow);lab.append(names.index(name));dev.append(devices.index(phone));grp.append(cap)
        assert seen==old['all_biflows'];np.savez(path,X=np.stack(x),y=np.array(lab),device=np.array(dev),capture=np.array(grp,'u8'),seen=seen)
    with np.load(path) as f:return dict(f)
def row_views(d):
    path=HERE/'embedding.npy'
    if not path.exists():np.save(path,embedding(encoder(),d['X']).astype('f2'))
    return np.load(path,mmap_mode='r').astype('f4')
def capture_rows(cap,rows,k,seed):
    rng=np.random.default_rng(seed);out=[];at=[]
    order=np.argsort(cap[rows],kind='stable');sorted_rows=rows[order]
    keys,first=np.unique(cap[sorted_rows],return_index=True)
    for c,rows0 in zip(keys,np.split(sorted_rows,first[1:])):
        if len(rows0)<k:continue
        ix=rows0 if k==0 else rng.choice(rows0,k,replace=False);at.append(c);out.append(ix)
    return np.array(at),out
def bag(groups,tokens,soft,count=64):
    uv=[];pv=[];lz=[]
    for group in groups:
        freq=np.bincount(tokens[group],minlength=count).astype('f4');on=np.flatnonzero(freq);u=np.sqrt(freq/freq.sum())
        i,j=np.triu_indices(len(on),k=1);syn=np.zeros(512,'f4')
        if len(i):
            aa,bb=on[i],on[j];ind=(aa*1039+bb*4231+aa*bb*53)%512;np.add.at(syn,ind,np.sqrt(freq[aa]*freq[bb]))
        syn/=max(1.e-6,np.linalg.norm(syn));uv.append(u);pv.append(syn);lz.append(soft[group].mean(0))
    return np.asarray(uv),np.asarray(pv),np.asarray(lz)
def run():
    d=load();h=row_views(d);y,dev,cap=[d[k] for k in ('y','device','capture')];x=d['X']
    shape=np.ascontiguousarray(x[:,1]*x[:,2],dtype='<i2').view('V60').ravel();bycap=dict(zip(cap,y));classes=20;report={};allpred={};settings={}
    for held in (0,1):
        train=np.flatnonzero(dev!=held);test=np.flatnonzero(dev==held)
        train=train[~np.isin(shape[train],np.unique(shape[test]))]
        rng=np.random.default_rng(96191+held);caps=np.unique(cap[train]);rng.shuffle(caps);valcaps=caps[:len(caps)//4]
        val=train[np.isin(cap[train],valcaps)];tr=train[~np.isin(cap[train],valcaps)];tr=tr[~np.isin(shape[tr],np.unique(shape[val]))]
        assert not np.intersect1d(cap[tr],cap[test]).size
        samp=rng.choice(tr,min(32000,len(tr)),replace=False);pca=PCA(n_components=28,whiten=True,random_state=127).fit(h[samp]);z=pca.transform(h).clip(-6,6)
        cluster=MiniBatchKMeans(n_clusters=64,batch_size=1024,n_init=3,random_state=19341).fit(z[samp]);tokens=cluster.predict(z)
        base=LogisticRegression(C=.3,max_iter=400).fit(z[tr],y[tr]);prob=np.zeros((len(h),classes),'f4');prob[:,base.classes_]=base.predict_proba(z)
        for k in (5,10,20,0):
            A,ag=capture_rows(cap,tr,k,500+k);V,vg=capture_rows(cap,val,k,600+k);T,tg=capture_rows(cap,test,k,700+k)
            vy,ty=[[bycap[v] for v in xx] for xx in (V,T)];ay=np.array([bycap[v] for v in A])
            ax=bag(ag,tokens,prob);vx=bag(vg,tokens,prob);tx=bag(tg,tokens,prob)
            # Enlarge only source-training capture subsets; validation and held-out samples stay fixed.
            if k:
                blocks=[ax]
                for seed in (1100,1300,1500):
                    aa,gg=capture_rows(cap,tr,k,seed+k);assert np.array_equal(A,aa);blocks.append(bag(gg,tokens,prob))
                ax=[np.concatenate([v[j] for v in blocks]) for j in range(3)];ay=np.tile(ay,len(blocks))
            preds={'mean_flow':tx[2].argmax(1)};locked={}
            for mode,cols in [('unigram',(0,)),('paired_shapes',(0,1)),('all',(0,1,2))]:
                tr0,va,te=[np.column_stack([a[j] for j in cols]) for a in (ax,vx,tx)]
                opts=[]
                for reg in (.1,1.,10.,100.):
                    model=LogisticRegression(C=reg,max_iter=400).fit(tr0,ay);m=meas(vy,model.predict(va),classes);opts.append((m['macro_all'],m['accuracy'],reg,model))
                win=max(opts,key=lambda t:t[:2]);locked[mode]=win[:3];preds[mode]=win[-1].predict(te)
            tag=str(k);settings[held,tag]=locked;report.setdefault(tag,{})[str(held)]={a:{key:val for key,val in meas(ty,v,classes).items() if key!='confusion'} for a,v in preds.items()}
            allpred.setdefault(tag,[]).append((np.array(ty),preds));print('held Android sessions',held,k,len(T),{a:round((v==ty).mean(),4) for a,v in preds.items()},flush=True)
    for k,blocks in allpred.items():
        yy=np.concatenate([b[0] for b in blocks]);vv={m:np.concatenate([b[1][m] for b in blocks]) for m in blocks[0][1]};rng=np.random.default_rng(42984);metrics={}
        for name,v in vv.items():
            a=meas(yy,v,classes);net=100*((v==yy).astype('i4')-(vv['unigram']==yy));draw=np.mean(rng.choice(net,(1400,len(net)),replace=True),axis=1)
            metrics[name]=dict(rows=len(yy),accuracy=a['accuracy'],macro_f1=a['macro_all'],vs_unigram_pp=net.mean(),capture95=np.quantile(draw,[.025,.975]))
        report[k]['combined']=metrics
    dump(HERE/'results.json',dict(raw_biflows=int(d['seen']),included=len(y),captures=len(np.unique(cap)),apps=classes,cohorts=report,source_choices={str(k):v for k,v in settings.items()},test_unit='one externally delimited foreground app capture, includes unrelated flows; no timestamps for ordering within capture so budgets are uniform samples without replacement'))
if __name__=='__main__':
    setup(2)
    with threadpool_limits(limits=2):run()
