"""Join anonymous grouping keys, reserve a distinct cohort, and score its raw flows."""
from pathlib import Path
import hashlib, json, sys, io, re, zipfile
import numpy as np
import tables
from shared import P, DATA, read, folder, setup, threadpool_limits, dump
from reserve import fourth, keys, canonical
from metadata import M, EXTRA, header
from chron_data import S
from restore_fields import tls_profile
D=P/'flow_history'
D.mkdir(exist_ok=True)
def codes(values):
    unique,inv=np.unique(np.asarray(values,dtype='S60'),return_inverse=True)
    return np.array([int.from_bytes(hashlib.blake2b(bytes(v),digest_size=8,person=b'flowbank53v1').digest(),'little') for v in unique],dtype='u8')[inv]
def stackmeta(d,rows):
    return dict(group=codes(rows['DST_IP_SUBNET']),start=rows['TIME_FIRST'].astype('f8'),end=rows['TIME_LAST'].astype('f8'))
def source_meta():
    prohibited=[]
    def add(x):
        for lo in range(0,len(x),32768):
            k=keys(canonical(x[lo:lo+32768]));prohibited.append(k[fourth(k)])
    with tables.open_file(P.parents[1]/'research/2026-09-22_plan_support/data/CESNET-QUICEXT-25-XS.h5') as h:
        for node in h.root.flows._f_iter_nodes():add(node.col('PPI'))
    for part in ('blind','test'):
        add(read(folder(part),'X'))
    known=np.unique(np.concatenate(prohibited));lookup={};results={};fresh=[];rng=np.random.default_rng(19953357)
    for part in ('valid','blind'):
        root=P/'cache'/part;ids=read(folder(part),'id')[read(root,'ix')];order=np.argsort(ids);lookup[part]=(ids[order],order)
        results[part]={k:np.zeros(len(ids),dtype=v) for k,v in [('group','u8'),('start','f8'),('end','f8'),('seen',bool)]}
    with tables.open_file(M) as h:
        for j,node in enumerate(sorted(h.root.flows._f_iter_nodes(),key=lambda a:a.name)):
            r=node.read()
            for part,(sid,order) in lookup.items():
                pos=np.searchsorted(sid,r['ID']).clip(0,len(sid)-1);ok=sid[pos]==r['ID'];ix=order[pos[ok]]
                if len(ix):
                    out=results[part];assert not out['seen'][ix].any();out['seen'][ix]=True
                    for k,v in stackmeta(None,r[ok]).items():out[k][ix]=v
            rows=np.sort(rng.choice(len(r),min(2300,len(r)),replace=False));v=r[rows];x=canonical(v['PPI']);k=keys(x);at=np.searchsorted(known,k).clip(0,len(known)-1)
            ok=fourth(k)&(known[at]!=k);v=v[ok];x=x[ok]
            if len(v):
                q,ev=header(v);q[:,4]=0
                fresh.append(dict(**stackmeta(None,v),id=v['ID'],X=x,s=np.column_stack([v[t] for t in S]).astype('f4'),extra=np.column_stack([v[t] for t in EXTRA]).astype('f4'),header=q,events=ev,tls_type=tls_profile(v['QUIC_TLS_EXT_TYPE']),y=v['APP'].astype('u1')))
            if j%70==0:print('reserved daily rows',j,flush=True)
    for part,ds in results.items():
        assert ds.pop('seen').all()
        np.savez(D/(part+'_meta.npz'),**ds)
    f={k:np.concatenate([v[k] for v in fresh]) for k in fresh[0]}
    assert len(np.unique(f['id']))==len(f['id']) and np.all(f['end']>=f['start'])
    for k,v in f.items():np.save(D/('fresh_'+k+'.npy'),v)
    dump(D/'fresh_ready.json',dict(rows=len(f['id']),seed=19953357,excluded_known_patterns=len(known),signed_patterns_sha256=hashlib.sha256(keys(f['X']).tobytes()).hexdigest(),labels_used_for_sampling=False))
def official_meta():
    from zenodo_source import FILES,DIR,parquet_lib
    pq=parquet_lib();ids=read(folder('test'),'id').astype('i8');order=np.argsort(ids);sid=ids[order];seen=np.zeros(len(ids),bool)
    out={k:np.empty(len(ids),dtype=v) for k,v in [('group','u8'),('start','f8'),('end','f8')]}
    offset=0
    def secs(a):
        b=a.to_numpy(zero_copy_only=False)
        return (b.astype('datetime64[us]').astype('i8')/1.e6) if np.issubdtype(b.dtype,np.datetime64) else b.astype('f8')
    with tables.open_file(M) as h:
        for item in FILES:
            with zipfile.ZipFile(DIR/item['file']) as archive:
                for name in sorted(n for n in archive.namelist() if re.fullmatch(r'\d{8}\.parquet',n)):
                    t=pq.read_table(io.BytesIO(archive.read(name)),columns=['TIME_FIRST','TIME_LAST','DST_IP_SUBNET','BYTES'])
                    n=len(t);a,b=np.searchsorted(sid,[offset,offset+n]);ix=order[a:b];rows=sid[a:b]-offset
                    def fields(at):
                        return dict(group=codes(t['DST_IP_SUBNET'].take(at).to_pylist()),start=secs(t['TIME_FIRST'].take(at)),end=secs(t['TIME_LAST'].take(at)))
                    node=getattr(h.root.flows,'D'+name[:8],None)
                    if node is not None:
                        r=node.read(0,min(7,node.nrows));at=r['ID'].astype('i8')-offset;v=fields(at)
                        assert np.array_equal(v['group'],codes(r['DST_IP_SUBNET'])) and np.allclose(v['start'],r['TIME_FIRST'],rtol=0,atol=.002),(name,'source alignment')
                    assert np.array_equal(t['BYTES'].take(rows).to_numpy().astype('f4'),read(folder('test'),'s')[ix,0])
                    for k,v in fields(rows).items():out[k][ix]=v
                    seen[ix]=True;offset+=n
            print('official anonymous groups',item['file'],int(seen.sum()),flush=True)
    assert seen.all() and offset==194296462 and np.all(out['end']>=out['start'])
    np.savez(D/'test_meta.npz',**out)
def raw(part='fresh'):
    from shared import target_scores,shape_features
    from classifier import FlowClassifier
    c=json.loads((P/'final_lock.json').read_text());m=FlowClassifier(c['header_only'])
    x,s,e,h,ev,t=[read(D,part+'_'+k) for k in ('X','s','extra','header','events','tls_type')]
    top=[];scores=[];pred=[];captured=[]
    config=m.fusion[1]
    def remember(module,inputs,outputs):
        prior=inputs[2];final=prior+config['choice']['mix']*(outputs[0]-prior)
        captured.append((inputs[0].detach().cpu().numpy(),final.detach().cpu().numpy()))
    handle=m.fusion[2].register_forward_hook(remember)
    for lo in range(0,len(x),512):
        sl=slice(lo,lo+512);xx=x[sl].astype('f4');ss=s[sl];ee=e[sl]
        z,v,n=m.original.components(xx,ss,ee)
        _,b=target_scores(z,v,n,shape_features(xx,ss,ee),m.original)
        captured.clear();pp=m.batch(xx,ss,ee,h[sl],ev[sl],t[sl],(z,v,b));ids=np.argsort(-b,axis=1,kind='stable')[:,:4]
        q=np.take_along_axis(b,ids,1);q-=q[:,:1].copy();rr=np.flatnonzero(q[:,1]>-8)
        if len(rr):
            assert np.array_equal(ids[rr],np.concatenate([i for i,_ in captured]))
            q[rr]=np.concatenate([v for _,v in captured])
        assert np.array_equal(pp,ids[np.arange(len(pp)),q.argmax(1)])
        top.append(ids.astype('u1'));scores.append(q);pred.append(pp.astype('u1'))
        if lo%16384==0:print('fresh raw-flow predictions',lo,len(x),flush=True)
    handle.remove();np.savez(D/(part+'_outputs.npz'),top=np.concatenate(top),scores=np.concatenate(scores),pred=np.concatenate(pred))
if __name__=='__main__':
    setup(2)
    with threadpool_limits(limits=2):{'source':source_meta,'official':official_meta,'raw':raw}[sys.argv[1]](*sys.argv[2:])
