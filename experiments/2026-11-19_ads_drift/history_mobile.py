"""Replay the deployed compact model inside each independent ITC collection site."""
from itc_extract import decode
from itc_sources import plan,archive_path,D as SOURCE
from itc_score import one
from shared import *
from history_rows import D
from history_runtime import correction
from bounded_history import replay
from history_tiny_runtime import adjusted,packet_inputs
from slim import AppClassifier,package_for
import hashlib,subprocess,ipaddress
def anonymous(v):
    return int.from_bytes(hashlib.blake2b(v,digest_size=8,person=b'mobile-site-v1').digest(),'little')
def build():
    dst=D/'itc_history.npz'
    if dst.exists():return
    seen=set();rows=[];labelcohort=np.load(SOURCE/'cohort.npz');target={}
    def signature(x,s,e,c):return (c,x.astype('f4').tobytes(),s.astype('f4').tobytes(),e.astype('f4').tobytes())
    for j,(x,s,e,c) in enumerate(zip(*(labelcohort[k] for k in ['X','s','extra','capture']))):target[signature(x,s,e,int(c))]=j
    ix=np.full(len(labelcohort['y']),-1,'i8')
    for r in plan():
        path=archive_path(r);assert path.is_file();members=sorted(n for n in subprocess.check_output(['bsdtar','-tf',str(path)],text=True).splitlines() if n.lower().endswith(('.pcap','.pcapng')))
        for member in members:
            if member.startswith('/') or '..' in Path(member).parts:raise ValueError('Unexpected archive entry')
            blob=subprocess.check_output(['bsdtar','-xOf',str(path),member]);finger=hashlib.sha256(blob).hexdigest()
            if finger in seen:continue
            cap=len(seen);seen.add(finger)
            def record(event,start,end,addr):
                x,s,e=event[:3];ip=ipaddress.ip_address(addr);sub=ipaddress.ip_network((ip,24 if ip.version==4 else 64),strict=False)
                j=target.get(signature(x,s,e,cap))
                if j is not None and ix[j]<0:ix[j]=len(rows)
                rows.append((x,s,anonymous(ip.packed),anonymous(sub.network_address.packed),start,end,r['site']))
            decode(blob,record)
        print('recovered published mobile archive',r['site'],r['app'],len(rows),int((ix>=0).sum()),flush=True)
    assert (ix>=0).all() and len(np.unique(ix))==len(ix)
    x,s,h,g,start,end,site=map(np.asarray,zip(*rows))
    np.savez(dst,X=x,s=s,host=h.astype('u8'),group=g.astype('u8'),start=start,end=end,site=site,selected=ix)
def score():
    build()
    with np.load(D/'itc_history.npz') as f:d=dict(f)
    with np.load(SOURCE/'cohort.npz') as f:y,cap,site=(f[k] for k in ('y','capture','site'))
    name=json.loads((P/'final_lock.json').read_text())['compact'];net=AppClassifier(package_for(name[5:])).net
    cfg=json.loads((D/'compact_guard_lock.json').read_text());code=json.loads((D/'packed_lock.json').read_text())['picks']['under180k'];mode=json.loads((D/'compact_head_lock.json').read_text())['winner']['mode']
    with np.load(D/('compact_head_'+mode+'.npz')) as f:state={k:f[k].astype('f4') for k in f}
    top=[];scores=[]
    with torch.inference_mode():
        for lo in range(0,len(d['X']),512):
            sl=slice(lo,lo+512);out=net(torch.from_numpy(d['X'][sl].astype('f4')),torch.from_numpy(d['s'][sl].astype('f4'))).numpy();a=np.argsort(-out,axis=1,kind='stable')[:,:4];z=np.take_along_axis(out,a,1)
            top.append(a);scores.append(z-z[:,:1])
    top=np.concatenate(top);scores=np.concatenate(scores);geom=packet_inputs(d['X'],d['s']).astype('f2').astype('f4');q=d['selected'];whole=top[q,0];preds={k:np.empty_like(whole) for k in ('exact','bounded')};prior=[]
    for tag in 'ABCDE':
        bank=d['site']==tag;ids=np.flatnonzero(site==tag);r=q[ids];h={k:d[k][bank] for k in ('host','group','end')};h['pred']=top[bank,0];now={k:d[k][r] for k in ('host','group','start')};now.update(top=top[r],scores=scores[r])
        vv=correction(h,now,cfg);delta,_=replay(h,now,cfg['prior'],code['width'],code['half_life'],cfg['alpha'],code['precision'])
        for k,v in [('exact',vv),('bounded',scores[r]+code['weight']*delta)]:
            z=adjusted(top[r],scores[r],v,geom[r],state);preds[k][ids]=top[r][np.arange(len(r)),z.argmax(1)]
        first={}
        for key,ts in zip(h['host'],h['end']):first[key]=min(first.get(key,float('inf')),ts)
        prior.append(dict(site=tag,rows=len(r),past_server=int(sum(first.get(a,float('inf'))+3600<b for a,b in zip(now['host'],now['start'])))))
    tests={}
    for tag,mask in [('all',np.ones(len(y),bool)),('new_CD',np.isin(site,['C','D']))]:
        tests[tag]={k:one(y[mask],v[mask],whole[mask],cap[mask]) for k,v in {'base':whole,**preds}.items()}
    dump(D/'itc_results.json',dict(history_available=len(d['X']),cohort=len(y),sets=tests,coverage=prior,rule='No cross-site past records and no historical service labels; empirical authenticated QUIC flows from published captures.'))
if __name__=='__main__':
    setup(2)
    with threadpool_limits(limits=2):score()
