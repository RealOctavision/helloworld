"""Replay deployed portable students on independent 2022 weeks with fresh local history."""
from shared import *
from history_rows import D,codes,canonical
from chron_data import S
from history_tiny_runtime import packet_inputs,adjusted
from history_runtime import correction,classify
from slim import AppClassifier,package_for
import tables,datetime,ipaddress,hashlib
OLD=D/'quic22';OLD.mkdir(exist_ok=True)
def build():
    src=P.parent/'2026-11-18_quic_tls_comparison/public_data/CESNET-QUIC22-XS.h5'
    rng={w:np.random.default_rng(220000+w) for w in range(44,48)}
    prefix={}
    def group(v):
        if v not in prefix:
            a=ipaddress.ip_address(bytes(v).decode());net=ipaddress.ip_network((a,24 if a.version==4 else 64),strict=False);prefix[v]=str(net).encode()
        return prefix[v]
    with tables.open_file(src) as h:
        chunks=[]
        for node in sorted(h.root.flows._f_iter_nodes(),key=lambda n:n.name):
            week=datetime.datetime.strptime(node.name[1:],'%Y%m%d').isocalendar().week
            if week not in rng:continue
            tags=dict(node.get_enum('APP'));lut=np.full(max(tags.values())+1,255,'u1')
            for j,name in enumerate(LABELS):lut[tags[name]]=j
            for lo in range(0,node.nrows,32768):
                r=node.read(lo,min(node.nrows,lo+32768));r=r[rng[week].random(len(r))<.05]
                if not len(r):continue
                unique,rev=np.unique(r['DST_IP'],return_inverse=True);groups=np.array([group(v) for v in unique])
                chunks.append(dict(X=canonical(r['PPI']),s=np.column_stack([r[k] for k in S]).astype('f4'),host=codes(unique)[rev],group=codes(groups)[rev],start=r['TIME_FIRST'],end=r['TIME_LAST'],week=np.full(len(r),week,'u1'),y=lut[r['APP']]))
    for k in chunks[0]:np.save(OLD/(k+'.npy'),np.concatenate([q[k] for q in chunks]))
    for w in (45,47):
        ok=(read(OLD,'week')==w)&(read(OLD,'y')<53);ref=P/'cache'/('week'+str(w))
        assert np.array_equal(read(OLD,'y')[ok],read(ref,'y')) and np.array_equal(read(OLD,'X')[ok],read(ref,'X'))
    dump(OLD/'ready.json',dict(weeks=[44,45,46,47],history='All sampled observed flows including services outside 53; past labels never supplied to models',sampling=.05))
def score(key):
    cfg=json.loads((D/(key+'_guard_lock.json')).read_text());name=json.loads((P/'final_lock.json').read_text())[key];net=AppClassifier(package_for(name[5:])).net
    x,s,week,y=[read(OLD,k) for k in ('X','s','week','y')];ids=[];scores=[]
    with torch.inference_mode():
        for lo in range(0,len(x),512):
            sl=slice(lo,lo+512);z=net(torch.from_numpy(x[sl].astype('f4')),torch.from_numpy(s[sl].copy())).numpy();t=np.argsort(-z,axis=1,kind='stable')[:,:4];v=np.take_along_axis(z,t,1)
            ids.append(t.astype('u1'));scores.append(v-v[:,:1])
    top=np.concatenate(ids);raw=np.concatenate(scores);past={k:read(OLD,k) for k in ('host','group','end')};past['pred']=top[:,0]
    mode=json.loads((D/(key+'_head_lock.json')).read_text())['winner']['mode']
    with np.load(D/(key+'_head_'+mode+'.npz')) as f:state={k:f[k].astype('f4') for k in f}
    results={}
    for w in [45,47]:
        a=np.flatnonzero((week==w)&(y<53));now={k:read(OLD,k)[a] for k in ('host','group','start')}
        now.update(top=top[a],scores=raw[a]);base=top[a,0];assert np.array_equal(base,read(P/'cache'/('week'+str(w)),name+'_pred'))
        co=correction(past,now,cfg);g=np.concatenate([packet_inputs(x[r],s[r]) for r in np.array_split(a,10)]).astype('f2').astype('f4');pred=[]
        for lo in range(0,len(a),8192):
            sl=slice(lo,lo+8192);t=now['top'][sl];q=adjusted(t,raw[a[sl]],co[sl],g[sl],state);pred.append(t[np.arange(len(t)),q.argmax(1)])
        pred=np.concatenate(pred);r={};day=(now['start']//86400).astype('i4')
        for k,out in [('base',base),('guard',classify(past,now,cfg)),('head',pred)]:
            m=summarize(y[a],day,out,base);m.update(local_evaluation().number(y[a],out));r[k]=m
        results[w]=dict(rows=len(a),metrics=r);print(key,w,[(k,v['accuracy']) for k,v in r.items()],flush=True)
    dump(OLD/(key+'.json'),results)
if __name__=='__main__':
    setup(2)
    with threadpool_limits(limits=2):
        if sys.argv[1]=='build':build()
        else:score(sys.argv[1])
