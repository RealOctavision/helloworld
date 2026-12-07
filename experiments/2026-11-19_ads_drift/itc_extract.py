"""Reconstruct canonical QUIC flows from published PCAPs; authenticated ClientHello labels are separate."""
from itc_sources import P,OLD,D,RAW,plan,archive_path
from collections import Counter
from pathlib import Path
import csv,datetime,fnmatch,hashlib,io,json,re,subprocess,sys,time
import numpy as np,dpkt
# Use the project's previously tested, standards-based Initial/ClientHello parser.
sys.path.insert(0,'/private/tmp/quic53_hello_lib')
sys.path.insert(0,str(P.parent/'2026-11-06_mixed20_paired_final/review'))
from external_new_source import extract as parser
LABELS=json.loads((P.parent/'2026-11-19_app_classifier/deploy/schema.json').read_text())['classes']
RULES=list(csv.DictReader((P.parents[1]/'research/2026-09-22_plan_support/data/servicemap.csv').open()))
BOUND=np.array([16,32,64,128,256,512,1024])
def published(host):
    found={r['Tag'] for r in RULES if any(fnmatch.fnmatchcase(host,v.strip()) for v in r['Domains'].split(','))}
    specific=found-{v for v in found if v.endswith('-background')};tags=specific or found
    return LABELS.index(next(iter(tags))) if len(tags)==1 and next(iter(tags)) in LABELS else -1

def emit(flow,end,reason):
    if flow is None:return None,'not_client_initial'
    if not flow['authenticated'] or flow['reused'] or not flow['server']:return None,'unverified_or_reused'
    hello=parser.observed_hello(flow['chunks'])
    if hello is None:return None,'missing_sni'
    host,alpn=hello
    if 'h3' not in alpn:return None,'other_alpn'
    parts=flow['chunks'];n=0
    while n in parts:n+=1
    parsed=parser.pull_client_hello(parser.Buffer(data=bytes(parts[i] for i in range(n))))
    if any(int(ext)==0xfe0d for ext,_ in parsed.other_extensions):return None,'ech'
    data=np.asarray(flow['packets'],'i8');t,dr,size,wire=data.T
    if len(t)<2 or np.any(np.diff(t)<0) or not np.any(dr[:30]==-1):return None,'one_way_or_clock'
    if np.any(size<=0):return None,'empty_datagram'
    ms=t//1000;length=min(30,len(t));xx=np.zeros((3,30),'f4')
    xx[0,:length]=np.clip(np.diff(ms[:length],prepend=ms[0]),0,65000)
    xx[1,:length]=dr[:length];xx[2,:length]=np.clip(size[:length],1,1500)
    dir_masks=[dr==v for v in (1,-1)]
    def hist(a):return np.bincount(np.searchsorted(BOUND,a,side='right'),minlength=8)
    hs=[hist(size[u]) for u in dir_masks];ht=[hist(np.diff(ms[u])) for u in dir_masks]
    s=np.r_[[wire[u].sum() for u in dir_masks],[u.sum() for u in dir_masks],hs[0],hs[1],(t[-1]-t[0])/1e6,ht[0],ht[1]].astype('f4')
    down=((dr[1:length]==-1)&(dr[:length-1]==1)).sum()
    extra=np.array([length,down,(ms[length-1]-ms[0])/1000,reason==1,reason==2,reason==3],'f4')
    assert s.shape==(37,) and sum(s[4:20])==len(t)
    return (xx,s,extra,hashlib.sha256(host.encode()).hexdigest(),published(host),int(wire.sum())),None

def decode(blob,history_callback=None):
    stream=io.BytesIO(blob)
    try:reader=dpkt.pcap.Reader(stream)
    except ValueError:
        stream.seek(0);reader=dpkt.pcapng.Reader(stream)
    link=reader.datalink();assert link in (1,101,113),(link,'unsupported link')
    active={};events=[];exc=Counter();last=0
    def finish(row,why):
        new,failure=emit(row,last,why)
        if new is not None:
            events.append(new)
            if history_callback is not None:history_callback(new,row['first']/1e6,row['last']/1e6,row['server_address'])
        else:exc[failure]+=1
    for stamp,payload in reader:
        last=round(float(stamp)*1e6)
        try:
            if link==1:ip=dpkt.ethernet.Ethernet(payload).data
            elif link==113:ip=dpkt.sll.SLL(payload).data
            else:ip=dpkt.ip.IP(payload) if payload[0]>>4==4 else dpkt.ip6.IP6(payload)
            if not isinstance(ip,(dpkt.ip.IP,dpkt.ip6.IP6)):continue
            if isinstance(ip,dpkt.ip.IP) and (ip.offset or ip.mf):continue
            u=ip.data
            if not isinstance(u,dpkt.udp.UDP) or (u.sport==443)==(u.dport==443):continue
            body=bytes(u.data)
            if u.ulen!=len(body)+8 or not body:continue
            dr=1 if u.dport==443 else -1
            key=(ip.src,u.sport,ip.dst) if dr==1 else (ip.dst,u.dport,ip.src)
            hd=parser.initial_header(body)
            if key in active:
                prev=active[key]
                reason=1 if last-prev['last']>30000000 else 2 if last-prev['first']>300000000 else 0
                if reason:
                    finish(prev,reason);del active[key]
            if key not in active:
                if dr!=1 or hd is None or len(body)<1200:continue
                h,offset=hd;crypto=parser.CryptoPair();crypto.setup_initial(h.destination_cid,is_client=False,version=h.version)
                active[key]=dict(initial=crypto,chunks={},pn=0,first=last,last=last,client_scid=h.source_cid,server_address=key[2] if history_callback is not None else None,
                    authenticated=False,reused=False,server=False,packets=[])
            row=active[key];row['last']=last
            if hd:
                if dr==1:parser.client_initial(row,body,*hd)
                elif hd[0].destination_cid==row['client_scid']:row['server']=True
            wire=ip.len if isinstance(ip,dpkt.ip.IP) else 40+ip.plen
            row['packets'].append((last,dr,len(body),wire))
        except (dpkt.UnpackError,ValueError,IndexError,OverflowError):exc['packet_decode']+=1
    for row in active.values():finish(row,1 if last-row['last']>30000000 else 3)
    return events,exc

def process(r):
    dst=D/(r['sha256']+'.npz')
    if dst.exists():return
    archive=archive_path(r)
    members=subprocess.check_output(['bsdtar','-tf',str(archive)],text=True).splitlines()
    members=sorted(v for v in members if v.lower().endswith(('.pcap','.pcapng')))
    captures=[];allrows=[];labels=[];errors=Counter()
    for m in members:
        if m.startswith('/') or '..' in Path(m).parts:raise ValueError('Unexpected archive member')
        raw=subprocess.check_output(['bsdtar','-xOf',str(archive),m]);finger=hashlib.sha256(raw).hexdigest()
        events,exc=decode(raw);errors.update(exc)
        if finger in captures:continue
        allrows.extend(events);labels.extend([len(captures)]*len(events));captures.append(finger)
    if allrows:
        x,s,e,h,t,byte=zip(*allrows)
    else:x=np.empty((0,3,30),'f4');s=np.empty((0,37),'f4');e=np.empty((0,6),'f4');h=[];t=[];byte=[]
    tmp=dst.with_suffix('.tmp.npz');np.savez_compressed(tmp,X=x,s=s,extra=e,host_hash=np.array(h,dtype='U64'),static=np.array(t,'i2'),bytes=byte,
        capture=np.array(labels,'i4'),capture_hash=captures);tmp.replace(dst)
    dst.with_suffix('.json').write_text(json.dumps(dict(site=r['site'],app=r['app'],captures=len(captures),rows=len(labels),reasons=errors),indent=2))
    print('ITC anonymous flows',r['site'],r['app'],len(captures),len(labels),flush=True)
if __name__=='__main__':
    from concurrent.futures import ThreadPoolExecutor
    records=plan()
    # Downloads can overlap parsing; keep completed archives available even when another fails.
    with ThreadPoolExecutor(2) as pool:
        done=set();jobs=[]
        while len(done)<len(records):
            for r in records:
                h=r['sha256']
                if h not in done and (RAW/(h+'.ok')).exists():
                    jobs.append(pool.submit(process,r));done.add(h)
            if len(done)<len(records):time.sleep(3)
        for j in jobs:j.result()
