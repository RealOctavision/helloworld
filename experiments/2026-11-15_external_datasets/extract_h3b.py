"""First up-to-30 UDP payload metadata of conservative QUIC connections.

RFC9000/mvfst public long-header fields only; no payload decryption. One observation
per capture/UDP tuple, never time-sliced windows. Require an observed client
Initial, matching server Initial, at least 10 packets, and no mixed versions.
"""
import collections, hashlib, json, io, struct
from pathlib import Path
import dpkt
import numpy as np
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'2026-11-14_main/external_ipt'))
from screen_itc import header

HERE=Path(__file__).resolve().parent/'h3b'
APPS=['Google Play Store','Instagram','Youtube']
ACCEPTED_VERSIONS={1,0xfaceb002,0x6b3343cf}

def vint(b,i):
    n=1<<(b[i]>>6)
    if i+n>len(b):raise ValueError('short varint')
    return int.from_bytes(b[i:i+n],'big')&((1<<(8*n-2))-1),i+n

def initial(b):
    h=header(b)
    if h is None or h[0] not in ACCEPTED_VERSIONS or not h[1]:return None
    d=b[5];dcid=b[6:6+d];s=b[6+d];scid=b[7+d:7+d+s];i=7+d+s
    try:
        token,i=vint(b,i);i+=token
        length,i=vint(b,i)
        if length<17 or i+length>len(b):return None
    except (ValueError,IndexError):return None
    return dcid,scid,h[0]

def extract(path):
    path=path.resolve()
    flows={};excluded=collections.Counter()
    data=path.read_bytes();end=24
    endian='<' if data[:4] in [b'\xd4\xc3\xb2\xa1',b'\x4d\x3c\xb2\xa1'] else '>'
    while end+16<=len(data):
        caplen=struct.unpack_from(endian+'I',data,end+8)[0]
        if end+16+caplen>len(data):break
        end+=16+caplen
    excluded['trailing_partial_record_bytes']=len(data)-end
    with io.BytesIO(data[:end]) as f:
        r=dpkt.pcap.Reader(f);assert r.datalink()==1
        for ts,buf in r:
            try:
                ip=dpkt.ethernet.Ethernet(buf).data
                if not isinstance(ip,(dpkt.ip.IP,dpkt.ip6.IP6)):continue
                if isinstance(ip,dpkt.ip.IP) and (ip.offset or ip.mf):continue
                u=ip.data
                if not isinstance(u,dpkt.udp.UDP):continue
                b=bytes(u.data);ep=((ip.src,u.sport),(ip.dst,u.dport));key=tuple(sorted(ep))
                if key not in flows:
                    ini=initial(b)
                    # A client Initial datagram has a minimum UDP payload of 1200.
                    valid=ini is not None and len(b)>=1200 and u.ulen==len(b)+8
                    flows[key]=dict(valid=valid,client=ep[0],scid=ini[1] if ini else None,
                                    version=ini[2] if ini else None,
                                    matched_server=False,n=0,ppi=[],bad=False)
                row=flows[key]
                if not row['valid']:continue
                h=header(b);ini=initial(b)
                if h and h[0]!=row['version']:row['bad']=True
                if u.ulen!=len(b)+8:row['bad']=True
                direction=1 if ep[0]==row['client'] else -1
                if ini:
                    if direction==-1 and ini[0]==row['scid']:row['matched_server']=True
                    if direction==1 and ini[1]!=row['scid']:row['bad']=True
                if row['n']<30:row['ppi'].append((float(ts),direction,len(b)))
                row['n']+=1
            except (dpkt.UnpackError,ValueError,IndexError):excluded['packet_parse_error']+=1
    samples=[]
    for index,row in enumerate(flows.values()):
        if not row['valid']:excluded['not_starting_with_accepted_client_initial']+=1;continue
        if row['bad']:excluded['mixed_or_truncated_tuple']+=1;continue
        if not row['matched_server']:excluded['no_matching_server_initial']+=1;continue
        if row['n']<10:excluded['fewer_than_10_packets']+=1;continue
        p=np.array(row['ppi']);dt=np.diff(p[:,0])*1000
        if np.any(p[:,2]>1500):excluded['oversized_datagram']+=1;continue
        if np.any(dt<0):excluded['nonmonotonic_timestamp']+=1;continue
        x=np.zeros((3,30),dtype=np.float32)
        # Milliseconds, preserving timestamp precision; the model clips/embeds IPT.
        x[0,1:len(p)]=dt;x[1,:len(p)]=p[:,1];x[2,:len(p)]=p[:,2]
        rel=path.relative_to(HERE/'pcap_prefix');uid=f'{rel.as_posix()}#{index}'
        samples.append(dict(id=hashlib.sha256(uid.encode()).hexdigest(),X=x,
                            scenario=rel.parts[0],app='Youtube-session',capture=path.stem,
                            version=f"{row['version']:08x}",total_packets=row['n']))
    return samples,dict(excluded)


if __name__=='__main__':
    samples=[];audit=[]
    for path in sorted((HERE/'pcap_prefix').rglob('*.pcap')):
        rows,exc=extract(path);samples.extend(rows)
        item=dict(group=path.parent.name,capture=path.name,kept=len(rows),excluded=exc)
        audit.append(item);print(json.dumps(item),flush=True)
    if samples:
        np.savez_compressed(HERE/'all.npz',X=np.stack([s['X'] for s in samples]),**{k:np.array([s[k] for s in samples]) for k in samples[0] if k!='X'})
    (HERE/'extraction.json').write_text(json.dumps(audit,indent=2)+'\n')
