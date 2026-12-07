"""Conservative feasibility screen: count UDP tuples with recognizable QUIC headers.

Does not infer QUIC merely from port 443, split connections by a one-second
timeout, decrypt payload, or use endpoints as model input. A tuple may contain
multiple connections, so these counts are conservative screening counts only.
"""
import collections, json
from pathlib import Path
import dpkt

HERE = Path(__file__).resolve().parent
KNOWN = {1, 0xfaceb002, 0x6b3343cf, 0xff00001b, 0xff00001c, 0xff00001d,
         0xff000020, 0xff000022, int.from_bytes(b'T050','big'),
         int.from_bytes(b'T051','big'), int.from_bytes(b'Q050','big')}

def header(payload):
    if len(payload)<7 or payload[0]&0xc0 != 0xc0: return None
    v=int.from_bytes(payload[1:5],'big')
    if v not in KNOWN: return None
    dc=payload[5]
    if dc>20 or len(payload)<7+dc: return None
    sc=payload[6+dc]
    if sc>20 or len(payload)<7+dc+sc: return None
    typ=(payload[0]>>4)&3
    return v, typ == (1 if v==0x6b3343cf else 0)

def screen(path):
    flows={}; counts=collections.Counter(); versions=collections.Counter()
    with path.open('rb') as f:
        reader=dpkt.pcap.Reader(f)
        assert reader.datalink()==dpkt.pcap.DLT_EN10MB, reader.datalink()
        for ts,buf in reader:
            counts['packets']+=1
            try:
                ip=dpkt.ethernet.Ethernet(buf).data
                if not isinstance(ip,(dpkt.ip.IP,dpkt.ip6.IP6)): continue
                udp=ip.data
                if not isinstance(udp,dpkt.udp.UDP): continue
                counts['udp_packets']+=1
                ep=((ip.src,udp.sport),(ip.dst,udp.dport)); key=tuple(sorted(ep))
                row=flows.setdefault(key,dict(n=0,bidir=set(),initial=False,quic=False,first_initial=False))
                h=header(bytes(udp.data))
                if h:
                    versions[f'{h[0]:08x}']+=1;row['quic']=True
                    row['initial'] |= h[1]
                    if row['n']==0:row['first_initial']=h[1]
                row['n']+=1;row['bidir'].add(ep[0])
            except (dpkt.UnpackError, ValueError, IndexError): counts['parse_errors']+=1
    counts['udp_tuples']=len(flows)
    for r in flows.values():
        if r['quic']:
            counts['quic_tuples']+=1
            if r['first_initial'] and len(r['bidir'])==2:
                counts['initial_bidir_tuples']+=1
                for n in (10,30):
                    if r['n']>=n:counts[f'initial_bidir_ge{n}']+=1
    rel=path.relative_to(HERE/'pcaps')
    return dict(scenario=rel.parts[0],app=rel.parts[1],capture=path.name,**counts,versions=dict(versions))

if __name__=='__main__':
    rows=[]
    for path in sorted((HERE/'pcaps').rglob('*.pcap')):
        row=screen(path);rows.append(row);print(json.dumps(row),flush=True)
    (HERE/'discovery'/'itc_screen.json').write_text(json.dumps(rows,indent=2)+'\n')
