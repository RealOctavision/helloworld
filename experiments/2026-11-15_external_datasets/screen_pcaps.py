"""Public-header-only format/protocol screen for candidate samples."""
import collections,hashlib,json,sys
from pathlib import Path
import dpkt

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'2026-11-14_main/external_ipt'))
from screen_itc import header

def screen(f):
    counts=collections.Counter();versions=collections.Counter()
    with f.open('rb') as b:
        magic=b.read(4);b.seek(0);pcapng=magic==b'\x0a\x0d\x0d\x0a'
        r=dpkt.pcapng.Reader(b) if pcapng else dpkt.pcap.Reader(b)
        decoder={1:dpkt.ethernet.Ethernet,113:dpkt.sll.SLL,276:dpkt.sll2.SLL2}[r.datalink()]
        for ts,buf in r:
            counts['packets']+=1
            try:
                ip=decoder(buf).data
                if not isinstance(ip,(dpkt.ip.IP,dpkt.ip6.IP6)) or not isinstance(ip.data,dpkt.udp.UDP):continue
                counts['udp_packets']+=1;h=header(bytes(ip.data.data))
                if h:counts['recognized_quic_long_header_packets']+=1;versions[f'{h[0]:08x}']+=1
            except dpkt.UnpackError:counts['parse_errors']+=1
    return dict(file=f.name,bytes=f.stat().st_size,sha256=hashlib.sha256(f.read_bytes()).hexdigest(),
        format='pcapng' if pcapng else 'pcap',linktype=r.datalink(),counts=dict(counts),versions=dict(versions))

if __name__=='__main__':
    for name,files in [('visquic',(HERE/'discovery').glob('visquic_sample*.pcap')),('parrot',(HERE/'samples/parrot').glob('*.pcap'))]:
        rows=[screen(f) for f in sorted(files)]
        (HERE/'discovery'/f'{name}_sample_audit.json').write_text(json.dumps(rows,indent=2)+'\n')
        print(name,json.dumps(rows))
