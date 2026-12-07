"""Use the existing bounded, verified HTTP/3 client in a randomized same-peer repeated experiment."""
import csv,fnmatch,hashlib,importlib.util,json,random,secrets,socket,sys,time
from datetime import datetime,timezone
from pathlib import Path
from unittest.mock import patch
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[3]
SRC=ROOT/'side_experiments/2026-11-06_specificity53/external'
sys.path.insert(0,str(SRC))
import h3_socket as client
HOSTS=tuple(list(client.HOSTS)[:6])
SIZES={'A1':1200,'A2':1200,'B':1357}
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def utc():return datetime.now(timezone.utc).isoformat()
def design():
    rule=ROOT/'research/2026-09-22_plan_support/data/servicemap.csv'
    rows=list(csv.DictReader(rule.open()))
    for host in HOSTS:
        assert next(r['Tag'] for r in rows if any(fnmatch.fnmatchcase(host,p.strip()) for p in r['Domains'].split(',')))==client.HOSTS[host]
    arr=[]
    for rd in range(4):
        names=list(HOSTS);rng=random.Random(2026110707+rd);rng.shuffle(names)
        for name in names:
            cells=list(SIZES);rng.shuffle(cells)
            arr.append([rd,name,cells])
    return dict(source_sha=sha(SRC/'h3_socket.py'),host_sha=sha(SRC/'collect.py'),map_sha=sha(rule),
                preregistered=sha(HERE/'PLAN.md'),code=sha(__file__),ca_sha=sha('/etc/ssl/cert.pem'),
                quic_version=client.md.version('aioquic'),groups=arr)
def bind():
    p=HERE/'design.json';v=design()
    if p.exists():assert json.loads(p.read_text())==v
    else:
        with p.open('x') as f:json.dump(v,f,indent=2)
    return v
def collect():
    v=bind()
    # A successful pilot is intentionally a DNS-only check. No service requests are made outside registered 72.
    for h in HOSTS:socket.getaddrinfo(h,443,socket.AF_INET,socket.SOCK_DGRAM)
    true_config=client.QuicConfiguration
    with (HERE/'sessions.jsonl').open('x',buffering=1) as f:
        for rd,host,arms in v['groups']:
            try:peer=socket.getaddrinfo(host,443,socket.AF_INET,socket.SOCK_DGRAM)[0]
            except OSError:peer=None
            for arm in arms:
                row=dict(block=rd,host=host,service=client.HOSTS[host],arm=arm,limit=SIZES[arm],utc=utc())
                if peer is None:row['error']='DNS'
                else:
                    try:
                        with patch.object(client.socket,'getaddrinfo',return_value=[peer]),patch.object(client,'QuicConfiguration',side_effect=lambda **kw:true_config(max_datagram_size=SIZES[arm],**kw)):
                            row.update(client.observe(host))
                    except (OSError,ValueError) as e:row['error']=type(e).__name__
                f.write(json.dumps(row)+'\n')
                time.sleep(.4)
    rows=[json.loads(s) for s in (HERE/'sessions.jsonl').read_text().splitlines()]
    assert len(rows)==72
    p=HERE/'collection.json';p.write_text(json.dumps(dict(n=72,eligible=sum('ppi' in r for r in rows),data=sha(HERE/'sessions.jsonl'),design=sha(HERE/'design.json'),utc=utc()),indent=2)+'\n')
if __name__=='__main__':
    if sys.argv[1]=='design':bind()
    else:collect()
