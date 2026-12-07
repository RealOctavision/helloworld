"""Inspect source QUIC markers and exact app labels; never label all UDP QUIC."""
import collections,hashlib,json,re,sys
from pathlib import Path
import numpy as np
from remote_zip import remote

HERE=Path(__file__).resolve().parent
KNOWN={b'Q043',b'Q046',b'Q050',b'T050',b'T051',b'\x00\x00\x00\x01',b'\x6b\x33\x43\xcf',b'\xfa\xce\xb0\x01',b'\xfa\xce\xb0\x02',b'\xff\x00\x00\x1d'}
def marker(raw):
    if not raw:return None
    b=bytes(raw)
    if len(b)>=5 and b[0]&128 and b[1:5] in KNOWN:return b[1:5].hex()
    # Legacy Google QUIC public header: flags, 8-byte connection id, version.
    if len(b)>=13 and b[0]&1 and b[9:13] in {b'Q043',b'Q046'}:return b[9:13].hex()
    return None

def inspect(name,data):
    j=json.loads(data);counts=collections.Counter();samples=[]
    for index,(key,v) in enumerate(j.items()):
        m=v['flow_metadata'];p=v['packet_data'];label=m.get('BF_label');sub=m.get('BF_sublabel')
        if key.split(',')[-1]!='17':continue
        counts['udp_flows']+=1
        versions={h for b in p['L4_raw_payload'][:30] if (h:=marker(b))}
        if not versions:continue
        counts['quic_marked_flows']+=1
        if m.get('BF_labeling_type')!='exact':counts['nonexact_quic']+=1;continue
        rawlen=len(p['timestamp'])
        if rawlen<10:counts['quic_short']+=1;continue
        if not marker(p['L4_raw_payload'][0]):counts['quic_midstream']+=1;continue
        label=sub or label
        if not label or label.startswith('/') or label.startswith('com.google.android.gms'):counts['background']+=1;continue
        n=min(30,rawlen);dt=np.diff(np.asarray(p['timestamp'][:n],dtype=np.float64))*1000
        sizes=np.asarray(p['L4_payload_bytes'][:n]);dirs=np.asarray(p['packet_dir'][:n])
        if np.any(dt<0) or sizes.max()>1500 or not set(dirs)<={0,1}:counts['invalid_input']+=1;continue
        x=np.zeros((3,30),dtype=np.float32);x[0,1:n]=dt;x[1,:n]=1-2*dirs;x[2,:n]=sizes
        uid=hashlib.sha256((name+'#'+str(index)).encode()).hexdigest()
        samples.append(dict(X=x,id=uid,app=label,device=m.get('BF_device','unknown'),capture=Path(name).stem,
            version=';'.join(sorted(versions)),activity=m.get('BF_activity','unknown')))
    return samples,dict(counts)

if __name__=='__main__':
    name=sys.argv[1];members=json.loads((HERE/'discovery'/f'{name}_members.json').read_text())
    if name=='mirage_appact':
        apps=sorted({r['name'].split('/')[1] for r in members if r['name'].endswith('.json')})
        candidates={a:[r for r in members if '/'+a+'/' in r['name'] and r['name'].endswith('.json') and 'gms.persistent' not in r['name'] and r['bytes']<220_000_000] for a in apps}
    else:
        apps=sorted({Path(r['name']).name.split('_',1)[1].split('_mirage')[0] for r in members if r['name'].endswith('.json')})
        candidates={a:[r for r in members if '_'+a+'_mirage' in r['name'] and r['bytes']<220_000_000] for a in apps}
    selected=[]
    for a,rs in candidates.items():
        if not rs:continue
        rs=sorted(rs,key=lambda r:Path(r['name']).name)
        # A bounded availability screen, first and last eligible capture per app.
        selected.extend([rs[0]]+([rs[-1]] if len(rs)>1 else []))
    out=HERE/name;out.mkdir(exist_ok=True);audit=[];samples=[]
    # The saved screen manifest is authoritative on reruns. The initial Video
    # manifest and the final bounded-coverage manifest are preserved separately.
    if (out/'screen_selection.json').exists():
        selected=json.loads((out/'screen_selection.json').read_text())
    (out/'screen_selection.json').write_text(json.dumps(selected,indent=2)+'\n')
    with remote(name) as z:
        for r in selected:
            data=z.read(r['name']);ss,counts=inspect(r['name'],data);samples.extend(ss)
            row=dict(member=r['name'],sha256=hashlib.sha256(data).hexdigest(),kept=len(ss),counts=counts,
                labels=dict(collections.Counter(s['app'] for s in ss)))
            audit.append(row);(out/'screen_audit.json').write_text(json.dumps(audit,indent=2)+'\n');print(json.dumps(row),flush=True)
    if samples:
        np.savez_compressed(out/'screen.npz',X=np.stack([s['X'] for s in samples]),**{k:np.array([s[k] for s in samples]) for k in samples[0] if k!='X'})
