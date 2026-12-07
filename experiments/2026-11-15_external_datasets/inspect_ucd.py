"""Read original UC Davis flow files, one first-30 sequence per file."""
import collections,datetime,hashlib,json,zipfile
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/'2026-11-14_main/external_ipt/discovery'
SOURCES={'pretrain':HERE/'discovery/ucd_pretraining.zip','script':OLD/'ucd_script.zip','human':OLD/'ucd_human.zip'}
rows=[];rejected=[]
for source,path in SOURCES.items():
    with zipfile.ZipFile(path) as z:
        for name in sorted(z.namelist()):
            if not name.endswith('.txt'):continue
            data=z.read(name);raw=np.loadtxt(data.splitlines(),dtype=np.float64,ndmin=2)
            if raw.shape[1]!=4 or len(raw)<10:
                rejected.append([source,name,'shape',raw.shape]);continue
            # Some upstream processing scripts append statistics; raw archives
            # should contain only packet rows. Reject invalid values explicitly.
            if not np.isfinite(raw).all() or not set(raw[:,3])<={0,1} or (raw[:,2]<=0).any():
                rejected.append([source,name,'invalid_packet_value']);continue
            first=raw[:30];dt=np.diff(first[:,1])*1000
            if (dt<0).any() or (first[:,2]>1500).any():
                rejected.append([source,name,'negative_time_or_size_over1500']);continue
            x=np.zeros((3,30),dtype=np.float32);x[0,1:len(first)]=dt;x[1,:len(first)]=2*first[:,3]-1;x[2,:len(first)]=first[:,2]
            t=float(raw[0,0]);day=datetime.datetime.fromtimestamp(t,datetime.timezone.utc).strftime('%Y-%m-%d')
            rows.append(dict(source=source,app=name.split('/')[1],id=hashlib.sha256(data).hexdigest(),
                name=name,X=x,start=t,end=float(raw[-1,0]),day=day,packets=len(raw),
                input_hash=hashlib.sha256(x.tobytes()).hexdigest(),sd_hash=hashlib.sha256(x[1:].tobytes()).hexdigest()))
    print(source,collections.Counter(r['app'] for r in rows if r['source']==source),flush=True)
out=HERE/'ucd';out.mkdir(exist_ok=True)
np.savez_compressed(out/'all.npz',X=np.stack([r['X'] for r in rows]),**{k:np.array([r[k] for r in rows]) for k in rows[0] if k!='X'})
audit=dict(rejected=rejected,counts={s:dict(collections.Counter(r['app'] for r in rows if r['source']==s)) for s in SOURCES},
    days={s:dict(collections.Counter(r['day'] for r in rows if r['source']==s)) for s in SOURCES},
    overlaps={})
for a,b in [('pretrain','script'),('pretrain','human'),('script','human')]:
    audit['overlaps'][a+'_'+b]={k:len({r[k] for r in rows if r['source']==a}&{r[k] for r in rows if r['source']==b}) for k in ['id','input_hash','sd_hash','day']}
(out/'audit.json').write_text(json.dumps(audit,indent=2)+'\n');print(json.dumps(audit,indent=2))
