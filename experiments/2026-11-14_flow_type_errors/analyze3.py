"""(E) Jan hold-out vs April recall by flow type; (F) recall on each service's majority vs minority training type."""
from pathlib import Path
import numpy as np, json
HERE=Path(__file__).resolve().parent
A=json.loads((HERE/'results.json').read_text()); B=json.loads((HERE/'results2.json').read_text())
CLS=list(A['per_service_R_share']); G=[s for s in CLS if s.startswith('google') or s=='youtube']
tr={s:A['per_service_R_share'][s]['train'] for s in CLS}; out={}
for M in ['M2','M5']:
    rows=[]
    for s in CLS:
        jr,jf=B['D_january'][M]['per_service'][s]; a=A['models'][M]['per_service_recall'][s]; ar,af=a['R'],a['F']
        rows.append((s,jr,jf,ar,af))
    def mean(idx,sel):
        v=[r[idx] for r in rows if sel(r[0]) and None not in (r[1],r[2],r[3],r[4])]; return float(np.mean(v))*100,len(v)
    out[M]={'E':{g:{'jan_R':mean(1,f)[0],'apr_R':mean(3,f)[0],'jan_F':mean(2,f)[0],'apr_F':mean(4,f)[0],'n_services':mean(1,f)[1]} for g,f in [('google',lambda s:s in G),('nongoogle',lambda s:s not in G),('all',lambda s:True)]}}
    # majority/minority by training share (services with share between 0.1 and 0.9 so both types exist in training: >=20 of 200)
    maj=[];mino=[];jmaj=[];jmin=[]
    for s,jr,jf,ar,af in rows:
        if None in (jr,jf,ar,af): continue
        r_major=tr[s]>=0.5
        maj.append(ar if r_major else af); mino.append(af if r_major else ar); jmaj.append(jr if r_major else jf); jmin.append(jf if r_major else jr)
    out[M]['F']={'jan_majority':float(np.mean(jmaj))*100,'jan_minority':float(np.mean(jmin))*100,'apr_majority':float(np.mean(maj))*100,'apr_minority':float(np.mean(mino))*100,'n_services':len(maj)}
(HERE/'results3.json').write_text(json.dumps(out,ensure_ascii=False,indent=1))
for M in out:
    print(M,'E',{g:{k:round(v,1) for k,v in d.items()} for g,d in out[M]['E'].items()})
    print(M,'F',{k:round(v,1) for k,v in out[M]['F'].items()})
