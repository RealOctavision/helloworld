from pathlib import Path
from collections import Counter
import hashlib,io,json,zipfile
import numpy as np
root=Path('/content/quic_autoloop_20261001/ucdavis19');audit=json.loads((root/'audit.json').read_text())
counts=Counter();examples=[];rows=[]
for partition in audit['partitions']:
    with zipfile.ZipFile(root/'raw'/(partition+'.zip')) as z:
        for row in audit['invalid_flows']:
            if not row['id'].startswith(partition+'/'):continue
            blob=z.read(row['id']);data=np.loadtxt(io.BytesIO(blob),ndmin=2)
            absdiff=np.diff(data[:,0]);reldiff=np.diff(data[:,1])
            absidx=np.flatnonzero(absdiff<0);relidx=np.flatnonzero(reldiff<0)
            result=dict(id=row['id'],reason=row['error'],packets=len(data),absolute_negative_pairs=len(absidx),relative_negative_pairs=len(relidx),
                absolute_negative_prefix_pairs=int((absidx<29).sum()),relative_negative_prefix_pairs=int((relidx<29).sum()),
                absolute_min_delta=float(absdiff.min()),relative_min_delta=float(reldiff.min()),
                relative_rounded_negative_prefix_pairs=int((np.rint(reldiff[:29]*1000)<0).sum()))
            rows.append(result)
            for key in ['absolute_negative_prefix_pairs','relative_negative_prefix_pairs','relative_rounded_negative_prefix_pairs']:
                if result[key]:counts[key+'_flows']+=1
            if len(examples)<6 or (result['relative_negative_prefix_pairs'] and sum(x.get('prefix_case',False) for x in examples)<6):
                idx=int(relidx[0] if len(relidx) else absidx[0]);lines=blob.decode().splitlines()
                examples.append(dict(**result,index=idx,prefix_case=bool(result['relative_negative_prefix_pairs']),lines=lines[max(0,idx-1):idx+3]))
report=dict(invalid_by_first_assert=dict(Counter(r['reason'] for r in rows)),prefix_counts=dict(counts),examples=examples,rows=rows)
(root/'time_diagnostic.json').write_text(json.dumps(report,indent=2))
print('UCDAVIS_TIME_DIAGNOSTIC_BEGIN');print(json.dumps({k:v for k,v in report.items() if k!='rows'}));print('UCDAVIS_TIME_DIAGNOSTIC_END')
