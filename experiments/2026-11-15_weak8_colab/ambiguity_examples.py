"""Illustrative identical-input training groups, never a test or F1 ceiling."""
from pathlib import Path
import json,time
import numpy as np
H=Path(__file__).resolve().parent;P=H.parent/'2026-11-15_target90_colab'
start=time.monotonic();x=np.load(P/'large/X.npy',mmap_mode='r');y=np.load(P/'large/y.npy',mmap_mode='r')
names=json.loads((H/'assets/classes_manifest.json').read_text())['classes']
signed=np.ascontiguousarray(x[:,1]*x[:,2],dtype='<i2');key=signed.view('V60').ravel()
u,first,inv,counts=np.unique(key,return_index=True,return_inverse=True,return_counts=True)
length=np.count_nonzero(signed[first],axis=1);rows=[]
for target,other in [('usercentrics','default-background'),('google-imasdk','google-background'),('facebook-messenger','facebook-web'),('google-fonts','google-ads')]:
    c=names.index(target);d=names.index(other);a=np.bincount(inv[y==c],minlength=len(u));b=np.bincount(inv[y==d],minlength=len(u));eligible=(a>0)&(b>0)
    if not eligible.any():continue
    # Prefer a full30 example if available; otherwise longest shared sequence.
    maxlen=int(length[eligible].max());eligible &= length==maxlen
    choices=np.flatnonzero(eligible);group=int(choices[np.argmax(np.minimum(a[choices],b[choices]))]);ix=np.flatnonzero(inv==group)
    assert np.all(signed[ix]==signed[first[group]])
    support=np.bincount(y[ix],minlength=53)
    rows.append(dict(target=target,confuser=other,valid_packets=maxlen,signed_sizes=signed[first[group]].tolist(),training_rows=int(counts[group]),label_counts={names[k]:int(support[k]) for k in np.flatnonzero(support)},scope='training pool only; first30 size+direction exactly identical, time excluded'))
result=dict(examples=rows,training_rows=len(y),note='Illustrative selected groups, not representative rates or a Macro-F1 bound. No identifiers, domains or decrypted contents included.',seconds=time.monotonic()-start)
(H/'ambiguity_examples.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
for r in rows:print(r['target'],r['valid_packets'],r['label_counts'],flush=True)
