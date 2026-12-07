"""Does hiding handshake information make a January-trained model survive to April?
Variants act on the 60 PPI features (ipt 0..29, signed size 30..59); QUIC_PACKETS tells which datagrams carry long-header packets."""
import numpy as np, json, probe as P
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
ipt=P.ipt.copy(); ss=P.ss.copy(); lh=P.lh&P.valid; valid=P.valid
def raw(): return np.concatenate([ipt,ss],1)
def mask8():
    a,b=ipt.copy(),ss.copy(); a[:,:8]=0; b[:,:8]=0; return np.concatenate([a,b],1)
def type_size():   # keep direction and timing of long-header datagrams, hide their size
    b=ss.copy(); b[lh]=np.sign(b[lh]); return np.concatenate([ipt,b],1)
def type_all():    # blank long-header datagrams completely (position kept)
    a,b=ipt.copy(),ss.copy(); a[lh]=0; b[lh]=0; return np.concatenate([a,b],1)
def type_drop():   # remove long-header datagrams and left-align the remaining ones
    a=np.zeros_like(ipt); b=np.zeros_like(ss); keep=valid&~lh; order=np.argsort(~keep,axis=1,kind='stable')
    a=np.take_along_axis(np.where(keep,ipt,0),order,1); b=np.take_along_axis(np.where(keep,ss,0),order,1); return np.concatenate([a,b],1)
def type_size_flag():  # hide long-header sizes but tell the model which datagrams were long-header (flags)
    return np.concatenate([type_size(),P.X[:,60:90]],1)
V={'원본 PPI':raw,'앞 8개 지움(선행연구)':mask8,'long-header 크기만 가림':type_size,'long-header 크기 가림+유형 표시':type_size_flag,'long-header 통째로 지움':type_all,'long-header 제거 후 당김':type_drop}
jan=np.flatnonzero(P.mo==202501); mar=np.flatnonzero(P.mo==202503); yt=P.y[P.te]; out={}
G=[c for c,s in enumerate(P.CLS) if s.startswith('google') or s=='youtube']
for name,fn in V.items():
    M=fn(); out[name]={}
    for tn,idx in [('jan',jan),('mar',mar)]:
        clf=HGB(max_iter=150,learning_rate=0.05,max_leaf_nodes=63,min_samples_leaf=20,early_stopping=False,random_state=0).fit(M[idx],P.y[idx])
        m=P.metrics(yt,clf.predict(M[P.te])); out[name][tn]={'macro_f1':m['macro_f1'],'accuracy':m['accuracy'],'google_f1':float(np.mean([m['f1'][c] for c in G]))*100,'f1':m['f1']}
    print(name,{k:(round(v['macro_f1'],1),round(v['google_f1'],1),round(v['accuracy'],1)) for k,v in out[name].items()},flush=True)
    (P.HERE/'mask_results.json').write_text(json.dumps(out,ensure_ascii=False,indent=1))
print('DONE')
