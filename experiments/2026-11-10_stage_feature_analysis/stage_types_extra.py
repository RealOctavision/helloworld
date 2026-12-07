"""Supporting numbers for the report: where long-header datagrams end, per-service medians, overlaps (type-based features)."""
from pathlib import Path
import json, sys, numpy as np
HERE=Path(__file__).resolve().parent; sys.path.insert(0,str(HERE))
src=(HERE/'stage_types.py').read_text(); src=src[:src.index('Xtr=feats(')]
g={'__file__':str(HERE/'stage_types.py')}; exec(src,g)
z,t,ppi,TF=g['z'],g['t'],g['ppi'],g['TF']
Xtr=g['feats'](np.asarray(ppi[z['rows_tr']]),t['QP_tr']); Xte=g['feats'](np.asarray(ppi[z['rows_te']]),t['QP_te'])
names=[n for n,_ in TF]; j=names.index
X=np.vstack([Xtr,Xte]); T7=X[:,j('T7_last_LH_position')]; T7=T7[T7>0]
out={'T7_p10_p50_p90':[float(np.percentile(T7,q)) for q in (10,50,90)],'C1t_median':float(np.median(X[:,j('C1t_noLH_datagrams')])),
     'share_T7_le10':float((T7<=10).mean()),'share_T7_le7':float((T7<=7).mean()),'T7_hist':np.bincount(T7.astype(int),minlength=31).tolist()}
Y=z['Ytr']; S=list(z['services'])
out['medians']={s:{n:float(np.median(Xtr[Y==k][:,j(n)])) for n in names} for k,s in enumerate(S)}
def overlap(a,b,col,nb=60):
    va,vb=Xtr[Y==S.index(a)][:,j(col)],Xtr[Y==S.index(b)][:,j(col)]
    lo,hi=np.percentile(np.concatenate([va,vb]),[0.5,99.5]); e=np.linspace(lo,hi,nb+1)
    pa=np.histogram(np.clip(va,lo,hi),e)[0]/len(va); pb=np.histogram(np.clip(vb,lo,hi),e)[0]/len(vb); return float(np.minimum(pa,pb).sum())
pairs=[('google-drive','google-www'),('youtube','google-usercontent'),('instagram','tiktok'),('snapchat','spotify')]
out['overlap_type']={f'{a}|{b}':{c:overlap(a,b,c) for c in ['B1t_server_LH_bytes','B3_first_server_size','C3t_noLH_server_bytes','C5t_first_noLH_request']} for a,b in pairs}
(HERE/'stage_types_extra.json').write_text(json.dumps(out,ensure_ascii=False,indent=1))
print({k:v for k,v in out.items() if k not in ('medians','T7_hist')})
for s,v in sorted(out['medians'].items(),key=lambda x:x[1]['B1t_server_LH_bytes']): print(f"{s:22s} A1={v['A1_first_client_size']:.0f} B3={v['B3_first_server_size']:.0f} B1t={v['B1t_server_LH_bytes']:.0f} T7={v['T7_last_LH_position']:.0f} C1t={v['C1t_noLH_datagrams']:.0f}")
