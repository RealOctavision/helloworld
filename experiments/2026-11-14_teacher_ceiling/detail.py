import numpy as np, json, probe as P
q1=np.flatnonzero(P.tr_all); jan=np.flatnonzero(P.mo==202501); mar=np.flatnonzero(P.mo==202503)
yt=P.y[P.te]; rt=P.RTYPE[P.te]; out={}
for name,parts,idx in [('jan_ppi',['ppi'],jan),('mar_ppi',['ppi'],mar),('q1_s2',['ppi','type','hdr_num','hdr_cat'],q1)]:
    m,pp,clf=P.fit_eval(parts,idx,ret=True); yp=clf.classes_[pp.argmax(1)]
    out[name]={'macro_f1':m['macro_f1'],'f1':m['f1'],'precision':m['precision'],'recall':m['recall'],
      'recall_R':[float((yp[(yt==c)&rt]==c).mean()) if ((yt==c)&rt).sum()>=30 else None for c in range(P.C)],
      'recall_F':[float((yp[(yt==c)&~rt]==c).mean()) if ((yt==c)&~rt).sum()>=30 else None for c in range(P.C)]}
    if name=='q1_s2':
        cm=np.zeros((P.C,P.C),int); np.add.at(cm,(yt,yp),1); out['q1_s2']['confusion']=cm.tolist(); np.savez_compressed(P.HERE/'s2_pred.npz',pp=pp.astype(np.float16),y=yt,rtype=rt)
    print(name,round(m['macro_f1'],1),flush=True)
out['classes']=P.CLS; out['support']=np.bincount(yt,minlength=P.C).tolist()
(P.HERE/'detail.json').write_text(json.dumps(out,ensure_ascii=False,indent=1))
print(f"{'service':22s} {'n':>6s} | Jan→Mar학습 F1 | Q1+S2: P    R    F1 | R/F recall")
for c,s in enumerate(P.CLS):
    a,b,d=out['jan_ppi'],out['mar_ppi'],out['q1_s2']; f=lambda v:'  - ' if v is None else f'{v*100:4.0f}'
    print(f"{s:22s} {out['support'][c]:6d} | {a['f1'][c]*100:5.1f} → {b['f1'][c]*100:5.1f} | {d['precision'][c]*100:5.1f} {d['recall'][c]*100:5.1f} {d['f1'][c]*100:5.1f} | {f(d['recall_R'][c])} {f(d['recall_F'][c])}")
cm=np.array(out['q1_s2']['confusion']); np.fill_diagonal(cm,0); top=np.dstack(np.unravel_index(np.argsort(-cm.ravel())[:10],cm.shape))[0]
print('top confusions (true→pred, count):',[(P.CLS[i],P.CLS[j],int(cm[i,j])) for i,j in top])
