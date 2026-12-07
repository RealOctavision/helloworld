import numpy as np, json, probe as P
out={}; save=lambda: (P.HERE/'results.json').write_text(json.dumps(out,ensure_ascii=False,indent=1))
strip=lambda m:{k:v for k,v in m.items() if not isinstance(v,list)}
q1=np.flatnonzero(P.tr_all); jan=np.flatnonzero(P.mo==202501); mar=np.flatnonzero(P.mo==202503)
# 1) information ladder, trained on all of Q1
LAD=[('S0 PPI(크기·방향·간격)',['ppi']),('S1 +헤더 유형',['ppi','type']),('S2 +평문 헤더 필드',['ppi','type','hdr_num','hdr_cat']),('S3 +요약 특징',['ppi','type','hdr_num','hdr_cat','eng']),
     ('S4 +흐름 전체 통계(30개 이후)',['ppi','type','hdr_num','hdr_cat','eng','flow_end']),('S5 +Initial 해독 정보',['ppi','type','hdr_num','hdr_cat','eng','flow_end','tls','ua']),
     ('S6 +서버 주소 정보',['ppi','type','hdr_num','hdr_cat','eng','flow_end','tls','ua','infra'])]
out['ladder']={}
for name,parts in LAD:
    if name.startswith('S3'):
        m,pp,clf=P.fit_eval(parts,q1,ret=True); np.savez_compressed(P.HERE/'s3_pred.npz',pp=pp.astype(np.float16),y=P.y[P.te],rtype=P.RTYPE[P.te],id=P.P['id'][P.te])
        out['s3_detail']={'f1':m['f1'],'precision':m['precision'],'recall':m['recall'],'classes':P.CLS}
    else: m=P.fit_eval(parts,q1)
    out['ladder'][name]=strip(m); print(name,strip(m),flush=True); save()
# 2) training-data ladder with PPI only and with S2
out['data']={}
for name,idx in [('1월 전체',jan),('3월 전체',mar)]:
    for fs,parts in [('PPI',['ppi']),('S2',['ppi','type','hdr_num','hdr_cat'])]:
        m=P.fit_eval(parts,idx); out['data'][f'{name} | {fs}']=strip(m); print(name,fs,strip(m),flush=True); save()
# 3) small-budget (200/class from January): random vs type-balanced sampling, 5 seeds
out['small']={}
for fs,parts in [('PPI',['ppi']),('PPI+유형',['ppi','type'])]:
    for mode in ['random','type_balanced']:
        f=[];br=[];rr=[];fr=[]
        for seed in range(5):
            rng=np.random.default_rng(100+seed); pick=[]
            for c in range(P.C):
                pool=jan[P.y[jan]==c]
                if mode=='random': pick.append(rng.choice(pool,min(200,len(pool)),replace=False))
                else:
                    r=pool[P.RTYPE[pool]]; fu=pool[~P.RTYPE[pool]]; nr=min(100,len(r)); nf=min(200-nr,len(fu)); nr=min(200-nf,len(r))
                    pick.append(np.concatenate([rng.choice(r,nr,replace=False),rng.choice(fu,nf,replace=False)]))
            idx=np.concatenate(pick); m,pp,clf=P.fit_eval(parts,idx,seed=seed,iters=100,ret=True); yp=clf.classes_[pp.argmax(1)]; yt=P.y[P.te]; rt=P.RTYPE[P.te]
            f.append(m['macro_f1']); br.append(m['balanced_recall'])
            rr.append(np.mean([(yp[(yt==c)&rt]==c).mean() for c in range(P.C) if ((yt==c)&rt).sum()>=30])*100); fr.append(np.mean([(yp[(yt==c)&~rt]==c).mean() for c in range(P.C) if ((yt==c)&~rt).sum()>=30])*100)
        out['small'][f'{fs} | {mode}']={'macro_f1':float(np.mean(f)),'macro_f1_sd':float(np.std(f,ddof=1)),'balanced_recall':float(np.mean(br)),'recall_0rtt':float(np.mean(rr)),'recall_full':float(np.mean(fr)),'per_seed_f1':f}
        print(fs,mode,out['small'][f'{fs} | {mode}'],flush=True); save()
print('DONE')
