"""Paired service/other boundary errors on both fixed evaluation cohorts."""
import csv
import json
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parent
E=ROOT.parent
BASE=E/'2026-11-22_widehead_macro95'
DATA=E/'2026-11-19_ads_drift/cache'
META=json.loads((ROOT/'labels.json').read_text())
LABELS=META['labels'];MAP=np.array(META['mapping'])
SEEDS=(815,816,817)

def measures(cm):
    tp=np.diag(cm);obs=cm.sum(1);pred=cm.sum(0)
    f1=2*tp/np.maximum(1,obs+pred)
    fp=int(cm[50,:50].sum());fn=int(cm[:50,50].sum())
    return dict(macro_f1=float(f1.mean()),named_macro_f1=float(f1[:50].mean()),other_f1=float(f1[50]),
                accuracy=float(tp.sum()/cm.sum()),other_as_service=fp,service_as_other=fn,
                service_as_different_service=int(cm[:50,:50].sum()-tp[:50].sum()),
                other_as_service_rate=fp/obs[50],service_as_other_rate=fn/obs[:50].sum())

def day_matrix(y,pred,days):
    return np.bincount((days*51+y)*51+pred,minlength=(days.max()+1)*51**2).reshape(-1,51,51)

def boot(cm,w):
    cnt=lambda values:w@values
    tp=cnt(np.diagonal(cm,axis1=1,axis2=2))
    den=cnt(cm.sum(1)+cm.sum(2))
    return (2*tp/np.maximum(1,den)).mean(1)

def main():
    published=E/'2026-11-22_background_exclusion/서비스50종과_기타1종.csv'
    with published.open(encoding='utf-8-sig') as stream:
        prior={(v['split'],v['model']):v for v in csv.DictReader(stream)}
    totals={};services=[];runs=[]
    for part in ('test','blind'):
        src=DATA/part;original=np.load(src/'y.npy',mmap_mode='r');y=MAP[original]
        folder=E/'2026-11-18_final_headtohead/test' if part=='test' else src
        day=np.load(folder/'day.npy',mmap_mode='r')
        if part=='test':
            ix=np.load(src/'ix.npy',mmap_mode='r')
            day=day[ix];assert np.array_equal(MAP[np.load(folder/'y.npy',mmap_mode='r')[ix]],y)
        days=np.unique(day,return_inverse=True)[1]
        n=days.max()+1
        w=np.random.default_rng(221151).multinomial(n,np.ones(n)/n,size=1000)
        differences=[];delta_fp=[];delta_fn=[];means={'merged53':[],'trained51':[]}
        background={}
        for c in np.flatnonzero(MAP==50):
            background[META['original_labels'][c]]=dict(rows=int((original==c).sum()),merged53=[],trained51=[])
        for seed in SEEDS:
            base=BASE if seed==815 else BASE/'seeds'/f'w{seed}'
            pred0=MAP[np.load(base/(part+'_pred.npy'))]
            pred1=np.load(ROOT/str(seed)/(part+'_pred.npy'))
            assert pred1.shape==y.shape and pred1.max()<51
            for c in np.flatnonzero(MAP==50):
                group=background[META['original_labels'][c]]
                for tag,p in [('merged53',pred0),('trained51',pred1)]:
                    group[tag].append(int(((original==c)&(p!=50)).sum()))
            a=day_matrix(y,pred0,days); b=day_matrix(y,pred1,days)
            gains=100*(boot(b,w)-boot(a,w));differences.append(gains)
            delta_fp.append(w@(b[:,50,:50]-a[:,50,:50]).sum(1));delta_fn.append(w@(b[:,:50,50]-a[:,:50,50]).sum(1))
            for tag,cm in (('merged53',a.sum(0)),('trained51',b.sum(0))):
                m=measures(cm)
                if tag=='merged53':
                    pr=prior[part,f'w{seed}']
                    assert abs(m['macro_f1']-float(pr['macro_f1_51']))<1e-10
                    assert m['other_as_service']==int(pr['other_called_named']) and m['service_as_other']==int(pr['named_called_other'])
                else:
                    mr=json.loads((ROOT/str(seed)/(part+'.json')).read_text())['after']
                    assert abs(m['macro_f1']-mr['macro_f1'])<1e-10
                means[tag].append(m);runs.append(dict(split=part,seed=seed,model=tag,**m))
                for i,name in enumerate(LABELS[:50]):
                    services.append(dict(split=part,seed=seed,model=tag,service=name,other_as_this=int(cm[50,i]),
                                         this_as_other=int(cm[i,50]),support=int(cm[i].sum()),
                                         f1=2*cm[i,i]/max(1,cm[i].sum()+cm[:,i].sum())))
        totals[part]={tag:{k:float(np.mean([m[k] for m in ms])) for k in ms[0]} for tag,ms in means.items()}
        for tag in ('merged53','trained51'):
            assert sum(sum(s[tag]) for s in background.values())==sum(s['other_as_service'] for s in means[tag])
        totals[part].update(rows=len(y),other=int((y==50).sum()),days=int(n),background_false_positives=background,
                            delta_macro95_pp=np.quantile(np.mean(differences,axis=0),[.025,.975]).tolist(),
                            delta_other_as_service95=np.quantile(np.mean(delta_fp,axis=0),[.025,.975]).tolist(),
                            delta_service_as_other95=np.quantile(np.mean(delta_fn,axis=0),[.025,.975]).tolist())
    for file,rows in [('seeds.csv',runs),('services.csv',services)]:
        with (ROOT/file).open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    (ROOT/'comparison.json').write_text(json.dumps(totals,indent=2)+'\n')
    print(json.dumps(totals,indent=2))

if __name__=='__main__':main()
