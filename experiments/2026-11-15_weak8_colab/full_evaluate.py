"""Full validation calibration then frozen confirmation; never tune on test."""
from pathlib import Path
import argparse,json,time,gc,hashlib
import numpy as np,torch,xgboost as xgb
from core import metric,setup,dump
from fit_bias import fit
from experiment import load,neural
from features import features
H=Path(__file__).resolve().parent;C=53
def sha(p):return hashlib.file_digest(Path(p).open('rb'),'sha256').hexdigest()
def logits(split,record):
    d=load(split);arm=record['arm'];kind=record['cnn'];weight=record['tree_weight'];out=H/'full_cache'/split;out.mkdir(parents=True,exist_ok=True)
    cp=out/f'{kind}_{arm}.npy'
    if not cp.exists():
        m=neural(arm,kind);z=np.lib.format.open_memmap(cp,mode='w+',dtype='f4',shape=(len(d['y']),C));t=time.monotonic()
        with torch.inference_mode():
            for lo in range(0,len(z),1024):
                z[lo:lo+1024]=m(torch.as_tensor(np.array(d['X'][lo:lo+1024],dtype='f4'),device='cuda')).cpu().numpy()
                if lo%524288==0:print('FULL_CNN',split,kind,arm,lo,round(time.monotonic()-t,1),flush=True)
        z.flush();del z,m;torch.cuda.empty_cache()
    cnn=np.load(cp,mmap_mode='r')
    if weight==0:return cnn
    tp=out/(record['run']+'.npy')
    if not tp.exists():
        m=xgb.Booster();m.load_model(H/'runs'/record['run']/'model.ubj');m.set_param({'device':'cuda','nthread':2})
        z=np.lib.format.open_memmap(tp,mode='w+',dtype='f4',shape=(len(d['y']),C));t=time.monotonic()
        for lo in range(0,len(z),32768):
            f=features(d['X'][lo:lo+32768],d['s'][lo:lo+32768],arm,record['scope'])
            z[lo:lo+len(f)]=m.predict(xgb.DMatrix(f,nthread=2),output_margin=True)
            if lo%524288==0:print('FULL_TREE',split,record['run'],lo,round(time.monotonic()-t,1),flush=True)
        z.flush();del z,m;gc.collect()
    tree=np.load(tp,mmap_mode='r');return (1-weight)*cnn+weight*tree
def export(out,y,p,month,extra):
    out.mkdir(parents=True,exist_ok=True);np.save(out/'predictions.npy',np.asarray(p,dtype='i2'))
    r=dict(overall=metric(y,p),by_month={str(v):metric(y[month==v],p[month==v]) for v in np.unique(month)},**extra);dump(out/'metrics.json',r);return r
def select():
    assert not (H/'frozen.json').exists();chosen={}
    for arm in ['no_ipt','with_ipt']:
        for budget,scopes in [('first30',['packet']),('whole_flow',['hybrid','stats'])]:
            candidates=[]
            for scope in scopes:
                run=f'{scope}_{arm}_d7_r400';screen=json.loads((H/'runs'/run/'screen.json').read_text())['selected'];candidates.append(dict(**screen,run=run,arm=arm,scope=scope))
            rec=max(candidates,key=lambda r:r['macro_f1']);name=budget+'_'+arm;out=H/'selected'/name;out.mkdir(parents=True,exist_ok=True)
            cal=load('calibration');val=load('selection');z=logits('calibration',rec);v=logits('selection',rec)
            start=np.array(rec['bias'],dtype='f4');b,trace=fit(z,cal['y'],start);bounds=[8,16,29]
            cg=np.searchsorted(bounds,(cal['X'][:,1]!=0).sum(1));vg=np.searchsorted(bounds,(val['X'][:,1]!=0).sum(1));bb=np.tile(b,(4,1));cp=(z+b).argmax(1)
            for group in range(4):
                keep=cg==group;outside=~keep;fixed=np.bincount(cal['y'][outside].astype('i8')*C+cp[outside],minlength=C*C).reshape(C,C)
                bgroup,_=fit(z[keep],cal['y'][keep],b,fixed_cm=fixed);bb[group]=bgroup;cp[keep]=(z[keep]+bgroup).argmax(1)
            options=[]
            for strength in [0.,.5,1.]:
                bias=b[None]+strength*(bb-b[None]);pred=(v+bias[vg]).argmax(1);score=metric(val['y'],pred)
                options.append(dict(strength=strength,bias=bias.tolist(),macro_f1=score['macro_f1']))
            best=max(options,key=lambda r:(r['macro_f1'],-r['strength']));bias=dict(bias=best['bias'],length_boundaries=bounds,fitted_on='full XS calibration',selected_on='full novel-pattern M selection');dump(out/'bias.json',bias)
            pred=(v+np.array(best['bias'])[vg]).argmax(1);r=export(out,val['y'],pred,val['month'],dict(candidate=rec,raw_macro_f1=metric(val['y'],v.argmax(1))['macro_f1'],bias_options=options))
            chosen[name]=dict(**rec,budget=budget,bias_file=str(out.relative_to(H)/'bias.json'),bias_sha256=sha(out/'bias.json'),model_sha256=sha(H/'runs'/rec['run']/'model.ubj'),cnn_sha256=sha(H/'assets'/f'{rec["cnn"]}_{arm}.pt'),full_selection_macro_f1=r['overall']['macro_f1'])
            print('FULL_SELECTED',name,100*r['overall']['macro_f1'],flush=True);del z,v;gc.collect()
    dump(H/'frozen.json',dict(models=chosen,confirmation_accessed=False,criterion='53-class Macro-F1 on full new selection; all thresholds frozen',cohort_rule=json.loads((H/'data/ready.json').read_text())))
    print('FROZEN_READY',sha(H/'frozen.json'),flush=True)
def evaluate(split):
    frozen=json.loads((H/'frozen.json').read_text());d=load(split)
    for name,r in frozen['models'].items():
        out=H/'evaluation'/split/name
        if (out/'metrics.json').exists():continue
        assert sha(H/r['bias_file'])==r['bias_sha256'] and sha(H/'runs'/r['run']/'model.ubj')==r['model_sha256']
        assert sha(H/'assets'/f'{r["cnn"]}_{r["arm"]}.pt')==r['cnn_sha256']
        z=logits(split,r);b=json.loads((H/r['bias_file']).read_text());g=np.searchsorted(b['length_boundaries'],(d['X'][:,1]!=0).sum(1));pred=(z+np.array(b['bias'])[g]).argmax(1)
        result=export(out,d['y'],pred,d['month'],dict(frozen_sha256=sha(H/'frozen.json'),raw_macro_f1=metric(d['y'],z.argmax(1))['macro_f1']));print('FINAL',split,name,100*result['overall']['macro_f1'],flush=True);del z;gc.collect()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['select','confirmation','reference']);a=p.parse_args();setup(2)
    if a.phase=='select':select()
    else:evaluate(a.phase)
