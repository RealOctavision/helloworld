"""Full calibration/selection, then immutable evaluation of fixed candidates.
No confirmation input is opened before frozen.json is saved.
"""
from pathlib import Path
import argparse,json,time,gc,hashlib
import numpy as np,torch,xgboost as xgb
from core import metric,setup,dump
from fit_bias import fit
from experiment import load,neural
from features import features
from context_model import forward_neural
H=Path(__file__).resolve().parent;C=53
def sha(p):return hashlib.file_digest(Path(p).open('rb'),'sha256').hexdigest()
def model_path(r):return H/'runs'/r['run']/('model.cbm' if r.get('learner')=='catboost' else 'model.ubj')
def logits(split,r):
    d=load(split);arm=r['arm'];kind=r['cnn'];weight=r['tree_weight'];out=H/'full_cache'/split;out.mkdir(parents=True,exist_ok=True)
    cp=out/f'{kind}_{arm}.npy'
    if not cp.exists():
        m=neural(arm,kind);temporary=cp.with_suffix('.partial.npy');z=np.lib.format.open_memmap(temporary,mode='w+',dtype='f4',shape=(len(d['y']),C));t=time.monotonic()
        with torch.inference_mode():
            for lo in range(0,len(z),1024):
                z[lo:lo+1024]=forward_neural(m,torch.as_tensor(np.array(d['X'][lo:lo+1024],dtype='f4'),device='cuda'),d['s'][lo:lo+1024],d['q'][lo:lo+1024] if 'q' in d else None,d['e'][lo:lo+1024] if 'e' in d else None).cpu().numpy()
                if lo%1048576==0:print('FULL_CNN',split,kind,arm,lo,round(time.monotonic()-t,1),flush=True)
        z.flush();del z,m;temporary.replace(cp);torch.cuda.empty_cache()
    cnn=np.load(cp,mmap_mode='r')
    if weight==0:return cnn
    tp=out/(r.get('tree_cache',r['run'])+'.npy')
    if not tp.exists():
        if r.get('learner')=='catboost':
            from categorical import CatBoostClassifier,Pool,inputs
            m=CatBoostClassifier();m.load_model(str(model_path(r)))
        else:
            m=xgb.Booster();m.load_model(model_path(r));m.set_param({'device':'cuda','nthread':2})
        temporary=tp.with_suffix('.partial.npy');z=np.lib.format.open_memmap(temporary,mode='w+',dtype='f4',shape=(len(d['y']),C));t=time.monotonic()
        for lo in range(0,len(z),32768):
            xx=d['X'][lo:lo+32768];ss=d['s'][lo:lo+32768]
            if r.get('learner')=='catboost':pred=m.predict(Pool(inputs(xx,ss,arm,r['kind'])),prediction_type='RawFormulaVal',thread_count=2)
            else:pred=m.predict(xgb.DMatrix(features(xx,ss,arm,r['scope'],d['q'][lo:lo+32768] if r['scope']=='visible' else None),nthread=2),output_margin=True)
            z[lo:lo+len(xx)]=pred
            if lo%1048576==0:print('FULL_TREE',split,r['run'],lo,round(time.monotonic()-t,1),flush=True)
        z.flush();del z,m;temporary.replace(tp);gc.collect()
    weight=np.array(r.get('class_weights',weight),dtype='f4')
    return (1-weight)*cnn+weight*np.load(tp,mmap_mode='r')
def export(out,y,p,month,extra):
    out.mkdir(parents=True,exist_ok=True);np.save(out/'predictions.npy',np.asarray(p,dtype='i2'))
    r=dict(overall=metric(y,p),by_month={str(v):metric(y[month==v],p[month==v]) for v in np.unique(month)},**extra);dump(out/'metrics.json',r);return r
def shortlist(budget,arm):
    rows=[]
    for path in sorted((H/'runs').glob('*/screen.json')):
        protocol=json.loads((path.parent/'protocol.json').read_text())
        if protocol['arm']!=arm:continue
        learner='joint_neural' if protocol.get('learner')=='joint_neural' else ('catboost' if 'catboost' in protocol else 'xgboost');scope=protocol.get('scope','hybrid')
        if budget=='first30' and scope not in ['packet','events_first30']:continue
        if budget=='whole_flow' and scope in ['packet','events_first30']:continue
        rec=json.loads(path.read_text())['selected']
        if rec['tree_weight']==0 and protocol.get('learner')!='joint_neural':continue
        rows.append(dict(**rec,run=path.parent.name,arm=arm,scope=scope,learner=learner,kind=protocol.get('kind'),tree_cache=protocol.get('tree_source',path.parent.name)))
    rows.sort(key=lambda r:r['macro_f1'],reverse=True)
    if budget=='first30':
        bases=[]
        for path in sorted((H/'cache').glob(f'baseline_*_{arm}.json')):
            kind=path.stem.removeprefix('baseline_').removesuffix('_'+arm)
            b=json.loads(path.read_text());b.update(cnn=kind,tree_weight=0,run=None,arm=arm,scope='packet',learner='none',kind=None);bases.append(b)
        best=max(bases,key=lambda r:r['macro_f1']);chosen=[best]+rows[:1]
        if best['cnn']=='expanded_data':
            chosen += [r for r in bases if r['cnn']=='expanded_control']
        return chosen
    chosen=rows[:2]
    if chosen and chosen[0]['cnn'].startswith('context_'):
        controls=[r for r in rows if not r['cnn'].startswith('context_')]
        if controls and controls[0] not in chosen:chosen.append(controls[0])
    if chosen and chosen[0]['cnn'].startswith(('continued_','expanded_')):
        controls=[r for r in rows if r['cnn'] in ['mlp','position'] and r['tree_cache']==chosen[0]['tree_cache']]
        if controls and controls[0] not in chosen:chosen.append(controls[0])
        if chosen[0]['cnn']=='expanded_data':
            controls=[r for r in rows if r['cnn']=='expanded_control' and r['tree_cache']==chosen[0]['tree_cache']]
            if controls and controls[0] not in chosen:chosen.append(controls[0])
    return chosen
def calibrate(r,name):
    out=H/'full_candidates'/name
    if (out/'record.json').exists():return json.loads((out/'record.json').read_text())
    cal=load('calibration');val=load('selection');z=logits('calibration',r);v=logits('selection',r)
    b,trace=fit(z,cal['y'],np.array(r['bias'],dtype='f4'));bounds=[8,16,29]
    cg=np.searchsorted(bounds,(cal['X'][:,1]!=0).sum(1));vg=np.searchsorted(bounds,(val['X'][:,1]!=0).sum(1));bb=np.tile(b,(4,1));cp=(z+b).argmax(1)
    for group in range(4):
        keep=cg==group;outside=~keep;fixed=np.bincount(cal['y'][outside].astype('i8')*C+cp[outside],minlength=C*C).reshape(C,C)
        bb[group],_=fit(z[keep],cal['y'][keep],b,fixed_cm=fixed);cp[keep]=(z[keep]+bb[group]).argmax(1)
    options=[]
    for strength in [0.,.5,1.]:
        bias=b[None]+strength*(bb-b[None]);pred=(v+bias[vg]).argmax(1);score=metric(val['y'],pred)
        options.append(dict(strength=strength,bias=bias.tolist(),macro_f1=score['macro_f1']))
    best=max(options,key=lambda t:(t['macro_f1'],-t['strength']));bias=dict(bias=best['bias'],length_boundaries=bounds,fitted_on='full XS calibration',selected_on='full novel-pattern M selection');dump(out/'bias.json',bias)
    pred=(v+np.array(best['bias'])[vg]).argmax(1);result=export(out,val['y'],pred,val['month'],dict(candidate=r,raw_macro_f1=metric(val['y'],v.argmax(1))['macro_f1'],bias_options=options))
    record=dict(**r,bias_file=str(out.relative_to(H)/'bias.json'),bias_sha256=sha(out/'bias.json'),model_sha256=sha(model_path(r)) if r['tree_weight'] else None,cnn_sha256=sha(H/'assets'/f'{r["cnn"]}_{r["arm"]}.pt'),full_selection_macro_f1=result['overall']['macro_f1'],candidate_id=name)
    dump(out/'record.json',record);print('FULL_CANDIDATE',name,100*record['full_selection_macro_f1'],flush=True);del z,v;gc.collect();return record
def select():
    assert not (H/'frozen.json').exists();models={};deploy={};candidates={}
    for arm in ['no_ipt','with_ipt']:
        for budget in ['first30','whole_flow']:
            track=budget+'_'+arm;short=shortlist(budget,arm);dump(H/'shortlists'/f'{track}.json',short)
            records=[calibrate(r,track+'_'+str(i)) for i,r in enumerate(short)];candidates[track]=records
            best=max(records,key=lambda r:r['full_selection_macro_f1'])
            if best['tree_weight']:
                from gated_fusion import fit_weights
                cal=load('calibration');cc=np.load(H/'full_cache/calibration'/f'{best["cnn"]}_{arm}.npy',mmap_mode='r');ct=np.load(H/'full_cache/calibration'/(best.get('tree_cache',best['run'])+'.npy'),mmap_mode='r')
                bias_spec=json.loads((H/best['bias_file']).read_text());cg=np.searchsorted(bias_spec['length_boundaries'],(cal['X'][:,1]!=0).sum(1));bias=np.array(bias_spec['bias'],dtype='f4')[cg]
                weights,trace=fit_weights(cc,ct,cal['y'],bias,best['tree_weight'])
                dump(H/'shortlists'/f'{track}_gates.json',dict(weights=weights.tolist(),trace=trace,fit_split='calibration',classes_optimized=[49,20,9,30,13,45,10,8],base_candidate=best['candidate_id']))
                if not np.all(weights==best['tree_weight']):
                    base={k:v for k,v in best.items() if k not in ['bias_file','bias_sha256','model_sha256','cnn_sha256','full_selection_macro_f1','candidate_id']}
                    # One additional calibrated contender; global weights remain eligible.
                    base.update(class_weights=weights.tolist(),fusion='weak8 class-dependent; calibration-fitted',global_control=best['candidate_id'])
                    records.append(calibrate(base,track+'_gated'))
                    best=max(records,key=lambda r:r['full_selection_macro_f1'])
            best['budget']=budget;models[track]=best
            legacy=json.loads((H/'legacy/selection'/track/'metrics.json').read_text())['overall']['macro_f1']
            deploy[track]=dict(source='new' if best['full_selection_macro_f1']>legacy else 'legacy',new_selection=best['full_selection_macro_f1'],legacy_selection=legacy)
            print('TRACK_CHOICE',track,deploy[track],flush=True)
    primary=max(deploy,key=lambda name:max(deploy[name]['new_selection'],deploy[name]['legacy_selection']))
    dump(H/'frozen.json',dict(models=models,deployment=deploy,candidates=candidates,primary_track=primary,confirmation_accessed=False,criterion='53-class Macro-F1 on full novel-pattern selection; legacy fallback retained',source_sha256={f:sha(H/f) for f in ['features.py','core.py','context_model.py','final_evaluate.py','categorical.py','gated_fusion.py','natural_confirmation_manifest.json','events_ready.json']},cohort_rule=json.loads((H/'data/ready.json').read_text()),natural_confirmation=json.loads((H/'natural_confirmation_manifest.json').read_text())))
    print('FROZEN_READY',sha(H/'frozen.json'),flush=True)
def evaluate(split):
    frozen=json.loads((H/'frozen.json').read_text());d=load(split)
    for f,h in frozen['source_sha256'].items():assert sha(H/f)==h
    for name,r in frozen['models'].items():
        out=H/'evaluation'/split/name
        if (out/'metrics.json').exists():continue
        assert sha(H/r['bias_file'])==r['bias_sha256'] and sha(H/'assets'/f'{r["cnn"]}_{r["arm"]}.pt')==r['cnn_sha256']
        if r['tree_weight']:assert sha(model_path(r))==r['model_sha256']
        z=logits(split,r);b=json.loads((H/r['bias_file']).read_text());g=np.searchsorted(b['length_boundaries'],(d['X'][:,1]!=0).sum(1));pred=(z+np.array(b['bias'])[g]).argmax(1)
        result=export(out,d['y'],pred,d['month'],dict(frozen_sha256=sha(H/'frozen.json'),raw_macro_f1=metric(d['y'],z.argmax(1))['macro_f1']));print('FINAL',split,name,100*result['overall']['macro_f1'],flush=True);del z;gc.collect()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['select','confirmation','natural_confirmation','reference']);a=p.parse_args();setup(2)
    if a.phase=='select':
        if not (H/'events_experiments.tar.gz').exists():
            import subprocess,sys
            subprocess.run([sys.executable,'-u',str(H/'remote_events.py')],cwd=H,check=True)
        start=time.monotonic()
        while not (H/'candidate_review_ready.json').exists():
            if time.monotonic()-start>7200:raise TimeoutError('Candidate comparison has not been reviewed; confirmation remains unopened')
            time.sleep(15)
        select()
    else:evaluate(a.phase)
