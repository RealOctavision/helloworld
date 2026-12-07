"""Cached, post-hoc attribution and Google diagnostics; no parent model changes."""
import csv
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
OUT=HERE/'controls_google';OUT.mkdir(exist_ok=True)
GOOGLE=HERE/'google_specialist'
sys.path.insert(0,str(GOOGLE))
from core import calibration,metric,setup
from fit_bias import fit

def read(p):return json.loads(Path(p).read_text())
def save(p,v):
    Path(p).parent.mkdir(parents=True,exist_ok=True)
    Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write_csv(p,rows):
    with Path(p).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def cm_of(y,p,n=53):return np.bincount(np.asarray(y,dtype='i8')*n+p,minlength=n*n).reshape(n,n)
def details(cm,labels):
    tp=np.diag(cm);support=cm.sum(1);pred=cm.sum(0)
    divide=lambda a,b:np.divide(a,b,out=np.zeros_like(a,dtype='f8'),where=b>0)
    pr=divide(tp,pred);re=divide(tp,support);f=divide(2*tp,support+pred)
    return dict(macro_f1_pct=float(f[labels].mean()*100),accuracy_pct=float(tp.sum()/cm.sum()*100),
                precision=pr,recall=re,f1=f,support=support)
def bias_rows(config,lengths):
    b=np.asarray(config['calibration']['bias'] if 'calibration' in config else config['bias'])
    return b[np.searchsorted(config['length_boundaries'],lengths,side='left')] if b.ndim==2 else b
def corrected(z,b,lengths):return z+bias_rows(b,lengths)

def controls():
    test={r['run']:r for r in csv.DictReader((HERE/'final_results/all_test_models.csv').open())}
    select={r['run']:r for r in csv.DictReader((HERE/'full_selection_overview.csv').open())}
    pairs=[
        ('MLP readout,2k','base','mlp','test','same data/budget; withIPT chosen checkpoints9000 vs12000'),
        ('Position readout,2k','base','position','test','same data/budget; adds capacity and position features'),
        ('Hard vs matched random,2k','random','hard','test','same class/month counts and budget; selected training rows intentionally differ'),
        ('LR1e-4 to5e-4,10k','medium10k','public_frozenbn_lr5_medium10k','selection','same data/init/order/budget; noIPT selected18000 vs24000'),
        ('BN frozen to adaptive,10k','public_frozenbn_lr5_medium10k','public_trainbn_medium10k','selection','same data/init/order/LR/budget'),
        ('Scratch to public init,30k','scratchcnn_medium30k','public_trainbn_medium30k','test','same data/order/LR/BN/48000 selected updates; initialization changes'),
        ('Linear to MLP,30k','public_trainbn_medium30k','public_trainbn_mlp_medium30k','test','same data/order/LR/BN/public init/48000 selected updates; head capacity changes'),
        ('Data10k to30k,linear','public_trainbn_medium10k','public_trainbn_medium30k','selection','CONFOUNDED: data477626 to1307507 AND updates24000 to48000'),
        ('Diversity vs matched random,10k','scratchcnn_divrandom10k','scratchcnn_diverse10k','selection','same class/month counts and budget; different selected input patterns')]
    rows=[]
    for label,a,b,split,note in pairs:
        for arm in ['no_ipt','with_ipt']:
            aa=f'{a}_{arm}_s815';bb=f'{b}_{arm}_s815';src=test if split=='test' else select
            key='test_macro_f1_pct' if split=='test' else 'macro_f1_pct'
            x,y=float(src[aa][key]),float(src[bb][key]);pa=read(HERE/'runs'/aa/'protocol.json');pb=read(HERE/'runs'/bb/'protocol.json')
            matched=[k for k in ['train_indices_sha256','steps','batch','seed','device','lr','initial_state_sha256','parameters'] if pa.get(k)==pb.get(k)]
            rows.append(dict(comparison=label,arm=arm,split=split,before_run=aa,after_run=bb,
                before_f1_pct=x,after_f1_pct=y,delta_pp=y-x,before_rows=pa['train_rows'],after_rows=pb['train_rows'],
                before_steps=pa['steps'],after_steps=pb['steps'],matched_fields=';'.join(matched),interpretation=note))
    for arm,ens in [('no_ipt','mlp30_graph_no_s815'),('with_ipt','mlp30_graph_mixed_with_s815')]:
        n=f'public_trainbn_mlp_medium30k_{arm}_s815';x=float(test[n]['test_macro_f1_pct']);y=float(test[ens]['test_macro_f1_pct'])
        rows.append(dict(comparison='Add Graph ensemble',arm=arm,split='test',before_run=n,after_run=ens,
            before_f1_pct=x,after_f1_pct=y,delta_pp=y-x,before_rows=1307507,after_rows=1307507,
            before_steps=48000,after_steps='48000+24000',matched_fields='test split;CNN checkpoint',
            interpretation='Extra model,parameters and training/inference compute; not a same-budget architecture comparison'))
    ten=np.load(HERE/'medium/train_cap10000.npy');thirty=np.load(HERE/'medium/train_cap30000.npy')
    assert np.isin(ten,thirty).all()
    write_csv(OUT/'controlled_comparisons.csv',rows)
    save(OUT/'control_notes.json',dict(graph_rows_subset_of_cnn30k=True,
        pure_data_effect='Not identified: all major data expansion runs also increased total optimizer updates.',
        calibration='Each model follows the same calibration/selection procedure; fitted biases can differ. Scores are whole selected pipelines.',
        seed='Main comparisons use one training seed. No multi-seed causal or statistical universality claim.'))

def diagnostics():
    setup(2)
    fr=read(HERE/'frozen_selection.json');recs={r['run']:r for r in fr['candidates']}
    gp=read(GOOGLE/'PROTOCOL.json');ids=np.array(gp['original_class_ids']);classes=read(HERE/'data/manifest.json')['classes']
    ix=np.load(HERE/'data/test_indices.npy');y=np.load(HERE/'data/y.npy',mmap_mode='r')[ix]
    months=np.load(HERE/'data/month.npy',mmap_mode='r')[ix]
    lengths=(np.load(HERE/'data/X.npy',mmap_mode='r')[ix,1]!=0).sum(1)
    isg=np.isin(y,ids);map25=np.full(53,-1);map25[ids]=np.arange(25)
    mainnames=[f'{stem}_{arm}_s815' for stem in ['base','scratchcnn_medium30k','public_trainbn_medium30k','public_trainbn_mlp_medium30k'] for arm in ['no_ipt','with_ipt']]
    mainnames+=list(fr['primary'].values())
    summary=[];services=[];confusions=[];decision=[];verification=[]
    for name in mainnames:
        folder=HERE/'full_test'/name;record=recs[name];pred=np.load(folder/'predictions.npy')
        z=np.load(folder/'logits.npy',mmap_mode='r');bias=read(record['bias_file']);raw=z.argmax(1)
        prior=np.array(read(HERE/'data/manifest.json')['counts']['train']['support'] if name.startswith('base_') else read(HERE/'medium/manifest.json')['train_support'],dtype='f8');prior/=prior.sum()
        priorpred=(z+np.log(prior)+np.log(53)).argmax(1)
        for tag,p in [('raw',raw),('prior_alpha1',priorpred),('selected',pred)]:
            decision.append(dict(run=name,decision=tag,macro_f1_pct=details(cm_of(y,p),np.arange(53))['macro_f1_pct']))
        restricted=np.empty(len(y),dtype='i2')
        for start in range(0,len(y),32768):
            stop=min(len(y),start+32768);scores=corrected(np.asarray(z[start:stop]),bias,lengths[start:stop])
            assert np.array_equal(scores.argmax(1),pred[start:stop])
            restricted[start:stop]=ids[scores[:,ids].argmax(1)]
        verification.append(dict(run=name,all_rows_reconstructed_prediction_match=True,rows=len(y)))
        for mode,mask,pp in [('full53_google_classes',np.ones(len(y),bool),pred),
                             ('google_rows_unrestricted53',isg,pred),('oracle_google25',isg,restricted)]:
            for subset,mm in [('all',mask),*[(str(m),mask&(months==m)) for m in np.unique(months)]]:
                cm=cm_of(y[mm],pp[mm]);r=details(cm,ids)
                row=dict(run=name,mode=mode,subset=subset,rows=int(mm.sum()),classes=25,macro_f1_pct=r['macro_f1_pct'],
                    accuracy_pct=r['accuracy_pct'] if mode!='full53_google_classes' else '',
                    google_service24_macro_f1_pct=float(r['f1'][ids[:-1]].mean()*100),
                    google_to_non_google_rows=int(cm[np.ix_(ids,np.setdiff1d(np.arange(53),ids))].sum()))
                summary.append(row)
                for c in ids:
                    services.append(dict(run=name,mode=mode,subset=subset,service=classes[c],support=int(r['support'][c]),
                        precision_pct=float(r['precision'][c]*100),recall_pct=float(r['recall'][c]*100),f1_pct=float(r['f1'][c]*100)))
                if subset=='all' and mode!='full53_google_classes':
                    err=cm.copy();np.fill_diagonal(err,0)
                    for c in ids:
                        for other in np.argsort(-err[c],kind='stable')[:3]:
                            if err[c,other]:confusions.append(dict(run=name,mode=mode,service=classes[c],predicted_service=classes[other],rows=int(err[c,other]),share_of_service_errors_pct=100*int(err[c,other])/int(err[c].sum())))
        pg=np.isin(pred,ids);tp=int((isg&pg).sum());fp=int((~isg&pg).sum());fn=int((isg&~pg).sum())
        verification[-1]['google_membership']=dict(precision_pct=100*tp/(tp+fp),recall_pct=100*tp/(tp+fn),f1_pct=200*tp/(2*tp+fp+fn),false_positive_rows=fp,false_negative_rows=fn)
        # Validate the new subset metric against sklearn on actual held-out predictions.
        from sklearn.metrics import f1_score
        expected=f1_score(y[isg],restricted[isg],labels=ids,average='macro',zero_division=0)*100
        actual=next(r['macro_f1_pct'] for r in summary if r['run']==name and r['mode']=='oracle_google25' and r['subset']=='all')
        assert abs(expected-actual)<1e-10
        print('GOOGLE_CACHED',name,round(actual,4),flush=True)
    write_csv(OUT/'google_existing_summary.csv',summary);write_csv(OUT/'google_existing_services.csv',services)
    write_csv(OUT/'google_existing_confusions.csv',confusions);write_csv(OUT/'decision_rule_controls.csv',decision)
    save(OUT/'diagnostic_verification.json',dict(source_freeze_sha256=sha(HERE/'frozen_selection.json'),classes=gp['classes'],
        test_rows=len(y),google_test_rows=int(isg.sum()),records=verification,interpretation='Requested post-hoc subgroup diagnostic; oracle Google membership is not a router.'))

def adapted_baselines():
    """Give frozen53 CNNs the same Google-only decision fitting as specialists."""
    setup(2);gp=read(GOOGLE/'PROTOCOL.json');ids=np.array(gp['original_class_ids'])
    oy=np.load(HERE/'data/y.npy',mmap_mode='r');x=np.load(HERE/'data/X.npy',mmap_mode='r')
    month=np.load(HERE/'data/month.npy',mmap_mode='r')
    mapping=np.full(53,-1,dtype='i8');mapping[ids]=np.arange(25)
    prior=np.array(read(GOOGLE/'medium/manifest.json')['train_support'],dtype='f8');prior/=prior.sum()
    fr={r['run']:r for r in read(HERE/'frozen_selection.json')['candidates']};summaries=[];service_rows=[]
    for arm in ['no_ipt','with_ipt']:
        name=f'public_trainbn_mlp_medium30k_{arm}_s815';out=GOOGLE/'comparison_baselines'/name
        out.mkdir(parents=True,exist_ok=True);assert not (out/'frozen_bias.json').exists()
        data={}
        for split in ['calibration','selection']:
            ix=np.load(HERE/'data'/f'{split}_indices.npy');keep=mapping[oy[ix]]>=0;ixg=ix[keep]
            logits=np.load(HERE/f'full_{split}'/name/'logits.npy',mmap_mode='r')[keep][:,ids]
            data[split]=(ixg,logits,mapping[oy[ixg]])
        ci,cal,cy=data['calibration'];vi,val,vy=data['selection']
        priorfit=calibration(cal,cy,prior,np.full(25,1/25));start=np.array(priorfit['bias'])
        fitted,trace=fit(cal,cy,start)
        parentbias=read(fr[name]['bias_file']);old=np.asarray(parentbias['bias'])
        old_candidate=corrected(np.load(HERE/'full_selection'/name/'logits.npy',mmap_mode='r')[np.isin(oy[np.load(HERE/'data/selection_indices.npy')],ids)],parentbias,(x[vi,1]!=0).sum(1))[:,ids]
        # Same probe/full prior and class/length families; original53 decision is an additional fallback.
        probe_mask=np.isin(ci,np.load(GOOGLE/'data/calibration_probe.npy'))
        probe_prior=np.array(calibration(cal[probe_mask],cy[probe_mask],prior,np.full(25,1/25))['bias'])
        candidates=[]
        for tag,b in [('raw',np.zeros(25)),('probe_prior',probe_prior),('full_prior',start),*[(f'full_class_{s}',start+s*(fitted-start)) for s in [.25,.5,.75,1.]]]:
            candidates.append(dict(name=tag,bias=b.tolist(),macro_f1=metric(vy,(val+b).argmax(1))['macro_f1']))
        best=max(candidates,key=lambda r:r['macro_f1']);base=np.array(best['bias']);bounds=[8,16,29]
        cg=np.searchsorted(bounds,(x[ci,1]!=0).sum(1),side='left');vg=np.searchsorted(bounds,(x[vi,1]!=0).sum(1),side='left')
        bs=np.tile(base,(4,1));cp=(cal+base).argmax(1);length_trace=[]
        for group in range(4):
            keep=cg==group;fixed=cm_of(cy[~keep],cp[~keep],25)
            bs[group],tr=fit(cal[keep],cy[keep],base,fixed_cm=fixed);cp[keep]=(cal[keep]+bs[group]).argmax(1)
            length_trace.append(tr)
        choices=[]
        for shrink in [0.,.25,.5,.75,1.]:
            b=base[None]+shrink*(bs-base[None]);choices.append(dict(name=f'length_{shrink}',bias=b.tolist(),length_boundaries=bounds,
                macro_f1=metric(vy,(val+b[vg]).argmax(1))['macro_f1']))
        original=dict(name='original53_frozen_bias',bias=old[...,ids].tolist(),macro_f1=metric(vy,old_candidate.argmax(1))['macro_f1'])
        if old.ndim==2:original['length_boundaries']=parentbias['length_boundaries']
        choices.append(original);chosen=max(choices,key=lambda r:r['macro_f1'])
        save(out/'calibration_selection.json',dict(prior_fit=priorfit,class_candidates=candidates,class_trace=trace,length_trace=length_trace,choices=choices,selected=chosen))
        frozen=dict(**chosen,created_utc=datetime.now(timezone.utc).isoformat(),checkpoint_sha256=fr[name]['checkpoint_sha256'],
            original_class_ids=ids.tolist(),fitted_on='Google-only calibration',chosen_on='Google-only selection',test_tuning=False,
            interpretation='Same frozen53-class CNN, no gradient updates; original decision included as selection-only fallback')
        save(out/'frozen_bias.json',frozen)
        ti=np.load(HERE/'data/test_indices.npy');mask=mapping[oy[ti]]>=0;tg=ti[mask];ty=mapping[oy[tg]]
        z=np.load(HERE/'full_test'/name/'logits.npy',mmap_mode='r')[mask][:,ids]
        pred=corrected(z,frozen,(x[tg,1]!=0).sum(1)).argmax(1);np.save(out/'test_predictions.npy',pred.astype('i2'))
        metrics={}
        for subset,keep in [('all',np.ones(len(tg),bool)),*[(str(m),month[tg]==m) for m in np.unique(month[tg])]]:
            r=metric(ty[keep],pred[keep]);metrics[subset]=r
            summaries.append(dict(run=name,mode='google_recalibrated53',subset=subset,rows=int(keep.sum()),macro_f1_pct=100*r['macro_f1'],accuracy_pct=100*r['accuracy']))
            for j,service in enumerate(gp['classes']):service_rows.append(dict(run=name,mode='google_recalibrated53',subset=subset,service=service,support=r['support'][j],precision_pct=100*r['precision'][j],recall_pct=100*r['recall'][j],f1_pct=100*r['f1'][j]))
        save(out/'test_metrics.json',metrics)
        print('GOOGLE_RECALIBRATED',name,100*metrics['all']['macro_f1'],chosen['name'],flush=True)
    write_csv(OUT/'google_recalibrated_summary.csv',summaries);write_csv(OUT/'google_recalibrated_services.csv',service_rows)

if __name__=='__main__':
    action=sys.argv[1] if len(sys.argv)>1 else 'diagnostics'
    if action=='diagnostics':controls();diagnostics()
    elif action=='recalibrate':adapted_baselines()
    else:raise ValueError(action)
