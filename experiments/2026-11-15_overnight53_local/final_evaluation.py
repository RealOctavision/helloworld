"""Execute the frozen evaluation and export artifacts; never changes selection."""
import argparse,csv,subprocess,sys,tempfile,zipfile
from evaluate import *


def call(script,*args):
    print('FINAL_STAGE',script,*args,flush=True)
    subprocess.run([sys.executable,str(HERE/script),*map(str,args)],check=True)


def verify_bundle(fr):
    bundle=HERE/'model_bundle';manifest=json.loads((bundle/'bundle.json').read_text())
    ix=np.load(DATA/'selection_indices.npy');pos=np.random.default_rng(20261115).choice(len(ix),2048,replace=False)
    x=np.load(DATA/'X.npy',mmap_mode='r');records=[]
    with tempfile.TemporaryDirectory(prefix='capstone-bundle-') as tmp:
        tmp=Path(tmp);np.save(tmp/'input.npy',np.array(x[ix[pos]]))
        for track,model in manifest['models'].items():
            rec=next(r for r in fr['candidates'] if r['run']==model['run'])
            folder=HERE/'full_selection'/model['run']
            if rec['decision']=='length':folder=folder/'length_results'
            expected=np.load(folder/'predictions.npy')[pos]
            output=tmp/f'{track}.csv'
            subprocess.run([sys.executable,str(bundle/'predict.py'),str(tmp/'input.npy'),
                '--track',track,'--output',str(output),'--threads','2'],cwd=bundle,check=True)
            with output.open() as f:rows=list(csv.DictReader(f))
            pred=np.array([int(r['class_id']) for r in rows]);assert np.array_equal(expected,pred),track
            assert all(r['service']==manifest['classes'][int(r['class_id'])] for r in rows)
            records.append(dict(track=track,run=model['run'],rows=len(pos),matching_predictions=True,
                checkpoint_sha256=model['checkpoint_sha256'],bias_sha256=model['bias_sha256']))
    dump(HERE/'bundle_verification.json',dict(records=records,source='2048 random full-selection rows, seed20261115',
        fresh_process=True,method='Standalone exported predict.py in bundle working directory; expected labels from frozen matching selection decision. No test-driven edits or network access.'))


def verify_metrics(fr):
    from sklearn.metrics import f1_score,precision_recall_fscore_support
    ix=np.load(DATA/'test_indices.npy');y=np.array(np.load(DATA/'y.npy',mmap_mode='r')[ix]);records=[]
    for n in fr['primary'].values():
        folder=HERE/'full_test'/n;pred=np.load(folder/'predictions.npy')
        r=json.loads((folder/'metrics.json').read_text())['overall']
        f=f1_score(y,pred,labels=np.arange(53),average='macro',zero_division=0)
        pr,re,ff,support=precision_recall_fscore_support(y,pred,labels=np.arange(53),zero_division=0)
        assert abs(f-r['macro_f1'])<1e-12
        for key,value in [('precision',pr),('recall',re),('f1',ff),('support',support)]:
            assert np.allclose(value,r[key],atol=1e-12,rtol=0)
        records.append(dict(run=n,rows=len(y),sklearn_macro_f1=float(f),all53_service_metrics_match=True))
    dump(HERE/'final_metric_verification.json',dict(records=records,definition='sklearn fixed labels0..52, macro average, zero_division0; natural unweighted test rows'))


def calibration_ablations(fr):
    d=load_arrays();ix=np.load(DATA/'test_indices.npy');y=np.array(d['y'][ix]);months=np.array(d['month'][ix])
    classes=json.loads((DATA/'manifest.json').read_text())['classes'];rows=[]
    for item in fr['calibration_ablations']:
        prior=Path(item['prior_file']);assert sha(prior)==item['prior_sha256']
        folder=HERE/'full_test'/item['run'];z=np.load(folder/'logits.npy',mmap_mode='r')
        preds={'raw_argmax':z.argmax(1),'training_prior':corrected_predictions(z,json.loads(prior.read_text()),d['X'],ix),
            'selected_decision':np.load(folder/'predictions.npy')}
        for variant,pred in preds.items():
            out=HERE/'calibration_ablation_test'/item['run']/variant;out.mkdir(parents=True,exist_ok=True)
            r=export(out,y,pred,months,classes)
            rows.append(dict(run=item['run'],variant=variant,macro_f1_pct=100*r['macro_f1'],accuracy_pct=100*r['accuracy']))
    dump(HERE/'calibration_ablation_test/summary.json',dict(rows=rows,freeze_sha256=sha(HERE/'frozen_selection.json'),
        method='Prespecified fixed-checkpoint raw/prior/selected-decision comparison. No fitting or selection on test.'))


def main():
    p=argparse.ArgumentParser();p.add_argument('--device',default='mps');p.add_argument('--threads',default='1');a=p.parse_args()
    freeze=HERE/'frozen_selection.json';fr=json.loads(freeze.read_text())
    for r in fr['candidates']:
        out=HERE/'full_test'/r['run']
        if (out/'evaluation.json').exists():
            ev=json.loads((out/'evaluation.json').read_text())
            assert ev['checkpoint_sha256']==r['checkpoint_sha256'] and ev['bias_sha256']==r['bias_sha256']
        else:call('evaluate.py',r['run_path'],'--split','test','--bias-file',r['bias_file'],'--freeze',freeze,'--device',a.device,'--threads',a.threads)
    if not (HERE/'final_metric_verification.json').exists():verify_metrics(fr)
    if not (HERE/'calibration_ablation_test/summary.json').exists():calibration_ablations(fr)
    for suite in ['base','measurement']:
        for name in fr['primary'].values():
            suffix='' if suite=='base' else '_measurement'
            if not (HERE/f'stress_test{suffix}'/name/'summary.json').exists():
                r=next(r for r in fr['candidates'] if r['run']==name)
                call('stress.py',r['run_path'],'--bias-file',r['bias_file'],'--split','test','--suite',suite,
                    '--freeze',freeze,'--device',a.device,'--threads',a.threads,'--verify-invariant-no-ipt',
                    '--conditions',*fr['stress_conditions'][suite])
    if not (HERE/'final_uncertainty.json').exists():
        selected=list(dict.fromkeys([*fr['primary'].values(),*fr.get('singles',{}).values(),
            *[r['run'] for r in fr['candidates'] if r['run'].startswith('base_')]]))
        call('bootstrap_test.py','--freeze',freeze,'--runs',*selected,'--reference',fr['primary']['no_ipt'])
    if not (HERE/'model_bundle/bundle.json').exists():call('package_models.py','--freeze',freeze)
    if not (HERE/'bundle_verification.json').exists():verify_bundle(fr)
    for device in ['cpu',a.device]:
        if not (HERE/f'profile_{device}.json').exists():call('profile_frozen.py','--device',device,'--threads','2')
    call('collect.py');call('build_report.py')
    with zipfile.ZipFile(HERE/'model_bundle.zip','w',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for f in sorted((HERE/'model_bundle').rglob('*')):
            if f.is_file() and '__pycache__' not in f.parts:z.write(f,f.relative_to(HERE))
    dump(HERE/'final_evaluation_complete.json',dict(freeze_sha256=sha(freeze),bundle_zip_sha256=sha(HERE/'model_bundle.zip'),
        report=str(HERE/'RESULTS_KO.md'),test_candidates=len(fr['candidates'])))
    print('FINAL_EVALUATION_COMPLETE',flush=True)


if __name__=='__main__':main()
