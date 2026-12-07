"""Frozen official normalized256D embedding + the existing fixed C1 head recipe."""
import argparse,importlib.metadata,inspect,json,time
from pathlib import Path
import numpy as np
import torch
import sklearn
from cesnet_models.models import model_30pktTCNET_256
import runner
import generalization_lab as g
from student_lab import parameter_digest
from run_frozen_rejector import read_npz
from run_deadline_frozen_public import fit_head,folded,TRAIN_SHA,NEGATIVE_SHA
from run_deadline_teacher_ensemble import evaluate_scores,VALIDATION_SHA
from run_teacher_outlier_exposure import MONTH_HASHES
from run_monthly_open_set import input_keys
from run_one_second_input import crop
from run_quic22_week47 import evaluate_quic22
from teacher_lab import PUBLIC_SHA256

READ=lambda p:json.loads(Path(p).read_text())
COHORTS={**MONTH_HASHES,'QUIC22_Week47':'f4af54208f9ae66f169e33487860e4ba622d4d105360827628b23d8a516cc232'}
CONFIG=dict(name='deadline_frozen_native256',model='Native256Linear',seed=42,drop=None,input_mode='1000ms',embedding_dimensions=256,head_classes=20)


def make_classifier():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        return torch.nn.Sequential(model_30pktTCNET_256(),torch.nn.Linear(256,20)).eval()


def load_public(model,root):
    public=root/'expanded/30pktTCNET_256_CESNET_QUIC22_Week46_Domains.pth';assert runner.legacy.digest(public)==PUBLIC_SHA256
    state=torch.load(public,map_location='cpu',weights_only=True);arc=state.pop('arcface_module.W');assert arc.shape==(3000,256)
    model[0].load_state_dict(state,strict=True)
    old=torch.load(root/'deadline_frozen_public/best.pt',map_location='cpu',weights_only=True)
    old={k.removeprefix('backbone.'):v for k,v in old.items() if k.startswith('backbone.') and not k.startswith('backbone.classifier.')}
    actual=model[0].backbone_model.state_dict();assert actual.keys()==old.keys() and all(torch.equal(actual[k],old[k]) for k in old)
    model.requires_grad_(False)


def export_head(layer,params):
    w,b=folded(params)
    with torch.no_grad():
        layer.weight.copy_(torch.as_tensor(w,dtype=layer.weight.dtype,device=layer.weight.device))
        layer.bias.copy_(torch.as_tensor(b,dtype=layer.bias.dtype,device=layer.bias.device))


def main(root,resume_export=False):
    root=root.resolve();out=root/CONFIG['name'];recovery=None
    if resume_export:
        recovery=READ(out/'export_recovery.json');assert recovery['status']=='verified_exports_after_calibration_record_failure'
        assert not (out/'summary.json').exists() and not (out/'metrics.json').exists()
        for name,sha in recovery['exports_sha256'].items():assert runner.legacy.digest(out/name)==sha
        assert READ(out/'failed_v1_plan.json')['config']==CONFIG
    else:assert not out.exists(),'Inspect any existing attempt before retry'
    refs_path=root/'deadline_frozen_native256_references.json';refs=READ(refs_path);assert refs['status']=='verified_local_reference'
    for name,sha in refs['files'].items():assert runner.legacy.digest(root/name)==sha,name
    work=root/'scaled_size_mixture/seed42/mix25';trainpath=work/'train_seed42.npz';valpath=work/'validation.npz';negpath=root/'rejector_data/january_rejector_train.npz'
    for p,sha in [(trainpath,TRAIN_SHA),(valpath,VALIDATION_SHA),(negpath,NEGATIVE_SHA)]:assert runner.legacy.digest(p)==sha
    names=READ(root/'evaluation/open_set_manifest.json');manifest=READ(work/'data_manifest.json');oldmanifest=READ(root/'cross_period_quic22/cohort_manifest.json')
    assert names['classes']==manifest['classes']==oldmanifest['policy']['classes'];runner.legacy.CLASSES=names['classes']
    assert importlib.metadata.version('cesnet-models')=='0.4.1' and torch.cuda.is_available() and 'A100' in torch.cuda.get_device_name(0)
    torch.set_num_threads(2);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
    model=make_classifier();load_public(model,root);model=model.cuda();initial=parameter_digest(model[0])
    train=read_npz(trainpath);val=read_npz(valpath);negatives=read_npz(negpath)
    assert np.array_equal(np.bincount(train['y']),[5000]*20) and len(val['y'])==4000 and np.char.startswith(train['date'],'202501').all() and np.char.startswith(val['date'],'202502').all()
    assert len(np.unique(train['id']))==100000 and not np.intersect1d(train['id'],val['id']).size
    train['X'],changed_train=crop(train['X']);val['X'],changed_val=crop(val['X']);assert changed_train.sum()==17777 and changed_val.sum()==732
    plan=dict(config=CONFIG,classes=names['classes'],new_linear_head_fits=1,new_neural_backbone_fits=0,new_temperature_fits=1,new_test_forwards=4,
        public_checkpoint_sha256=PUBLIC_SHA256,train_sha256=TRAIN_SHA,validation_sha256=VALIDATION_SHA,cohort_sha256=COHORTS,reference_sha256=runner.legacy.digest(refs_path),
        head=dict(C=1.,solver='lbfgs',max_iter=2000,seed=20261018,scaler='train-only StandardScaler'),
        protocol='Official448Dbackbone -> pretrainedLinear256 -> pretrainedBN -> L2normalize. Allencoderweights/buffers frozen. SameJanuary100k SIZE-mixture andinclusive1sinputasexisting448Dcontrols; fitexistingC1recipe once. February-onlytemperature/MSP10thquantile. No evaluation-based selection. Publicbackbone is tensor-identical toexistingrefined448DC1control before newheadfitting.',
        limitations=['Singlefixedhead onadaptiveobservedCESNETcohorts; notindependentnetwork validation.','Representation changesprojection,normalizationanddimension together, notisolateddimension effect.','No OE negatives forC1head; comparison withOEteacher alsochangesobjective. Outsideclasses can bepretraining-exposed.','NamedFAR90 uses testlabels fordiagnostics; deploymentthreshold remainsFebruary-only.'],
        source_sha256={Path(p).name:runner.legacy.digest(p) for p in [__file__,runner.__file__,g.__file__,__import__('run_deadline_frozen_public').__file__,__import__('run_one_second_input').__file__,__import__('run_quic22_week47').__file__,inspect.getfile(model_30pktTCNET_256),inspect.getfile(type(model[0]))]},
        versions=dict(torch=torch.__version__,numpy=np.__version__,sklearn=sklearn.__version__,cesnet_models=importlib.metadata.version('cesnet-models')))
    if not resume_export:out.mkdir()
    plan.update(recovery=recovery,linear_head_fits_this_process=0 if resume_export else 1)
    runner.atomic_json(out/'plan.json',plan);runner.atomic_json(out/'config.json',CONFIG)
    if resume_export:
        model.load_state_dict(torch.load(out/'best.pt',map_location='cpu',weights_only=True),strict=True)
        assert parameter_digest(model[0])==initial
        params=read_npz(out/'head.npz');w,b=folded(params)
        assert torch.equal(model[1].weight.cpu(),torch.as_tensor(w,dtype=torch.float32)) and torch.equal(model[1].bias.cpu(),torch.as_tensor(b,dtype=torch.float32))
        iterations=fit_seconds=None;feature_seconds=recovery['feature_metadata']['seconds'];norm_error=recovery['feature_metadata']['norm_max_error']
        print('NATIVE256_RESUMED_EXPORTS',json.dumps(recovery['exports_sha256']),flush=True)
    else:
        runner.atomic_json(out/'progress.json',dict(status='running',step='extract_train'))
        start=time.monotonic();tx=g.scores(model[0],train['X'],CONFIG,'cuda').numpy();feature_seconds=time.monotonic()-start
        assert tx.shape==(100000,256);norm_error=float(np.max(np.abs(np.linalg.norm(tx,axis=1)-1)));assert norm_error<2e-6
        print('NATIVE256_FEATURES',json.dumps(dict(shape=list(tx.shape),seconds=feature_seconds,norm_max_error=norm_error)),flush=True)
        runner.atomic_json(out/'progress.json',dict(status='running',step='fit_C1_head'));start=time.monotonic();params,iterations=fit_head(tx,train['y']);fit_seconds=time.monotonic()-start;del tx
        runner.atomic_json(out/'fit_metadata.json',dict(iterations=iterations,fit_seconds=fit_seconds,feature_seconds=feature_seconds,norm_error=norm_error))
        np.savez_compressed(out/'head.npz',**params);params=read_npz(out/'head.npz');export_head(model[1],params)
    vx=g.scores(model[0],val['X'],CONFIG,'cuda').numpy();reference=((vx.astype(np.float64)-params['mean'])/params['scale'])@params['coef'].T+params['intercept']
    logits=g.scores(model,val['X'],CONFIG,'cuda');np.testing.assert_allclose(logits.numpy(),reference,rtol=2e-5,atol=1e-4);assert np.array_equal(logits.argmax(1).numpy(),reference.argmax(1))
    assert parameter_digest(model[0])==initial
    if not resume_export:torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()},out/'best.pt')
    reloaded=make_classifier();reloaded.load_state_dict(torch.load(out/'best.pt',map_location='cpu',weights_only=True),strict=True);reloaded=reloaded.cuda().requires_grad_(False)
    replay=g.scores(reloaded,val['X'],CONFIG,'cuda');assert torch.equal(replay,logits) and parameter_digest(reloaded[0])==initial
    del reloaded;torch.cuda.empty_cache()
    temperature,diagnostics=g.temperature_fit(logits,val['y']);conf=g.confidence(logits,temperature);threshold=float(np.quantile(conf,.1,method='lower'))
    calibration=dict(diagnostics,temperature=temperature,rejection_threshold=threshold,known_retention=float((conf>=threshold).mean()),fit_split='Februaryknown1svalidation only')
    record=dict(status='complete',config=CONFIG,checkpoint_sha256=runner.legacy.digest(out/'best.pt'),val=runner.metrics(val['y'],logits.argmax(1).numpy()),iterations=iterations,fit_seconds=fit_seconds,feature_seconds=feature_seconds,
        parameters=sum(p.numel() for p in model.parameters()),frozen_encoder_parameters=sum(p.numel() for p in model[0].parameters()),encoder_digest=initial,public_backbone_tensor_exact=True,encoder_unchanged=True,train_embedding_norm_max_error=norm_error,export_validation_max_logit_error=float(np.abs(logits.numpy()-reference).max()),export_validation_predictions_exact=True,reloaded_logits_exact=True,
        resumed_export=resume_export,linear_head_fits_this_process=0 if resume_export else 1,fit_metadata_unavailable_after_initial_error=resume_export)
    runner.atomic_json(out/'metrics.json',record);runner.atomic_json(out/'calibration.json',calibration)
    np.savez_compressed(out/'validation_predictions.npz',id=val['id'],y=val['y'],pred=logits.argmax(1).numpy(),confidence=conf,logits=logits.numpy())
    print('NATIVE256_FIT',json.dumps(dict(iterations=iterations,seconds=fit_seconds,val_f1=record['val']['macro_f1'],calibration=calibration)),flush=True)
    negative_keys=input_keys(crop(negatives['X'][negatives['y']<0])[0]);rows=[]
    for cohort,sha in COHORTS.items():
        old=cohort=='QUIC22_Week47';path=root/'cross_period_quic22/cohort_raw.npz' if old else root/f'evaluation/open_set_{cohort}.npz';assert runner.legacy.digest(path)==sha
        data=read_npz(path);assert len(data['id'])==len(np.unique(data['id']))==200000 and (data['y']>=0).sum()==100000
        assert ((data['date']>='20221121')&(data['date']<='20221127')).all() if old else np.char.startswith(data['date'],cohort).all()
        assert all(not np.intersect1d(data['id'],d['id']).size for d in [train,val,negatives]);data['X']=crop(data['X'])[0]
        runner.atomic_json(out/'progress.json',dict(status='running',step='evaluate',cohort=cohort,completed=len(rows)))
        logits=g.scores(model,data['X'],CONFIG,'cuda');assert logits.shape==(200000,20);pred=logits.argmax(1).numpy();conf=g.confidence(logits,temperature)
        if old:groups=evaluate_quic22(data,pred,conf,threshold,oldmanifest['policy']['app_codes'])
        else:groups=evaluate_scores(data,pred,conf,threshold,names['app_names'],dict(all=np.ones(len(pred),bool),without_exact_negative_training_inputs=~np.isin(input_keys(data['X']),negative_keys)))
        path=out/(cohort+'_predictions.npz');np.savez_compressed(path,id=data['id'],y=data['y'],pred=pred,confidence=conf,logits=logits.numpy())
        row=dict(cohort=cohort,data_sha256=sha,groups=groups,predictions_sha256=runner.legacy.digest(path));rows.append(row);runner.atomic_json(out/'summary.json',dict(status='running',plan=plan,record=record,calibration=calibration,rows=rows))
        a=groups['all'];print('NATIVE256_RESULT',json.dumps(dict(cohort=cohort,f1=a['metrics']['natural']['macro_f1'],fixed_named_far=a['breakdown']['named_unknown_apps']['accept_rate'],named_far90=next(x['named_false_accept'] for x in a['matched'] if x['target_known_retention']==.9))),flush=True)
    assert parameter_digest(model[0])==initial and len(rows)==4
    if resume_export:
        for name,sha in recovery['exports_sha256'].items():assert runner.legacy.digest(out/name)==sha
    artifacts={p.name:runner.legacy.digest(p) for p in [out/'best.pt',out/'head.npz',out/'validation_predictions.npz']}
    runner.atomic_json(out/'summary.json',dict(status='stage_complete',plan=plan,record=record,calibration=calibration,rows=rows,artifacts=artifacts));runner.atomic_json(out/'progress.json',dict(status='stage_complete',completed=4))
    print('NATIVE256_COMPLETE',4,flush=True)


def self_check(root):
    torch.set_num_threads(1);model=make_classifier();load_public(model,root);before=parameter_digest(model[0]);raw=np.zeros((3,3,30),np.int32)
    raw[1,1,:2]=[1,-1];raw[1,2,:2]=[100,120];raw[2,1]=np.tile([1,-1],15);raw[2,0,1:]=10;raw[2,2]=np.arange(30)*40+80
    f=g.scores(model[0],raw,CONFIG,'cpu').numpy();assert f.shape==(3,256);np.testing.assert_allclose(np.linalg.norm(f,axis=1),1,rtol=0,atol=2e-6)
    rng=np.random.default_rng(42);params=dict(mean=rng.normal(size=256),scale=np.linspace(.5,2,256),coef=rng.normal(size=(20,256)),intercept=rng.normal(size=20));export_head(model[1],params)
    expected=((f.astype(float)-params['mean'])/params['scale'])@params['coef'].T+params['intercept'];actual=g.scores(model,raw,CONFIG,'cpu').numpy();np.testing.assert_allclose(actual,expected,atol=1e-4,rtol=2e-5);assert np.array_equal(actual.argmax(1),expected.argmax(1))
    reloaded=make_classifier();reloaded.load_state_dict(model.state_dict(),strict=True);assert torch.equal(g.scores(reloaded,raw,CONFIG,'cpu'),torch.from_numpy(actual));assert parameter_digest(model[0])==before
    print('PASS: officialstrictloading, original448backboneequality, padded/short/full256Dnormalizedinputs, FP32foldedhead andstrictreload')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True,type=Path);p.add_argument('--self-check',action='store_true');p.add_argument('--resume-export',action='store_true');a=p.parse_args()
    if a.self_check:self_check(a.root)
    else:main(a.root,a.resume_export)
