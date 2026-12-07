"""One frozen public or adapted teacher448D / C1 head on the same100k known rows."""
import argparse
import json
from pathlib import Path
import time
import warnings
import numpy as np
import torch
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import runner
import teacher_lab
import generalization_lab as g
from student_lab import parameter_digest
from run_frozen_rejector import features, read_npz
from run_one_second_input import crop
from run_monthly_open_set import input_keys
from run_teacher_outlier_exposure import MONTH_HASHES
from run_deadline_teacher_ensemble import evaluate_scores, ANCHORS, NAME, VALIDATION_SHA

READ = lambda p: json.loads(Path(p).read_text())
TRAIN_SHA = '04a5bab5394eda1ec3e19476fb9f0d178ccab870d2c22666df359b2aa5241033'
NEGATIVE_SHA = '34afcb804469b51fff4a37eb0ccc7db31cea218873b6ad4eb3223e89aca74e37'


def folded(params):
    weight = params['coef'] / params['scale']
    return weight, params['intercept'] - weight @ params['mean']


def fit_head(x, y):
    x = np.asarray(x, dtype=np.float64)
    assert np.isfinite(x).all() and np.array_equal(np.unique(y), np.arange(20))
    scaler = StandardScaler().fit(x)
    head = LogisticRegression(C=1., solver='lbfgs', max_iter=2000, random_state=20261018)
    with warnings.catch_warnings(), threadpool_limits(limits=2):
        warnings.simplefilter('error', ConvergenceWarning)
        head.fit(scaler.transform(x), y)
    assert np.array_equal(head.classes_, np.arange(20)) and head.n_iter_.max() < 2000
    params = dict(mean=scaler.mean_, scale=scaler.scale_, coef=head.coef_, intercept=head.intercept_)
    w, b = folded(params)
    np.testing.assert_allclose(x[:256] @ w.T + b, head.decision_function(scaler.transform(x[:256])), atol=1e-10, rtol=1e-10)
    return params, int(head.n_iter_.max())


def main(root, teacher_features=False, pooled=False):
    root = root.resolve(); work = root/'scaled_size_mixture/seed42/mix25'
    assert not (teacher_features and pooled), 'Only public pooled features are in this fixed control'
    representation = 'teacher' if teacher_features else ('public_pooled' if pooled else 'public')
    out = root/('deadline_frozen_'+representation); out.mkdir(exist_ok=False)
    train_path, val_path = work/'train_seed42.npz', work/'validation.npz'
    public = root/'expanded/30pktTCNET_256_CESNET_QUIC22_Week46_Domains.pth'
    negative_path = root/'rejector_data/january_rejector_train.npz'
    for p, sha in [(train_path, TRAIN_SHA), (val_path, VALIDATION_SHA), (public, teacher_lab.PUBLIC_SHA256), (negative_path, NEGATIVE_SHA)]:
        assert runner.legacy.digest(p) == sha, p
    manifest = READ(work/'data_manifest.json'); names = READ(root/'evaluation/open_set_manifest.json')
    assert manifest['classes'] == names['classes'] and len(manifest['classes']) == 20
    assert manifest['artifacts']['train_seed42.npz'] == TRAIN_SHA
    runner.legacy.CLASSES = manifest['classes']; runner.legacy.CHECKPOINT = public
    baseline = READ(root/'deadline_teacher_adaptation/summary.json'); assert baseline['status'] == 'stage_complete'
    refs = {r['month']:r for r in baseline['rows'] if r['label'] == NAME and r['input_mode'] == '1000ms'}
    assert set(refs) == set(MONTH_HASHES)
    for month, ref in refs.items():
        assert ref['checkpoint_sha256'] == ANCHORS[42] and ref['data_sha256'] == MONTH_HASHES[month]
        assert runner.legacy.digest(root/f'evaluation/open_set_{month}.npz') == MONTH_HASHES[month]
        assert runner.legacy.digest(root/f'deadline_teacher_adaptation/{NAME}/1000ms/{month}/predictions.npz') == ref['predictions_sha256']
    config = teacher_lab.settings(dict(model='M2', name='Frozen_'+representation+'_C1_1000ms', seed=42, budget=5000, tap='pooled' if pooled else 'refined', drop=None, freeze='head'))
    plan = dict(config=config, classes=manifest['classes'], head=dict(C=1.,solver='lbfgs',max_iter=2000,seed=20261018,scaler='train-only StandardScaler'),
        train_sha256=TRAIN_SHA, validation_sha256=VALIDATION_SHA, public_sha256=teacher_lab.PUBLIC_SHA256,
        evaluation_sha256=MONTH_HASHES, teacher_checkpoint_sha256=ANCHORS[42], new_head_fits=1, neural_backbone_fits=0,
        representation=representation, feature_checkpoint_sha256=ANCHORS[42] if teacher_features else teacher_lab.PUBLIC_SHA256,
        protocol='Same January100000 known rows and SIZE-mixture as deadline teacher. Inclusive raw1000ms crop, unchanged official clipping, frozen '+representation+' '+config['tap']+'448D features. One C1 multinomial head; no negative head training, sweep or model selection. February4000 only for temperature/MSP10th-quantile calibration. Export scaler folded into linear head.',
        limitations=['Adaptive baseline on already observed cohorts; not a new independent test.', 'CE/logistic objective differs from OE teacher. Whole-pipeline comparison cannot isolate encoder freezing.', 'Matched-retention thresholds use evaluation labels for diagnosis only, not deployment.', 'Exact negative-input exclusion is shared with teacher for comparability; new head uses no negatives.'],
        source_sha256={Path(p).name:runner.legacy.digest(p) for p in [__file__,runner.__file__,runner.legacy.__file__,teacher_lab.__file__,g.__file__,
            __import__('run_one_second_input').__file__, __import__('run_scaled_size_mixture').__file__, __import__('run_frozen_rejector').__file__,
            __import__('run_deadline_teacher_ensemble').__file__, __import__('analyze_matched_coverage').__file__, __import__('run_monthly_open_set').__file__]},
        versions=dict(torch=torch.__version__,numpy=np.__version__,sklearn=sklearn.__version__))
    runner.atomic_json(out/'plan.json',plan); runner.atomic_json(out/'config.json',config)
    runner.atomic_json(out/'data_manifest.json',dict(classes=manifest['classes'],source_train_sha256=TRAIN_SHA,source_validation_sha256=VALIDATION_SHA))
    assert torch.cuda.is_available() and 'A100' in torch.cuda.get_device_name(0)
    torch.set_num_threads(2); torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
    train, val = read_npz(train_path), read_npz(val_path)
    assert np.array_equal(np.bincount(train['y']),[5000]*20) and len(val['y']) == 4000
    assert np.char.startswith(train['date'],'202501').all() and np.char.startswith(val['date'],'202502').all()
    assert len(np.unique(train['id'])) == 100000 and not np.intersect1d(train['id'],val['id']).size
    train['X'], changed_train = crop(train['X']); val['X'], changed_val = crop(val['X'])
    assert changed_train.sum() == 17777 and changed_val.sum() == 732
    if teacher_features:
        model, source_config, source_record = g.load_run(work,work/'runs/seed42_n5000'/NAME,'cuda')
        assert source_record['checkpoint_sha256'] == ANCHORS[42] and source_config['tap'] == 'refined' and source_config['drop'] is None
    else:
        model = teacher_lab.make_model(config,pretrained=True).cuda().eval()
    model.requires_grad_(False)
    initial = parameter_digest(model)
    encoder_state = {k:v.detach().clone() for k,v in model.state_dict().items() if not k.startswith('backbone.classifier.')}
    runner.atomic_json(out/'progress.json',dict(status='running',step='extract_train'))
    start = time.monotonic(); tx,_ = features(model,train['X'],config); extraction_seconds=time.monotonic()-start
    assert tx.shape == (100000,448)
    print('FROZEN_CLASSIFIER_FEATURES',json.dumps(dict(rows=len(tx),seconds=extraction_seconds)),flush=True)
    runner.atomic_json(out/'progress.json',dict(status='running',step='fit_head'))
    start = time.monotonic(); params, iterations = fit_head(tx,train['y']); fit_seconds=time.monotonic()-start
    del tx
    np.savez_compressed(out/'head.npz',**params); params=read_npz(out/'head.npz')
    assert parameter_digest(model) == initial
    w,b = folded(params)
    with torch.no_grad():
        model.backbone.classifier.weight.copy_(torch.from_numpy(w).to('cuda',torch.float32))
        model.backbone.classifier.bias.copy_(torch.from_numpy(b).to('cuda',torch.float32))
    vx,_ = features(model,val['X'],config)
    reference = ((vx.astype(np.float64)-params['mean'])/params['scale']) @ params['coef'].T + params['intercept']
    logits = g.scores(model,val['X'],config,'cuda')
    np.testing.assert_allclose(logits.numpy(),reference,rtol=2e-5,atol=1e-4)
    assert np.array_equal(logits.argmax(1).numpy(),reference.argmax(1))
    assert all(torch.equal(v,model.state_dict()[k]) for k,v in encoder_state.items())
    torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()},out/'best.pt')
    model.load_state_dict(torch.load(out/'best.pt',map_location='cpu',weights_only=True),strict=True)
    reloaded = g.scores(model,val['X'],config,'cuda')
    np.testing.assert_array_equal(reloaded.numpy(),logits.numpy())
    temperature, diagnostics = g.temperature_fit(logits,val['y']); conf=g.confidence(logits,temperature)
    threshold=float(np.quantile(conf,.1,method='lower'))
    calibration=dict(**diagnostics,temperature=temperature,rejection_threshold=threshold,known_retention=float((conf>=threshold).mean()))
    record=dict(status='complete',config=config,checkpoint_sha256=runner.legacy.digest(out/'best.pt'),val=runner.metrics(val['y'],logits.argmax(1).numpy()),
        iterations=iterations,fit_seconds=fit_seconds,feature_extraction_seconds=extraction_seconds,parameters=sum(p.numel() for p in model.parameters()),
        frozen_encoder_unchanged=True,export_validation_max_logit_error=float(np.abs(logits.numpy()-reference).max()),export_prediction_disagreements=0)
    runner.atomic_json(out/'metrics.json',record)
    np.savez_compressed(out/'validation_predictions.npz',id=val['id'],y=val['y'],logits=logits.numpy(),pred=logits.argmax(1).numpy(),confidence=conf)
    print('FROZEN_CLASSIFIER_FIT',json.dumps(dict(iterations=iterations,seconds=fit_seconds,validation_f1=record['val']['macro_f1'],calibration=calibration)),flush=True)
    negatives=read_npz(negative_path); negative_keys=input_keys(crop(negatives['X'][negatives['y']<0])[0])
    rows=[]
    for month,sha in MONTH_HASHES.items():
        runner.atomic_json(out/'progress.json',dict(status='running',step='evaluate',month=month,completed=len(rows)))
        data=read_npz(root/f'evaluation/open_set_{month}.npz'); data['X']=crop(data['X'])[0]
        assert len(data['id']) == len(np.unique(data['id'])) == 200000 and (data['y']>=0).sum() == 100000
        assert np.char.startswith(data['date'],month).all()
        assert all(not np.intersect1d(data['id'],d['id']).size for d in [train,val,negatives])
        masks=dict(all=np.ones(len(data['id']),bool),without_exact_negative_training_inputs=~np.isin(input_keys(data['X']),negative_keys))
        previous=read_npz(root/f'deadline_teacher_adaptation/{NAME}/1000ms/{month}/predictions.npz')
        assert all(np.array_equal(previous[k],data[k]) for k in ['id','y'])
        baseline_groups=evaluate_scores(data,previous['pred'],previous['confidence'],refs[month]['calibration']['rejection_threshold'],names['app_names'],masks)
        for group in masks:
            assert baseline_groups[group]['metrics']['natural']['macro_f1'] == refs[month]['groups'][group]['metrics']['natural']['macro_f1']
        torch.cuda.synchronize(); start=time.monotonic(); logits=g.scores(model,data['X'],config,'cuda'); torch.cuda.synchronize()
        seconds=time.monotonic()-start; pred=logits.argmax(1).numpy(); conf=g.confidence(logits,temperature)
        directory=out/month; directory.mkdir()
        np.savez_compressed(directory/'predictions.npz',id=data['id'],y=data['y'],pred=pred,confidence=conf,logits=logits.numpy())
        row=dict(month=month,data_sha256=sha,groups=evaluate_scores(data,pred,conf,threshold,names['app_names'],masks),teacher_groups=baseline_groups,
            forward_seconds=seconds,predictions_sha256=runner.legacy.digest(directory/'predictions.npz'))
        runner.atomic_json(directory/'metrics.json',row); rows.append(row)
        runner.atomic_json(out/'summary.json',dict(status='running',plan=plan,record=record,calibration=calibration,rows=rows))
        a=row['groups']['all']; prior=row['teacher_groups']['all']
        print('FROZEN_CLASSIFIER_MONTH',json.dumps(dict(month=month,f1=a['metrics']['natural']['macro_f1'],teacher_f1=prior['metrics']['natural']['macro_f1'],
            named_far90=a['matched'][2]['named_false_accept'],teacher_named_far90=prior['matched'][2]['named_false_accept'],operating=a['operating'])),flush=True)
    assert all(torch.equal(v,model.state_dict()[k]) for k,v in encoder_state.items())
    runner.atomic_json(out/'summary.json',dict(status='stage_complete',plan=plan,record=record,calibration=calibration,rows=rows,new_head_fits=1,neural_backbone_fits=0,
        artifacts={p.name:runner.legacy.digest(p) for p in [out/'best.pt',out/'head.npz',out/'validation_predictions.npz']}))
    runner.atomic_json(out/'progress.json',dict(status='stage_complete',completed=len(rows)))
    print('DEADLINE_FROZEN_CLASSIFIER_COMPLETE',len(rows),flush=True)


def self_check():
    rng=np.random.default_rng(42); x=rng.normal(size=(128,448)); x[:,-1]=3
    scaler=StandardScaler().fit(x)
    params=dict(mean=scaler.mean_,scale=scaler.scale_,coef=rng.normal(size=(20,448)),intercept=rng.normal(size=20))
    w,b=folded(params); expected=scaler.transform(x)@params['coef'].T+params['intercept']
    np.testing.assert_allclose(x@w.T+b,expected,atol=1e-12)
    layer=torch.nn.Linear(448,20)
    with torch.no_grad():layer.weight.copy_(torch.from_numpy(w));layer.bias.copy_(torch.from_numpy(b)); actual=layer(torch.from_numpy(x).float()).numpy()
    np.testing.assert_allclose(actual,expected,atol=4e-5,rtol=2e-5)
    assert np.array_equal(actual.argmax(1),expected.argmax(1))
    print('PASS:20class scaler folding, constant feature and FP32 export')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path);parser.add_argument('--teacher-features',action='store_true');parser.add_argument('--pooled',action='store_true');parser.add_argument('--self-check',action='store_true');args=parser.parse_args()
    if args.self_check:self_check()
    elif args.root:main(args.root,args.teacher_features,args.pooled)
    else:parser.error('--root required')
