"""Fixed five-class linear probes on public UCDAVIS19 author partitions."""
import argparse
import json
from pathlib import Path
import warnings
import numpy as np
from scipy.special import softmax
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


def probabilities(x, params):
    with threadpool_limits(limits=2):
        return softmax(((np.asarray(x, dtype=np.float64)-params['mean'])/params['scale']) @ params['coef'].T+params['intercept'], axis=1)


def fit_head(x, y):
    x=np.asarray(x,dtype=np.float64)
    assert np.isfinite(x).all() and set(np.unique(y))==set(range(5))
    scaler=StandardScaler().fit(x)
    model=LogisticRegression(C=1.,solver='lbfgs',max_iter=2000,random_state=20261015)
    with warnings.catch_warnings(),threadpool_limits(limits=2):
        warnings.simplefilter('error',ConvergenceWarning)
        model.fit(scaler.transform(x),y)
    assert np.array_equal(model.classes_,np.arange(5)) and model.n_iter_.max()<2000
    params=dict(mean=scaler.mean_,scale=scaler.scale_,coef=model.coef_,intercept=model.intercept_)
    np.testing.assert_allclose(probabilities(x[:32],params),model.predict_proba(scaler.transform(x[:32])),rtol=1e-10,atol=1e-12)
    return params,int(model.n_iter_.max())


def metrics(y, pred):
    if len(y)==0:return dict(rows=0)
    return dict(rows=len(y),accuracy=float(accuracy_score(y,pred)),macro_f1=float(f1_score(y,pred,labels=range(5),average='macro',zero_division=0)),
        recall=recall_score(y,pred,labels=range(5),average=None,zero_division=0).tolist(),support=np.bincount(y,minlength=5).tolist(),
        confusion=confusion_matrix(y,pred,labels=range(5)).tolist())


def main(root):
    import torch
    import sklearn
    import runner
    import teacher_lab
    import generalization_lab as g
    import student_lab as s
    import student_selective_encoding as selective
    from run_frozen_rejector import features,read_npz
    root=root.resolve();data_root=root/'ucdavis19';out=root/'ucdavis19_probe'
    read=lambda p:json.loads(p.read_text())
    audit=read(data_root/'audit.json');assert audit['status']=='stage_complete' and audit['valid_flows']==6672
    assert runner.legacy.digest(data_root/'inputs.npz')==audit['inputs_sha256']=='428e3e3d7154b344c76797c65ef6ac90041aef91df16af8c0664e41f6809f6ba'
    refs=read(root/'cross_period_quic22/references.json')
    for name,sha in refs['source_sha256'].items():assert runner.legacy.digest(root/'code'/name)==sha,name
    selected=[next(r for r in refs['models'] if r['label']==label) for label in ['teacher_1000ms','clean_frozen','clean_trainable']]
    public=root/'expanded/30pktTCNET_256_CESNET_QUIC22_Week46_Domains.pth'
    assert runner.legacy.digest(public)==teacher_lab.PUBLIC_SHA256
    data=read_npz(data_root/'inputs.npz');train=data['partition']=='pretraining';test=~train
    assert train.sum()==6439 and test.sum()==233 and len(set(data['id']))==6672
    assert torch.cuda.is_available() and 'A100' in torch.cuda.get_device_name(0)
    out.mkdir(exist_ok=False)
    plan=dict(classes=audit['classes'],input_sha256=audit['inputs_sha256'],models=selected,public_checkpoint_sha256=teacher_lab.PUBLIC_SHA256,
        representations=['raw_linear','public_refined','teacher_1000ms','clean_frozen','clean_trainable'],inputs=['X_prefix','X_1s'],new_linear_fits=10,
        fit=dict(rows=6439,partition='pretraining',C=1.,solver='lbfgs',max_iter=2000,class_weight=None,seed=20261015,scaler='train only StandardScaler'),
        protocol='All6439 author pretraining flows train a new five-class linear head. No validation tuning, neural updates, old20-class predictions, or test-based selection. Human83 and script150 evaluation only. Two inputs use the same training flow IDs. X_1s is not recropped.',
        novelty='Report full original partitions and rows whose clipped PPI is not byte-identical to any training input; no test rows removed from canonical scores.',
        limitations=audit['limitations']+['Supervised target-domain transfer, not zero-shot generalization. Public pretraining benchmark exposure not excluded.',
            'Old20-class neural checkpoints selected before this dataset. Public refined448D features are a control, not a reproduction of the published pooled-feature protocol.',
            'Human83 is small, capture/session independence unknown. These partitions become observed after this probe; subsequent experiments are exploratory.'],
        sources={name:runner.legacy.digest(root/'code'/name) for name in ['run_ucdavis19_probe.py','audit_ucdavis19.py','teacher_lab.py',Path(runner.legacy.__file__).name]},
        versions=dict(torch=torch.__version__,sklearn=sklearn.__version__,numpy=np.__version__))
    runner.atomic_json(out/'plan.json',plan)
    torch.set_num_threads(2);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
    novel={};clipped={}
    for mode in plan['inputs']:
        clipped[mode]=runner.clip(data[mode]);hashes=runner.split_hashes(clipped[mode]);novel[mode]=~np.isin(hashes,hashes[train])
    rows=[]
    with selective.enabled():
        for label in plan['representations']:
            model=None
            if label=='public_refined':
                runner.legacy.CLASSES=[str(i) for i in range(20)];runner.legacy.CHECKPOINT=public
                config=dict(model='M2',seed=42,tap='refined',drop=None)
                model=teacher_lab.make_model(config,pretrained=True).to('cuda').eval()
            elif label!='raw_linear':
                ref=next(r for r in selected if r['label']==label);run=Path(ref['run_dir'])
                model,config,record=g.load_run(run.parents[2],run,'cuda')
                assert record['checkpoint_sha256']==ref['checkpoint_sha256']
            if model is not None:model.requires_grad_(False);before=s.parameter_digest(model)
            for mode in plan['inputs']:
                runner.atomic_json(out/'progress.json',dict(status='running',representation=label,input=mode,completed=len(rows)))
                x=clipped[mode].reshape(len(train),-1) if model is None else features(model,data[mode],config)[0]
                params,iterations=fit_head(x[train],data['y'][train])
                directory=out/(label+'_'+mode);directory.mkdir()
                np.savez_compressed(directory/'head.npz',**params)
                probs=probabilities(x[test],read_npz(directory/'head.npz'));pred=probs.argmax(1)
                np.savez_compressed(directory/'predictions.npz',id=data['id'][test],y=data['y'][test],partition=data['partition'][test],probability=probs,pred=pred,novel_input=novel[mode][test])
                groups={}
                for partition in ['Retraining(human-triggered)','Retraining(script-triggered)']:
                    mask=data['partition'][test]==partition
                    groups[partition]={name:metrics(data['y'][test][m],pred[m]) for name,m in [('all',mask),('novel_input',mask&novel[mode][test]),('seen_input',mask&~novel[mode][test])]}
                row=dict(representation=label,input=mode,dimensions=x.shape[1],iterations=iterations,groups=groups,artifacts={p.name:runner.legacy.digest(p) for p in directory.glob('*.npz')})
                runner.atomic_json(directory/'metrics.json',row);rows.append(row)
                runner.atomic_json(out/'summary.json',dict(status='running',plan=plan,rows=rows))
                print('UCDAVIS_PROBE_RESULT',json.dumps(row),flush=True)
                del x
            if model is not None:assert s.parameter_digest(model)==before
            del model;torch.cuda.empty_cache()
    assert runner.legacy.digest(public)==teacher_lab.PUBLIC_SHA256
    for ref in selected:assert runner.legacy.digest(Path(ref['run_dir'])/'best.pt')==ref['checkpoint_sha256']
    runner.atomic_json(out/'summary.json',dict(status='stage_complete',plan=plan,rows=rows))
    runner.atomic_json(out/'progress.json',dict(status='stage_complete',completed=len(rows)))
    print('UCDAVIS_PROBE_COMPLETE',len(rows),flush=True)


def self_check():
    import tempfile
    rng=np.random.default_rng(3);y=np.repeat(np.arange(5),40);x=np.eye(5)[y]*10+rng.normal(size=(200,5));x=np.c_[x,np.ones(200)]
    params,_=fit_head(x,y)
    with tempfile.TemporaryDirectory() as folder:
        path=Path(folder)/'head.npz';np.savez_compressed(path,**params)
        with np.load(path,allow_pickle=False) as a:restored=dict(a)
    p=probabilities(x,restored);assert np.array_equal(p.argmax(1),y) and metrics(y,p.argmax(1))['macro_f1']==1
    np.testing.assert_allclose(p.sum(1),1);assert metrics(y[:0],y[:0])=={'rows':0}
    print('PASS: five-class fit/export/reload, constant features, probability normalization and empty subgroup')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path);parser.add_argument('--self-check',action='store_true');args=parser.parse_args()
    if args.self_check:self_check()
    elif args.root:main(args.root)
    else:parser.error('--root required')
