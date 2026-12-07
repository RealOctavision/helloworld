"""Frozen checkpoint diagnostics. CPU inference only; no optimizer or fitting.
Training-set scores diagnose fit, never claimed as generalization performance.
Perturbations are artificial OOD sensitivity checks, not channel-ablation retraining.
"""
from pathlib import Path
import csv,json,sys,time
import numpy as np
import torch
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];OLD=ROOT/'experiments/2026-10-30_midterm_restart'
sys.path.insert(0,str(OLD))
from data import load_config,read_split,digest
from models import make_model
from training import load_checkpoint
SAME=ROOT/'experiments/2026-10-31_same_month_evaluation'
COHORTS={'google_included20':SAME/'google_included20','non_google13':SAME/'non_google13','google_only20':SAME}
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def csvout(p,rr):
    with p.open('w',newline='',encoding='utf-8-sig')as f:
        w=csv.DictWriter(f,list(rr[0]));w.writeheader();w.writerows(rr)
def predict(model,x,kind):
    bs=1 if kind=='M2' else 256
    with torch.inference_mode():
        return np.concatenate([model(torch.tensor(x[i:i+bs],dtype=torch.float32)).log_softmax(1).numpy()for i in range(0,len(x),bs)])
def transform(x,name):
    z=x.copy();m=z[:,1]!=0
    if name=='size_round32':z[:,2]=np.clip(np.rint(z[:,2]/32)*32,1,1500)*m
    elif name=='ipt_zero':z[:,0]=0
    elif name=='first10':z[:,:,10:]=0
    elif name=='shuffle_after_first':
        rng=np.random.default_rng(20261101)
        for i in range(len(z)):
            n=int(m[i].sum());order=np.r_[0,rng.permutation(np.arange(1,n)),np.arange(n,30)]
            z[i]=z[i][:,order]
    else:raise ValueError(name)
    return z
def main():
    torch.set_num_threads(1);torch.set_num_interop_threads(1);started=time.perf_counter();cfg=load_config()
    trainrows=[];sens=[];curves=[];arch={};parity=[];checkpoints={}
    for cohort,folder in COHORTS.items():
        p=json.loads((folder/'protocol.json').read_text());v=json.loads((ROOT/p['training_verification']).read_text());cs=p['classes'];C=len(cs)
        jan=dict(np.load(folder/'january_holdout.npz'));rng=np.random.default_rng(20261101)
        selected=np.concatenate([rng.permutation(np.flatnonzero(jan['y']==i))[:100]for i in range(C)])
        x=jan['X'][selected];y=jan['y'][selected]
        dump(HERE/f'{cohort}_probe_selection.json',dict(seed=20261101,source=str((folder/'january_holdout.npz').relative_to(ROOT)),source_sha256=digest(folder/'january_holdout.npz'),source_ids=jan['id'][selected].astype(int).tolist(),rule='100/class fixed random sample, same input for every perturbation; seed201 model'))
        for seed in range(201,206):
            train=read_split(cohort,f'main_seed{seed}',200)
            for kind in ['M2','M3','M5']:
                r=next(r for r in v['records']if(r['model'],r['seed'])==(kind,seed));cp=ROOT/r['checkpoint'];assert digest(cp)==r['checkpoint_sha256']
                checkpoints[str(cp.relative_to(ROOT))]=r['checkpoint_sha256']
                model=make_model(kind,C,seed,cfg,load_pretrained=False);load_checkpoint(cp,model);model.eval()
                if kind not in arch:
                    arch[kind]=dict(parameters=sum(t.numel()for t in model.parameters()),repr=str(model),convolutions=[dict(name=n,kernel=list(m.kernel_size),stride=list(m.stride),dilation=list(m.dilation),in_channels=m.in_channels,out_channels=m.out_channels)for n,m in model.named_modules()if isinstance(m,torch.nn.Conv1d)])
                logp=predict(model,train['X'],kind);pred=logp.argmax(1)
                for i,s in enumerate(cs):
                    m=train['y']==i;trainrows.append(dict(cohort=cohort,model=kind,seed=seed,service=s,n=int(m.sum()),recall=float((pred[m]==i).mean()),gt_ce=float(-logp[m,i].mean())))
                met=json.loads((ROOT/r['metrics_path']).read_text());hist=met['history']
                curves.append(dict(cohort=cohort,model=kind,seed=seed,selected_epoch=met['selected_epoch'],train_loss_epoch1=hist[0]['train_loss'],train_loss_epoch40=hist[39]['train_loss'],train_loss_epoch50=hist[-1]['train_loss'],val_f1_best=met['validation']['macro_f1'],val_f1_last=hist[-1]['validation']['macro_f1']))
                if seed==201 and kind in ['M2','M5']:
                    base=predict(model,x,kind);old=np.load(folder/'predictions'/r['run']/'predictions.npz');expected=old['predicted_label'][selected]
                    assert np.array_equal(base.argmax(1),expected)
                    error=float(np.max(np.abs(base[np.arange(len(y)),y]-old['true_log_probability'][selected])))
                    assert error<.001;parity.append(dict(cohort=cohort,model=kind,n=len(y),all_labels_equal=True,max_logp_error=error))
                    for name in ['size_round32','ipt_zero','first10','shuffle_after_first']:
                        lp=predict(model,transform(x,name),kind);pr=lp.argmax(1)
                        for i,s in enumerate(cs):
                            m=y==i;sens.append(dict(cohort=cohort,model=kind,service=s,perturbation=name,n=int(m.sum()),baseline_recall=float((expected[m]==i).mean()),changed_recall=float((pr[m]==i).mean()),flip_fraction=float((pr[m]!=expected[m]).mean()),true_logp_change=float((lp[m,i]-base[m,i]).mean())))
                del model
            print(json.dumps(dict(stage='frozen_model_probes',cohort=cohort,seed=seed,seconds=round(time.perf_counter()-started,1))),flush=True)
    csvout(HERE/'training_fit.csv',trainrows);csvout(HERE/'input_sensitivity.csv',sens);csvout(HERE/'learning_curve_diagnostics.csv',curves)
    dump(HERE/'architecture.json',arch)
    dump(HERE/'model_probe_status.json',dict(completed=True,fit_calls=0,device='cpu',threads=1,training_set_evaluations=45,perturbed_seed201_models=6,
        perturbation_sample_per_class=100,parity=parity,checkpoints=checkpoints,elapsed_seconds=time.perf_counter()-started,
        limitation='All perturbations may produce unnatural inputs. Performance change measures frozen-model sensitivity, not causal feature value or benefits from retraining. Train-set accuracy is resubstitution, not held-out.'))
    print(json.dumps(dict(done=True,seconds=time.perf_counter()-started)),flush=True)
if __name__=='__main__':main()
