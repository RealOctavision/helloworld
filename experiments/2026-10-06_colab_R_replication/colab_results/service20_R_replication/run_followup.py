"""Bounded CUDA follow-up. Training/selection never reads March outcomes."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import csv
import fcntl
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time
import traceback
import zipfile

import numpy as np
import torch
from models import digest
from study_model import CompactClassifier
from trainer import train_stage, load_split, predict, metrics, write_json, utc, log

HERE = Path(__file__).resolve().parent


def archive():
    out = HERE.parent/'service20_R_replication_results.zip'
    temp = out.with_suffix('.tmp')
    with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(HERE.rglob('*')):
            if p.is_file() and '__pycache__' not in p.parts and p.suffix not in ['.tmp','.lock'] and 'smoke_results' not in p.parts:
                z.write(p,'service20_R_replication/'+str(p.relative_to(HERE)))
    temp.replace(out)


def status(state, records, current=None, **extra):
    write_json(HERE/'status.json',dict(status=state,completed=len(records),planned=22,current=current,
        updated_utc=utc(),pid=os.getpid(),**extra))


def table(path, rows):
    write_json(path.with_suffix('.json'),rows)
    if rows:
        with path.with_suffix('.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def dev_rows(records):
    return [dict(name=r['name'],cohort=r['config']['cohort'],packets=r['config']['packets'],
        seed=r['config']['seed'],arm=r['config']['arm'],alpha=r['config'].get('kd_alpha',.5 if r['config']['arm'] in ['R','D'] else 0.),
        macro_f1=100*r['validation']['macro_f1'],accuracy=100*r['validation']['accuracy'],
        best_epoch=r['best_epoch'],seconds=r['training_seconds']) for r in records]


def evaluate(manifest, records, device, deadline):
    entries = {name:dict(folder=HERE/'prior'/name,metrics=json.loads((HERE/'prior'/name/'metrics.json').read_text())) for name in manifest['prior']}
    entries.update({r['name']:dict(folder=HERE/'results'/r['name'],metrics=r) for r in records})
    frozen = {name:dict(checkpoint_sha256=digest(e['folder']/'best.pt'),metrics_sha256=digest(e['folder']/'metrics.json')) for name,e in entries.items()}
    # Alpha selection is committed before any March data are loaded.
    selected={}
    for co in ['reference6','google20']:
        choices=[e['metrics'] for e in entries.values() if e['metrics']['config']['cohort']==co and e['metrics']['config']['packets']==30 and e['metrics']['config']['seed']==55 and e['metrics']['config']['arm'] in ['C','D']]
        best=max(choices,key=lambda r:(r['validation']['macro_f1'],-r['validation']['cross_entropy'],-r['config'].get('kd_alpha',.5 if r['config']['arm']=='D' else 0.)))
        selected[co]=dict(name=best['name'],alpha=best['config'].get('kd_alpha',.5 if best['config']['arm']=='D' else 0.),validation_macro_f1=best['validation']['macro_f1'])
    selection=dict(models=frozen,selected_alpha=selected,criterion='February macro-F1, then lower CE, then lower alpha')
    fp=HERE/'frozen_selection.json'
    if fp.exists():assert json.loads(fp.read_text())==selection,'Frozen selection changed'
    else:write_json(fp,selection)
    wanted=set(manifest['prior']) | {r['name'] for r in records if r['config']['phase']=='replication'}
    wanted |= {s['name'] for s in selected.values()}
    wanted |= {r['name'] for r in records if r['config']['cohort']=='reference6' and r['config']['kd_alpha'] in [0.,.5]}
    rows=[];reports=[];cache={}
    for name in sorted(wanted):
        e=entries[name];r=e['metrics'];cfg=r['config'];key=(cfg['cohort'],cfg['packets'])
        if key not in cache:cache[key]=load_split(HERE/'data'/f'{key[0]}_p{key[1]}_march.npz')
        test=cache[key];model=CompactClassifier(len(cfg['classes']))
        model.load_state_dict(torch.load(e['folder']/'best.pt',map_location='cpu',weights_only=True));model.to(device)
        scores=predict(model,test['x'],device,deadline=deadline);m=metrics(test['y'],scores,cfg['classes'])
        out=HERE/'temporal'/name;out.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(out/'predictions.npz',logits=scores.numpy(),y=test['y'],id=test['id'],date=test['date'])
        report=dict(name=name,config=cfg,metrics=m,checkpoint_sha256=frozen[name]['checkpoint_sha256'],
            frozen_sha256=digest(fp),test_sha256=test['source_sha256'],predictions_sha256=digest(out/'predictions.npz'))
        write_json(out/'metrics.json',report);reports.append(report)
        rows.append(dict(name=name,cohort=cfg['cohort'],packets=cfg['packets'],seed=cfg['seed'],arm=cfg['arm'],
            alpha=cfg.get('kd_alpha',.5 if cfg['arm'] in ['R','D'] else 0.),macro_f1=100*m['macro_f1'],accuracy=100*m['accuracy']))
        model.cpu();del model
    table(HERE/'temporal_results',rows)
    paired=[]
    for co in ['diverse20','google20']:
        for pk in [5,30]:
            differences=[]
            for seed in [55,56,57]:
                vals={r['arm']:r['macro_f1'] for r in rows if r['cohort']==co and r['packets']==pk and r['seed']==seed and r['arm'] in ['R','S']}
                assert set(vals)=={'R','S'}
                differences.append(vals['R']-vals['S'])
            paired.append(dict(cohort=co,packets=pk,contrast='R-S',seeds=[55,56,57],by_seed_pp=differences,mean_pp=statistics.mean(differences),sd_pp=statistics.stdev(differences)))
    write_json(HERE/'paired_temporal.json',dict(contrasts=paired,selected_alpha=selected,
        limitation='Retrospective March evaluation; alpha selected on February, seed55 only for weight probe'))


def main():
    p=argparse.ArgumentParser();p.add_argument('--smoke',action='store_true');args=p.parse_args()
    lock=(HERE/'campaign.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    manifest=json.loads((HERE/'manifest.json').read_text())
    for rel,h in manifest['files'].items():assert digest(HERE/rel)==h,rel
    device=torch.device('cpu' if args.smoke else 'cuda')
    if not args.smoke:
        assert torch.cuda.is_available() and 'T4' in torch.cuda.get_device_name(), 'T4 required'
        if (HERE/'status.json').exists() and json.loads((HERE/'status.json').read_text())['status']=='complete':
            log('already_complete');return
    torch.set_num_threads(2);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.use_deterministic_algorithms(True)
    if not args.smoke:
        write_json(HERE/'environment.json',dict(started_utc=utc(),python=sys.version,torch=str(torch.__version__),numpy=np.__version__,device=str(device),gpu=torch.cuda.get_device_name(),cuda=torch.version.cuda))
    started=time.time(); deadline=started+manifest['max_training_minutes']*60-90
    records=[]
    jobs=manifest['jobs'] if not args.smoke else [manifest['jobs'][0],manifest['jobs'][1],*manifest['jobs'][16:20]]
    for job in jobs:
        g=manifest['groups'][job['group']];classes=manifest['cohorts'][g['cohort']]['classes'];n=len(classes)
        unique=load_split(HERE/'data'/f"{job['group']}_train.npz");val=load_split(HERE/'data'/f"{job['group']}_validation.npz")
        idx=np.concatenate([np.tile(np.flatnonzero(unique['y']==i),8) for i in range(n)])
        assert np.all(np.bincount(unique['y'])==200) and len(idx)==n*1600
        if args.smoke:idx=np.tile(np.concatenate([np.flatnonzero(unique['y']==i)[:2] for i in range(n)]),12)[:128]
        y=unique['y'][idx];manual=unique['manual'][idx]
        tr=dict(x=unique['x'][idx],y=y,labels=torch.from_numpy(y),id=np.arange(len(idx)),source_id=unique['id'][idx],
            date=unique['date'][idx],manual=manual,manual_tensor=torch.from_numpy(manual),
            source_sha256=hashlib.sha256(json.dumps(dict(split=unique['source_sha256'],idx=idx.tolist())).encode()).hexdigest())
        targets=None
        if job['alpha']:
            target_path=HERE/'data'/f"{job['group']}_targets.npz"
            with np.load(target_path) as t:
                assert np.array_equal(t['id'],unique['id'])
                targets=dict(logits=torch.from_numpy(t['logits'].copy())[idx],sha256=digest(target_path))
        cfg=dict(name=job['name'],cohort=g['cohort'],packets=g['packets'],seed=g['seed'],arm=job['arm'],phase=job['phase'],
            role='student',classes=classes,epochs=2 if args.smoke else 50,batch=64,lr=.001,weight_decay=.0001,mode='standard',
            warmup_epochs=.5 if args.smoke else 1,patience=0,initialization=job['mode'],kd_alpha=job['alpha'],tau=2.,
            training_occurrences=len(idx),planned_updates=(len(idx)//64)*(2 if args.smoke else 50),unique_ground_truth_rows=n*200,
            manifest_sha256=digest(HERE/'manifest.json'),teacher_binding=g['teacher'] if targets else None)
        torch.manual_seed(g['seed']);model=CompactClassifier(n)
        model.load_state_dict(torch.load(HERE/g['initial'],map_location='cpu',weights_only=True))
        folder=HERE/('smoke_results' if args.smoke else 'results')/job['name']
        if not args.smoke:status('training',records,current=job['name'],started_unix=started,deadline_unix=deadline)
        try:r=train_stage(folder,model,tr,val,cfg,device,deadline,targets=targets)
        except TimeoutError:r=dict(status='deadline')
        if r['status']!='complete':
            if not args.smoke:status('deadline',records,current=job['name']);archive()
            return
        assert r['epochs_run']==cfg['epochs']
        assert json.loads((folder/'history.json').read_text())[-1]['optimizer_steps']==cfg['planned_updates']
        records.append(r)
        if not args.smoke:table(HERE/'development_results',dev_rows(records));archive()
        del model
    if args.smoke:
        write_json(HERE/'smoke_status.json',dict(status='complete',fits=len(records)));return
    status('evaluating',records)
    evaluate(manifest,records,device,started+manifest['max_training_minutes']*60)
    status('complete',records,elapsed_seconds=time.time()-started)
    archive();log('campaign_complete',new_fits=len(records),prior_fits=len(manifest['prior']))


if __name__=='__main__':
    try:main()
    except BlockingIOError:
        print('Another follow-up process holds the lock; no duplicate launch.',flush=True)
    except Exception as e:
        write_json(HERE/'failure.json',dict(error=repr(e),traceback=traceback.format_exc(),utc=utc()))
        if not ('--smoke' in sys.argv):
            previous=json.loads((HERE/'status.json').read_text()) if (HERE/'status.json').exists() else {}
            previous.update(status='failed',error=repr(e),updated_utc=utc())
            write_json(HERE/'status.json',previous)
            archive()
        raise
