"""Run 16 fixed student fits, then freeze and report paired development contrasts."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import csv
import hashlib
import json
from pathlib import Path
import platform
import sys
import traceback
import zipfile

import numpy as np
import torch
from models import digest, parameter_digest
from study_model import CompactClassifier, objective
from trainer import train_stage, load_split, write_json, utc, log

HERE = Path(__file__).resolve().parent


def object_sha(v):return hashlib.sha256(json.dumps(v, sort_keys=True).encode()).hexdigest()


def initial_model(mode):
    torch.manual_seed(55)
    model = CompactClassifier(20)
    model.load_state_dict(torch.load(HERE/'initial'/f'{mode}_seed55.pt', map_location='cpu', weights_only=True))
    return model


def training_rows(unique, packets):
    idx = np.concatenate([np.tile(np.flatnonzero(unique['y']==i), 8) for i in range(20)])
    y = unique['y'][idx].copy(); manual = unique['manual'][idx].copy()
    return dict(x=unique['x'][idx], y=y, labels=torch.from_numpy(y), id=np.arange(len(idx)),
        source_id=unique['id'][idx], date=unique['date'][idx], manual=manual,
        manual_tensor=torch.from_numpy(manual), source_sha256=object_sha(dict(split=unique['source_sha256'],
        indices=idx.tolist(), labels=y.tolist(), packets=packets))), idx


def archive():
    path=HERE.parent/'service20_R_results.zip'; temporary=path.with_suffix('.tmp')
    with zipfile.ZipFile(temporary,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(HERE.rglob('*')):
            if p.is_file() and '__pycache__' not in p.parts and p.suffix not in ['.tmp']:
                z.write(p, 'service20_R_pilot/'+str(p.relative_to(HERE)))
    temporary.replace(path)


def report(records, complete=False):
    rows=[dict(name=r['name'], cohort=r['config']['cohort'], packets=r['config']['packets'],
        arm=r['config']['arm'], macro_f1=100*r['validation']['macro_f1'],
        accuracy=100*r['validation']['accuracy'], epoch=r['best_epoch'], seconds=r['training_seconds']) for r in records]
    write_json(HERE/'results.json', rows)
    if rows:
        with (HERE/'results.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    contrasts=[]
    for cohort in ['diverse20','google20']:
        for packets in [5,30]:
            values={r['arm']:r['macro_f1'] for r in rows if r['cohort']==cohort and r['packets']==packets}
            if set(values)=={'R','S','D','C'}:
                contrasts.append(dict(cohort=cohort,packets=packets,R_minus_S=values['R']-values['S'],
                    D_minus_C=values['D']-values['C'],C_minus_S=values['C']-values['S'],D_minus_R=values['D']-values['R']))
    write_json(HERE/'paired_development.json',dict(complete=complete,seed=55,contrasts=contrasts,
        interpretation='February development data, one seed; replicate and use frozen temporal evaluation before performance conclusions.'))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--smoke',action='store_true');args=parser.parse_args()
    manifest=json.loads((HERE/'manifest.json').read_text())
    for f,h in manifest['files'].items():
        assert digest(HERE/f)==h, 'Input/code changed: '+f
    device=torch.device('cpu' if args.smoke else 'cuda')
    if not args.smoke:assert torch.cuda.is_available(), 'CUDA required; no silent CPU fallback'
    torch.set_num_threads(2);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.use_deterministic_algorithms(True)
    env=dict(python=sys.version,torch=str(torch.__version__),numpy=np.__version__,platform=platform.platform(),
        device=str(device),gpu=torch.cuda.get_device_name() if device.type=='cuda' else None,
        cudnn=torch.backends.cudnn.version(),cuda=torch.version.cuda,started_utc=utc())
    write_json(HERE/('smoke_environment.json' if args.smoke else 'environment.json'), env)
    z=torch.randn(12,20,requires_grad=True);y=torch.arange(12)%20;t=torch.randn(12,20);m=torch.arange(12)<3
    assert torch.equal(objective(z,y,t,m,'R'),objective(z,y,t,m,'D'))
    a=initial_model('random');b=initial_model('public')
    for k,v in a.state_dict().items():
        if k not in ['size_embedding.weight','ipt_embedding.weight']:assert torch.equal(v,b.state_dict()[k])
    records=[]
    groups=list(manifest['groups'].items())
    if args.smoke:groups=groups[:1]
    for key,g in groups:
        unique=load_split(HERE/'data'/f'{key}_train.npz');val=load_split(HERE/'data'/f'{key}_validation.npz')
        tr,idx=training_rows(unique,g['packets'])
        assert len(tr['y'])==32000 and np.all(np.bincount(unique['y'])==200)
        target_path=HERE/'data'/f'{key}_targets.npz'
        with np.load(target_path,allow_pickle=False) as t:
            assert np.array_equal(t['id'],unique['id'])
            targets=dict(logits=torch.from_numpy(t['logits'].copy())[idx],sha256=digest(target_path))
        if args.smoke:
            selected=np.arange(128)
            tr={k:(v[selected] if isinstance(v,(np.ndarray,torch.Tensor)) else v) for k,v in tr.items()}
            tr['source_sha256']=object_sha(dict(base=tr['source_sha256'],smoke=True))
            targets['logits']=targets['logits'][selected]
        initial={}
        for arm in manifest['arms']:
            mode='random' if arm in ['R','S'] else 'public'
            name=key+'_'+arm;folder=HERE/('smoke_results' if args.smoke else 'results')/name
            cfg=dict(name=name,cohort=g['cohort'],packets=g['packets'],seed=55,arm=arm,role='student',
                classes=manifest['cohorts'][g['cohort']]['classes'],epochs=2 if args.smoke else 50,batch=64,
                lr=.001,weight_decay=.0001,mode='standard',warmup_epochs=.5 if args.smoke else 1,
                patience=0,initialization=mode,unique_ground_truth_rows=4000,unique_extra_inputs=3200,
                training_occurrences=len(tr['y']),planned_updates=(len(tr['y'])//64)*(2 if args.smoke else 50),
                manifest_sha256=digest(HERE/'manifest.json'),teacher_binding=g['teacher'] if arm in ['R','D'] else None)
            model=initial_model(mode);h=parameter_digest(model)
            initial.setdefault(mode,h);assert initial[mode]==h
            write_json(HERE/('smoke_status.json' if args.smoke else 'status.json'),dict(status='training',
                current=name,completed=len(records),planned=4 if args.smoke else 16,updated_utc=utc()))
            r=train_stage(folder,model,tr,val,cfg,device,float('inf'),targets=targets if arm in ['R','D'] else None)
            assert r['status']=='complete' and r['epochs_run']==cfg['epochs']
            hist=json.loads((folder/'history.json').read_text());assert hist[-1]['optimizer_steps']==cfg['planned_updates']
            records.append(r)
            if not args.smoke:report(records);archive()
            del model
        log('paired_group_complete',group=key,completed=len(records))
    if not args.smoke:
        write_json(HERE/'frozen_selection.json',{r['name']:r['artifacts']['best.pt'] for r in records})
        report(records,complete=True)
    write_json(HERE/('smoke_status.json' if args.smoke else 'status.json'),dict(status='complete',
        completed=len(records),planned=4 if args.smoke else 16,updated_utc=utc()))
    if not args.smoke:archive()
    log('pilot_complete',fits=len(records),smoke=args.smoke)


if __name__=='__main__':
    try:main()
    except Exception as e:
        write_json(HERE/'failure.json',dict(error=repr(e),traceback=traceback.format_exc(),utc=utc()))
        raise
