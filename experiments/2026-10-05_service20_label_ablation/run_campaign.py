"""Finite local campaign: matched labels, service sets, initializations, and views."""
import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
import traceback

import numpy as np
import torch

# Load our data helpers before the inherited model changes sys.path.
from prepare_data import HERE, ROOT, DATA, digest, write_json
from study_model import CompactClassifier, ServiceTeacher, OLD
from trainer import train_stage, load_split, predict, metrics, utc, log
from models import parameter_digest, CHECKPOINT, OFFICIAL_SOURCE

PROTOCOL = json.loads((HERE/'protocol.json').read_text())
ARMS = PROTOCOL['arms']
DATA_PYTHON = ROOT/'research/2026-09-22_plan_support/data/.venv/bin/python'


def object_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def source_bindings():
    paths = [HERE/f for f in ['protocol.json','study_model.py','trainer.py','prepare_data.py','run_campaign.py']]
    paths += [OLD/'models.py', ROOT/'experiments/2026-10-04_large_teacher/local_MPS/model.py',
              ROOT/'pilot/prepare_data.py', OFFICIAL_SOURCE, CHECKPOINT, DATA/'manifest.json', DATA/'census.json']
    return {str(p.relative_to(ROOT)):digest(p) for p in paths}


def build(cfg):
    torch.manual_seed(cfg['seed'])
    if cfg['role'] == 'teacher':
        return ServiceTeacher(len(cfg['classes']))
    return CompactClassifier(len(cfg['classes']), pretrained=cfg['arm'] not in ['S','L'])


def config(cohort, packets, seed, arm, sources):
    teacher = arm == 'teacher'; n = len(PROTOCOL['cohorts'][cohort]['classes'])
    return dict(name=f'{cohort}_p{packets}_seed{seed}_{arm}', cohort=cohort, packets=packets,
                seed=seed, arm=arm, role='teacher' if teacher else 'student',
                classes=PROTOCOL['cohorts'][cohort]['classes'], epochs=60 if teacher else 50,
                batch=64, lr=.004 if teacher else .001, weight_decay=0. if teacher else .0001,
                mode='layerwise' if teacher else 'standard', warmup_epochs=2 if teacher else 1,
                patience=0, feature_weight=0., initialization='full_public_teacher' if teacher else
                ('all_random' if arm in ['S','L'] else 'public_packet_embeddings'),
                unique_ground_truth_rows=n*(40 if arm in ['teacher','A','B','L','P'] else 200),
                unique_extra_inputs=n*160 if arm in ['A','B','C','D','E','S'] else 0,
                training_occurrences=n*(40 if teacher else 1600),
                planned_updates=(n*(40 if teacher else 1600)//64)*(60 if teacher else 50),
                source_bindings=sources)


def load_view(path, packets):
    a = load_split(path)
    a['x'][:,:,packets:] = 0
    a['manual_tensor'] = torch.from_numpy(a['manual'].copy())
    return a


def training_rows(unique, cfg):
    n = len(cfg['classes']); arm = cfg['arm']
    if arm == 'teacher':
        idx = np.flatnonzero(unique['manual'])
    elif arm in ['L','P']:
        idx = np.concatenate([np.tile(np.flatnonzero((unique['y']==i)&unique['manual']), 40) for i in range(n)])
    else:
        idx = np.concatenate([np.tile(np.flatnonzero(unique['y']==i), 8) for i in range(n)])
    truth = unique['y'][idx].copy()
    manual = unique['manual'][idx].copy()
    if arm in ['A','B']:
        truth[~manual] = -1  # Extra GT is physically absent from the trainer's label tensor.
    tr = dict(x=unique['x'][idx], y=truth, labels=torch.from_numpy(truth),
              id=np.arange(len(idx)), source_id=unique['id'][idx], date=unique['date'][idx],
              manual=manual, manual_tensor=torch.from_numpy(manual),
              source_sha256=object_sha(dict(split=unique['source_sha256'], indices=idx.tolist(),
                                            labels=truth.tolist(), packets=cfg['packets'])))
    if len(idx) != cfg['training_occurrences']:
        raise ValueError('Occurrence budget mismatch')
    return tr, idx


def teacher_targets(cfg, teacher_path, unique, device):
    path = HERE/'targets'/f"{cfg['cohort']}_p{cfg['packets']}_seed{cfg['seed']}.npz"
    path.parent.mkdir(exist_ok=True)
    meta = path.with_suffix('.json')
    binding = dict(checkpoint_sha256=digest(teacher_path/'best.pt'),
                   train_sha256=unique['source_sha256'], packets=cfg['packets'], classes=cfg['classes'])
    if meta.exists():
        m = json.loads(meta.read_text())
        if m['binding'] != binding or m['sha256'] != digest(path):
            raise ValueError('Target cache mismatch')
    else:
        teacher = build(cfg); teacher.load_state_dict(torch.load(teacher_path/'best.pt',map_location='cpu',weights_only=True))
        teacher.to(device); logits = predict(teacher,unique['x'],device)
        temporary=path.with_suffix('.npz.tmp')
        with temporary.open('wb') as f:
            np.savez_compressed(f, logits=logits.numpy(), id=unique['id'])
        temporary.replace(path)
        write_json(meta,dict(binding=binding,sha256=digest(path)))
        teacher.cpu(); del teacher
        if device.type == 'mps':
            torch.mps.empty_cache()
    with np.load(path,allow_pickle=False) as a:
        if not np.array_equal(a['id'],unique['id']):
            raise ValueError('Target ID/order mismatch')
        return torch.from_numpy(a['logits'].copy()), digest(path)


def update_status(**values):
    path = HERE/'status.json'
    previous = json.loads(path.read_text()) if path.exists() else {}
    if values.get('status') != 'failed':
        previous.pop('error', None); previous.pop('traceback', None)
    previous.update(values); previous.update(updated_utc=utc(),pid=os.getpid())
    write_json(path, previous)


def run_group(cohort, packets, seed, sources, registry, device, smoke=False):
    unique = load_view(DATA/f'{cohort}_seed{seed}_train.npz',packets)
    val = load_view(DATA/f'{cohort}_seed{seed}_validation.npz',packets)
    target_logits = None; target_sha = None; initial = {}; teacher_path = None
    for arm in ARMS:
        cfg = config(cohort, packets, seed, arm, sources)
        if smoke:
            cfg.update(name=cfg['name']+'_smoke', epochs=2, warmup_epochs=.5)
        tr, indices = training_rows(unique,cfg)
        if smoke:
            selected = np.arange(min(128,len(tr['y'])))
            tr = {k:(v[selected] if isinstance(v,(np.ndarray,torch.Tensor)) else v) for k,v in tr.items()}
            indices = indices[selected]
            cfg['training_occurrences']=len(indices);cfg['planned_updates']=2*(len(indices)//64)
            tr['source_sha256']=object_sha(dict(base=tr['source_sha256'],smoke_indices=selected.tolist()))
        targets = None
        if arm in ['A','B','D','E']:
            if target_logits is None:
                teacher_cfg=config(cohort,packets,seed,'teacher',sources)
                if smoke:
                    # Smoke targets are kept out of the production cache.
                    teacher=build(teacher_cfg);teacher.load_state_dict(torch.load(teacher_path/'best.pt',map_location='cpu',weights_only=True))
                    teacher.to(device);target_logits=predict(teacher,unique['x'],device);teacher.cpu()
                    target_sha=parameter_digest(teacher);del teacher
                else:
                    target_logits,target_sha=teacher_targets(teacher_cfg,teacher_path,unique,device)
            targets=dict(logits=target_logits[indices],sha256=target_sha)
        folder = HERE/('smoke_results' if smoke else 'results')/cfg['name']
        update_status(status='smoke' if smoke else 'training',current_stage=cfg['name'],current_result=str(folder),
                      completed_stages=len(registry),planned_stages=216)
        model=build(cfg)
        key='scratch' if arm in ['S','L'] else 'public'
        if arm != 'teacher':
            initial.setdefault(key,parameter_digest(model))
            if parameter_digest(model) != initial[key]:
                raise ValueError('Student initialization mismatch')
        result=train_stage(folder,model,tr,val,cfg,device,float('inf'),targets=targets)
        if result['status']!='complete' or result['epochs_run']!=cfg['epochs']:
            raise ValueError('Incomplete equal-step schedule')
        history=json.loads((folder/'history.json').read_text())
        if history[-1]['optimizer_steps'] != cfg['planned_updates']:
            raise ValueError('Optimizer update count mismatch')
        if arm=='teacher':
            teacher_path=folder
        if not smoke:
            registry[cfg['name']]=str(folder)
            write_json(HERE/'results.json',registry)
            completed=[json.loads((Path(p)/'metrics.json').read_text()) for p in registry.values()]
            update_status(completed_stages=len(registry),total_fit_seconds=sum(r['training_seconds'] for r in completed))
        del model,tr,targets
    log('group_complete',cohort=cohort,packets=packets,seed=seed,smoke=smoke)


def evaluate_and_report(registry,device):
    frozen = dict(protocol_sha256=digest(HERE/'protocol.json'), models={
        name:dict(path=path,checkpoint_sha256=digest(Path(path)/'best.pt'),metrics_sha256=digest(Path(path)/'metrics.json'))
        for name,path in registry.items()})
    frozen_path=HERE/'frozen_selection.json'
    if frozen_path.exists() and json.loads(frozen_path.read_text())!=frozen:
        raise ValueError('Frozen selection changed')
    write_json(frozen_path,frozen)
    update_status(status='temporal_evaluation',completed_stages=len(registry))
    subprocess.run([str(DATA_PYTHON),str(HERE/'prepare_data.py'),'test'],check=True)
    reports=[];cache={}
    for name,path in registry.items():
        out=Path(path);result=json.loads((out/'metrics.json').read_text());cfg=result['config']
        key=(cfg['cohort'],cfg['packets'])
        test_path=DATA/f"{cfg['cohort']}_test_march.npz"
        if key not in cache:
            cache[key]=load_view(test_path,cfg['packets'])
        test=cache[key];binding=dict(frozen_sha256=digest(frozen_path),test_sha256=digest(test_path))
        readout=out/'test_march.json'
        if readout.exists():
            row=json.loads(readout.read_text())
            if row['binding']!=binding or digest(out/'test_march_predictions.npz')!=row['predictions_sha256']:
                raise ValueError('Temporal readout changed')
        else:
            model=build(cfg);model.load_state_dict(torch.load(out/'best.pt',map_location='cpu',weights_only=True));model.to(device)
            z=predict(model,test['x'],device);m=metrics(test['y'],z,cfg['classes'])
            cm=np.asarray(m['confusion_matrix']);google=[i for i,t in enumerate(cfg['classes']) if t.startswith('google-') or t=='youtube']
            block=cm[np.ix_(google,google)]
            m['within_google_error_rate']=float((block.sum()-np.trace(block))/cm[google].sum()) if len(google)>1 else None
            m['google_macro_f1']=statistics.mean(m['per_class'][i]['f1'] for i in google)
            common=PROTOCOL['cohorts']['reference6']['classes']
            m['shared_six_macro_f1']=statistics.mean(r['f1'] for r in m['per_class'] if r['name'] in common)
            np.savez_compressed(out/'test_march_predictions.npz',logits=z.numpy(),y=test['y'],id=test['id'],date=test['date'])
            row=dict(name=name,config=cfg,metrics=m,binding=binding,parameters=result['parameters'],
                     training_seconds=result['training_seconds'],predictions_sha256=digest(out/'test_march_predictions.npz'))
            write_json(readout,row);model.cpu();del model
        reports.append(row)
    aggregate=[];paired=[]
    for cohort in PROTOCOL['cohorts']:
        for packets in PROTOCOL['packets']:
            group=[r for r in reports if r['config']['cohort']==cohort and r['config']['packets']==packets]
            for arm in ARMS:
                rows=[r for r in group if r['config']['arm']==arm]
                agg=dict(cohort=cohort,packets=packets,arm=arm,n=len(rows),parameters=rows[0]['parameters'])
                for metric in ['macro_f1','accuracy','shared_six_macro_f1','google_macro_f1','within_google_error_rate']:
                    values=[100*r['metrics'][metric] for r in rows if r['metrics'][metric] is not None]
                    agg[metric+'_mean']=statistics.mean(values) if values else None
                    agg[metric+'_sd']=statistics.stdev(values) if len(values)>1 else None
                aggregate.append(agg)
            for left,right in [('B','A'),('D','B'),('D','C'),('E','D'),('C','S'),('S','L'),('C','P'),('B','P')]:
                differences=[]
                for seed in PROTOCOL['seeds']:
                    scores={r['config']['arm']:r['metrics']['macro_f1'] for r in group if r['config']['seed']==seed}
                    differences.append(100*(scores[left]-scores[right]))
                paired.append(dict(cohort=cohort,packets=packets,contrast=left+'-'+right,
                                   mean_pp=statistics.mean(differences),sd_pp=statistics.stdev(differences),by_seed_pp=differences))
    write_json(HERE/'readout.json',dict(status='complete',frozen_sha256=digest(frozen_path),aggregate=aggregate,
                                     paired=paired,runs=reports,limitations=PROTOCOL['limitations']))
    with (HERE/'aggregates.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(aggregate[0]));writer.writeheader();writer.writerows(aggregate)
    lines=['# 서비스 수·라벨·독립 소형 모델 비교 결과','',
           '완료한 고정 실험 216개. 수치는 3개 seed의 2025년 3월 macro-F1 평균 ± 표준편차(%).',
           '3월은 이전 프로젝트에서 이미 관찰한 월이므로, 완전히 새로운 최종 테스트가 아닌 시간차 재평가이다.','',
           '| 구성 | 패킷 | 선생 | A | B | C | D | E | S: 완전 독립 | L: 소량 정답 독립 | P: 소량 정답 사전학습 |',
           '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for cohort in PROTOCOL['cohorts']:
        for packets in PROTOCOL['packets']:
            group={r['arm']:r for r in aggregate if r['cohort']==cohort and r['packets']==packets}
            cells=[f"{group[a]['macro_f1_mean']:.2f} ± {group[a]['macro_f1_sd']:.2f}" for a in ARMS]
            lines.append('| '+cohort+' | '+str(packets)+' | '+' | '.join(cells)+' |')
    lines += ['', 'A~E는 동일한 사전학습 패킷 임베딩 초기값을 사용한다. S/L은 모든 학습 가중치를 무작위로 초기화한다.',
              '정답이 있는 행은 입력 특징으로 정답을 전달하지 않고 손실 계산의 목표값으로만 사용한다.',
              '상세 서비스별 F1·혼동행렬, 공통 6개 서비스 성능, 구글 내부 오분류율과 paired 차이는 readout.json에 저장한다.', '', '조건과 해석상의 제한:', '']
    lines += ['- '+v for v in PROTOCOL['limitations']]
    (HERE/'REPORT.md').write_text('\n'.join(lines)+'\n')
    update_status(status='complete',completed_stages=len(registry),completed_utc=utc(),report=str(HERE/'REPORT.md'))
    log('campaign_complete',runs=len(reports),report=str(HERE/'REPORT.md'))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--smoke',action='store_true');args=parser.parse_args()
    lock=(HERE/'campaign.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    torch.set_num_threads(4)
    if not torch.backends.mps.is_available():
        raise RuntimeError('MPS unavailable; do not silently fall back to CPU')
    device=torch.device('mps');sources=source_bindings()
    manifest=json.loads((DATA/'manifest.json').read_text())
    if manifest['protocol_sha256']!=digest(HERE/'protocol.json'):
        raise ValueError('Data protocol changed')
    for name,item in manifest['artifacts'].items():
        if digest(DATA/name)!=item['sha256']:
            raise ValueError('Prepared artifact changed '+name)
    if not args.smoke:
        binding_path=HERE/'source_bindings.json'
        if binding_path.exists() and json.loads(binding_path.read_text())!=sources:
            raise ValueError('Source bindings changed; preserve completed campaign')
        write_json(binding_path,sources)
    registry=json.loads((HERE/'results.json').read_text()) if (HERE/'results.json').exists() else {}
    if args.smoke:
        run_group('diverse20',5,55,sources,{},device,smoke=True);return
    update_status(status='starting',started_utc=utc(),planned_stages=216,completed_stages=len(registry),device='mps')
    for seed in PROTOCOL['seeds']:
        for packets in PROTOCOL['packets']:
            for cohort in ['diverse20','google20','diverse15','reference6']:
                run_group(cohort,packets,seed,sources,registry,device)
    if len(registry)!=216:
        raise ValueError('Incomplete fixed matrix')
    evaluate_and_report(registry,device)


if __name__=='__main__':
    try:
        main()
    except Exception as error:
        update_status(status='failed',error=repr(error),traceback=traceback.format_exc())
        raise
