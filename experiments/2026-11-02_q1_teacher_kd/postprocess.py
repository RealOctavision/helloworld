"""Verify recovered Q1 teacher/CE/KD runs; MPS evaluation then CPU costs, never training.

Archives are checked before extraction. Only completed or validation-patience
fits enter performance comparisons; budget-partial checkpoints remain evidence.
The old evaluator is imported for its already-tested metrics/inference helpers.
"""
from pathlib import Path
from datetime import datetime, timezone
from collections import defaultdict
import argparse, csv, fcntl, hashlib, importlib.util, json, math, os, platform, stat, sys, time, traceback, zipfile
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PREV = ROOT/'experiments/2026-11-02_student_followup'
OLD = ROOT/'experiments/2026-11-02_overnight_scaling/retry_20261102'
MONTHS = ['202501','202504','202505']
DEFAULT_DEADLINE = None
sys.path.insert(0, str(HERE))
sys.path.append(str(PREV))
import campaign as runner
from models import make_model
from prefix_stats import prefix_statistics
_spec = importlib.util.spec_from_file_location('scaling_old_evaluation_helpers', PREV/'evaluate.py')
helper = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(helper)
digest, dump, array_digest = runner.digest, runner.dump, runner.array_digest


def read(path): return json.loads(Path(path).read_text())
def utc(): return datetime.now(timezone.utc).isoformat()
def timestamp(s): return datetime.fromisoformat(s.replace('Z','+00:00')).timestamp()
def before_deadline(deadline, reserve=0): return time.time()+reserve < deadline


def require_runtime_release():
    path=HERE/'runtime_release.json'
    if not path.exists(): raise RuntimeError('Record verified A100 release before local postprocessing')
    record=read(path)
    if not any(record.get(key) is True for key in ['runtime_released','released','current_trial_runtime_released']):
        raise RuntimeError('A100 release is not confirmed')

def provenance():
    return dict(protocol_sha256=digest(HERE/'protocol.json'), code_hashes={
        str(p.relative_to(ROOT)):digest(p) for p in [Path(__file__), HERE/'campaign.py', HERE/'models.py', HERE/'student_base.py', PREV/'evaluate.py']})


def frozen_sources():
    manifest = read(HERE/'input_hashes.json')
    for name, sha in manifest.items():
        path = runner.safe_path(name)
        if digest(path) != sha: raise ValueError(f'Frozen source changed: {name}')
    return manifest


def safe_archive(archive, expected, destination):
    if archive.stat().st_size != expected['bytes'] or digest(archive) != expected['sha256']:
        raise ValueError(f'Whole archive size/SHA mismatch: {archive}')
    with zipfile.ZipFile(archive) as z:
        names = z.namelist()
        if len(names) != len(set(names)) or z.testzip() is not None: raise ValueError('ZIP names/CRC invalid')
        for member in z.infolist():
            p = Path(member.filename)
            if p.is_absolute() or '..' in p.parts or stat.S_ISLNK(member.external_attr >> 16):
                raise ValueError(f'Unsafe ZIP path: {member.filename}')
        hashes = json.loads(z.read('file_hashes.json'))
        if set(names) != set(hashes)|{'file_hashes.json'}: raise ValueError('Archive internal list mismatch')
        if archive.name!='operations.zip' and any(Path(n).parts[0]!=archive.stem for n in hashes):
            raise ValueError('Fit ZIP contains a different job namespace')
        for name, sha in hashes.items():
            raw = z.read(name)
            if hashlib.sha256(raw).hexdigest()!=sha: raise ValueError(f'Internal SHA mismatch: {name}')
            target=(destination/name).resolve()
            if not target.is_relative_to(destination.resolve()): raise ValueError('Extraction escaped destination')
            if target.exists():
                if digest(target)!=sha: raise ValueError(f'Preserve differing recovered file: {target}')
            else:
                target.parent.mkdir(parents=True,exist_ok=True); target.write_bytes(raw)
    return dict(name=archive.name,bytes=archive.stat().st_size,sha256=expected['sha256'],files=len(hashes))


def compare_metrics(expected, actual, where):
    for field in ['n','confusion','support']:
        if expected[field]!=actual[field]: raise ValueError(f'Metric {field} mismatch: {where}')
    for field in ['accuracy','macro_f1','uniform_macro_f1','balanced_accuracy']:
        if not math.isclose(expected[field],actual[field],rel_tol=0,abs_tol=1e-12):
            raise ValueError(f'Metric {field} mismatch: {where}')


def verify_fit(job, protocol):
    directory=HERE/'recovered'/job['id']; rec=read(directory/'metrics.json')
    if not rec.get('completed'): raise ValueError('Incomplete metrics cannot be a completed fit')
    if 'A100' not in rec.get('device','') or rec.get('precision')!='FP32':
        raise ValueError('Expected real A100 FP32 training')
    train, validation, source_meta=runner.load_inputs(job,protocol)
    for key,value in {**job,**source_meta,**runner.current_identity()}.items():
        if rec.get(key)!=value: raise ValueError(f'Fit identity differs: {job["id"]}: {key}')
    C=len(protocol['cohorts'][job['cohort']]['classes'])
    if rec['classes']!=protocol['cohorts'][job['cohort']]['classes']: raise ValueError('Class order mismatch')
    counts,weights=runner.class_weights(train['y'],C)
    if rec['training_class_counts']!=counts.tolist() or not np.array_equal(weights,np.asarray(rec['training_class_weights'],np.float32)):
        raise ValueError('Training class-count/weight mismatch')
    init=read(HERE/'initial_states/index.json')[job['cohort']][str(job['seed'])][job['variant']]
    if rec['initial_state_sha256']!=init['state_sha256'] or rec['initialization_file_sha256']!=init['file_sha256']:
        raise ValueError('Canonical initialization mismatch')
    if job['variant']=='student_kd':
        ref=rec['teacher_ref']; expected_id=f'google_q1matched5000_teacher_e500_s{job["seed"]}'
        teacher_dir=HERE/'recovered'/expected_id; teacher_record=read(teacher_dir/'metrics.json')
        if ref.get('job_id')!=expected_id or ref.get('checkpoint_sha256')!=digest(teacher_dir/'best.pt'):
            raise ValueError('KD teacher is not the recovered same-seed teacher')
        if not teacher_record.get('completed') or teacher_record['classes']!=rec['classes']:
            raise ValueError('KD teacher is incomplete or has another class order')
        for field in ['training_id_sha256','training_ppi_sha256','training_y_sha256','validation_sha256']:
            if ref.get(field)!=teacher_record[field] or rec[field]!=teacher_record[field]:
                raise ValueError(f'KD teacher/student input mismatch: {field}')
        for field in ['selected_epoch','initial_state_sha256']:
            if ref.get(field)!=teacher_record[field]:raise ValueError(f'KD teacher provenance mismatch: {field}')
    for name,sha in rec['artifact_sha256'].items():
        p=(directory/name).resolve()
        if not p.is_relative_to(directory.resolve()) or digest(p)!=sha: raise ValueError(f'Fit artifact changed: {name}')
    history=read(directory/'history.json')
    if [a['epoch'] for a in history]!=list(range(1,rec['completed_epochs']+1)): raise ValueError('Epoch sequence mismatch')
    steps=math.ceil(len(train['y'])/rec['batch_size'])
    if rec['completed_updates']!=rec['completed_epochs']*steps or rec['examples_seen']!=rec['completed_epochs']*len(train['y']):
        raise ValueError('Completed training work mismatch')
    candidates=[a for a in history if 'validation' in a]
    chosen=max(candidates,key=lambda a:runner.selection_key(a['validation'],a['epoch']))
    if (chosen['epoch'],chosen['updates'])!=(rec['selected_epoch'],rec['selected_updates']): raise ValueError('Checkpoint selection rule mismatch')
    if rec['stop_reason']=='maximum_epochs':
        if rec['completed_epochs']!=job['max_epochs']: raise ValueError('Maximum horizon not completed')
    elif rec['stop_reason']=='validation_patience':
        best_epoch=next(a['epoch'] for a in candidates if a['validation']['macro_f1']==max(q['validation']['macro_f1'] for q in candidates))
        if rec['completed_epochs']<rec['min_epochs'] or rec['completed_epochs']-best_epoch<rec['patience_epochs']:
            raise ValueError('Validation patience not satisfied')
    else: raise ValueError(f'Unexpected completed stop reason: {rec["stop_reason"]}')
    for name,epoch,updates in [('best.pt',rec['selected_epoch'],rec['selected_updates']),('last.pt',rec['completed_epochs'],rec['completed_updates'])]:
        payload=torch.load(directory/name,map_location='cpu',weights_only=True)
        if payload['epoch']!=epoch or payload['updates']!=updates: raise ValueError('Checkpoint cursor mismatch')
        for field in job:
            if payload['meta'].get(field)!=job[field]: raise ValueError('Checkpoint job differs')
        for field in ['protocol_sha256','code_hashes','training_id_sha256','initial_state_sha256']:
            if payload['meta'].get(field)!=rec[field]: raise ValueError(f'Checkpoint identity mismatch: {field}')
        model=make_model(C,job['variant'],job['seed']);model.load_state_dict(payload['model'],strict=True)
        if any(not torch.isfinite(v).all() for v in model.state_dict().values()): raise ValueError('Nonfinite checkpoint')
    for epoch in rec['milestones']:
        p=torch.load(directory/f'epoch_{epoch:04d}.pt',map_location='cpu',weights_only=True)
        if p['epoch']!=epoch or p['updates']!=steps*epoch: raise ValueError('Milestone cursor mismatch')
    for filename,data,metrics_name in [('training_predictions.npz',train,'training'),('validation_predictions.npz',validation,'validation')]:
        with np.load(directory/filename,allow_pickle=False) as p:
            if not np.array_equal(p['id'],data['id']) or not np.array_equal(p['y'],data['y']): raise ValueError('Prediction source order mismatch')
            m=helper.metrics(data['y'],p['pred'],C);compare_metrics(rec[metrics_name],m,filename)
            if not np.isfinite(p['true_logp']).all() or not math.isclose(float(-p['true_logp'].mean()),rec[metrics_name]['gt_cross_entropy'],abs_tol=2e-5):
                raise ValueError('Saved ground-truth log probability mismatch')
    return dict(id=job['id'],dataset=job['dataset'],cohort=job['cohort'],variant=job['variant'],seed=job['seed'],
                verified=True,stop_reason=rec['stop_reason'],completed_epochs=rec['completed_epochs'],selected_epoch=rec['selected_epoch'],
                training_rows=rec['training_rows'],best_sha256=digest(directory/'best.pt'),metrics_sha256=digest(directory/'metrics.json'))


def verify(args):
    frozen_sources();protocol=read(HERE/'protocol.json');index=read(Path(args.index));archive_dir=Path(args.archives)
    if 'archives' in index: index=index['archives']
    if isinstance(index,list): index={r['name']:r for r in index}
    jobs={j['id']:j for j in protocol['jobs']};receipts=[]
    if 'operations.zip' not in index: raise ValueError('Remote terminal operations archive is required')
    for name,expected in index.items():
        if name!='operations.zip' and name.removesuffix('.zip') not in jobs: raise ValueError(f'Unexpected archive: {name}')
        if Path(name).name!=name: raise ValueError('Archive name contains path')
        destination=HERE/'recovered' if name!='operations.zip' else HERE/'recovered/operations'
        receipts.append(safe_archive(archive_dir/name,expected,destination))
    terminal=read(HERE/'recovered/operations/results/status.json')
    if terminal['state'] not in ['completed','failed','budget_stopped','budget_limited_queue']: raise ValueError('Remote training is not terminal')
    for name in ['protocol.json','input_hashes.json','campaign.py','models.py','student_base.py','inputs/index.json','initial_states/index.json']:
        if digest(HERE/'recovered/operations'/name)!=digest(HERE/name):
            raise ValueError(f'Remote operational source differs: {name}')
    fits=[];partial=[];missing=[]
    for job in protocol['jobs']:
        directory=HERE/'recovered'/job['id']
        if directory.exists() and job['id']+'.zip' not in index:
            raise ValueError('Recovered job is absent from the current recovery index')
        if (directory/'metrics.json').exists():fits.append(verify_fit(job,protocol))
        elif directory.exists():
            checkpoints=[]
            for file in sorted(directory.glob('*.pt')):
                payload=torch.load(file,map_location='cpu',weights_only=True)
                for field,value in job.items():
                    if payload['meta'].get(field)!=value:raise ValueError('Partial checkpoint job mismatch')
                if payload['meta']['protocol_sha256']!=digest(HERE/'protocol.json'):raise ValueError('Partial protocol mismatch')
                model=make_model(len(protocol['cohorts'][job['cohort']]['classes']),job['variant'],job['seed'])
                model.load_state_dict(payload['model'],strict=True)
                if any(not torch.isfinite(v).all() for v in model.state_dict().values()):raise ValueError('Nonfinite partial checkpoint')
                checkpoints.append(dict(file=file.name,sha256=digest(file)))
            partial.append({'id':job['id'],'state':read(directory/'job_status.json') if (directory/'job_status.json').exists() else 'partial_archive','checkpoints':checkpoints})
        else:missing.append(job['id'])
    if terminal.get('completed_fits')!=len(fits): raise ValueError('Remote completed count differs from recovered count')
    pair_checks=[]
    for seed in protocol.get('seeds',[301,302]):
        variants={j['variant']:j for j in jobs.values() if j['seed']==seed}
        names=['student_ce','student_kd']
        if not all(v in variants and (HERE/'recovered'/variants[v]['id']/'metrics.json').exists() for v in names):
            pair_checks.append(dict(seed=seed,state='incomplete_pair'));continue
        ce,kd=[read(HERE/'recovered'/variants[v]['id']/'metrics.json') for v in names]
        for field in ['training_id_sha256','training_ppi_sha256','training_y_sha256','validation_sha256',
                      'initial_state_sha256','training_class_weights','batch_size','max_epochs','lr',
                      'eval_every','min_epochs','patience_epochs','augmentation','augmentation_rng','permutation_rng']:
            if ce[field]!=kd[field]:raise ValueError(f'CE/KD pair differs in {field}')
        if ce['alpha']!=0 or kd['alpha']!=.5 or ce['temperature']!=1 or kd['temperature']!=1:
            raise ValueError('Declared CE/KD loss parameters differ')
        pair_checks.append(dict(seed=seed,state='verified',ce=ce['id'],kd=kd['id'],
                                same_initial_state=True,same_data_and_augmentation_policy=True))
    result=dict(state='verified',verified=True,checked_utc=utc(),protocol_sha256=digest(HERE/'protocol.json'),
        remote_index_sha256=digest(Path(args.index)),archives=receipts,completed_fits=len(fits),fits=fits,
        partial_fits=partial,unstarted_jobs=missing,planned_jobs=len(jobs),remote_terminal=terminal,
        original_archives_preserved=True,pair_checks=pair_checks,
        note='Verified recovery may be partial relative to priority queue. Only completed fits are performance results.')
    dump(HERE/'recovery_verification.json',result);print(json.dumps({'verified':True,'completed_fits':len(fits),'partial':len(partial),'unstarted':len(missing)}),flush=True)


def completed_jobs():
    check=read(HERE/'recovery_verification.json')
    if not check.get('verified') or check['protocol_sha256']!=digest(HERE/'protocol.json'): raise ValueError('Verified recovery required')
    protocol=read(HERE/'protocol.json');allowed={x['id']:x for x in check['fits']}
    jobs=[j for j in protocol['jobs'] if j['id'] in allowed]
    for job in jobs:
        d=HERE/'recovered'/job['id'];v=allowed[job['id']]
        if digest(d/'best.pt')!=v['best_sha256'] or digest(d/'metrics.json')!=v['metrics_sha256']: raise ValueError('Verified result changed')
    return protocol,jobs


def load_model(job):
    d=HERE/'recovered'/job['id'];rec=read(d/'metrics.json')
    payload=torch.load(d/'best.pt',map_location='cpu',weights_only=True)
    model=make_model(len(rec['classes']),job['variant'],job['seed']);model.load_state_dict(payload['model'],strict=True);model.eval()
    return model,rec,digest(d/'best.pt')


def reuse(path,identity):
    if not path.exists():return None
    r=read(path)
    for key,val in identity.items():
        if r.get(key)!=val:raise ValueError(f'Existing output identity differs: {path}: {key}')
    if 'predictions_sha256'in r and digest(path.parent/'predictions.npz')!=r['predictions_sha256']:raise ValueError('Saved evaluation changed')
    return r


def monthly(deadline):
    if not torch.backends.mps.is_available():raise RuntimeError('MPS unavailable; CPU full-evaluation fallback is prohibited')
    protocol,jobs=completed_jobs();out=HERE/'evaluation';out.mkdir(exist_ok=True);common=provenance();records=[];started=time.time()
    expected=len(jobs)*len(MONTHS);stop=False
    for cohort in protocol['cohorts']:
        subset=[j for j in jobs if j['cohort']==cohort]
        if not subset:continue
        for month in MONTHS:
            if not before_deadline(deadline,30):stop=True;break
            data,src=helper.load_source(cohort,month);lengths=(data['X'][:,1]!=0).sum(1);raw=None
            for job in subset:
                ident=dict(job=job['id'],dataset=job['dataset'],cohort=cohort,variant=job['variant'],seed=job['seed'],max_epochs=job['max_epochs'],month=month,**src,**common)
                path=out/job['id']/month/'metrics.json';path.parent.mkdir(parents=True,exist_ok=True)
                ident['checkpoint_sha256']=digest(HERE/'recovered'/job['id']/'best.pt')
                cached=reuse(path,ident)
                if cached is not None:records.append(cached);continue
                if not before_deadline(deadline,30):stop=True;break
                model,fit,_=load_model(job)
                if job['variant']=='prefix_fullstats' and raw is None:raw=prefix_statistics(data['X'])
                stats=helper.summaries(data['X'],fit,raw);parity=helper.parity_check(model,data['X'],stats)
                start=time.perf_counter();pred,logp=helper.infer(model,data['X'],data['y'],stats);seconds=time.perf_counter()-start
                helper.save_npz(path.parent/'predictions.npz',predicted_label=pred.astype(np.uint8),true_log_probability=logp.astype(np.float32))
                groups={name:helper.metrics(data['y'][mask],pred[mask],len(fit['classes'])) for name,mask in [('length_le8',lengths<=8),('length_gt8',lengths>8)]}
                rec=dict(**ident,completed=True,classes=fit['classes'],training_rows=fit['training_rows'],selected_epoch=fit['selected_epoch'],completed_epochs=fit['completed_epochs'],stop_reason=fit['stop_reason'],parameters=fit['parameters'],cpu_mps_logit_max_error=parity,inference_seconds=seconds,gt_cross_entropy=float(-logp.mean()),length_subsets=groups,predictions_sha256=digest(path.parent/'predictions.npz'),**helper.metrics(data['y'],pred,len(fit['classes'])))
                dump(path,rec);records.append(rec);dump(out/'status.json',dict(state='running',completed=len(records),expected=expected,current=f'{job["id"]}/{month}',elapsed_seconds=time.time()-started))
                print(json.dumps({'monthly':len(records),'expected':expected,'job':job['id'],'month':month,'uniform_f1':rec['uniform_macro_f1']}),flush=True)
                del model,stats;torch.mps.empty_cache()
            if stop:break
        if stop:break
    state='completed' if len(records)==expected else 'budget_stopped'
    dump(out/'results.json',dict(state=state,completed=state=='completed',expected=expected,records=records,**common))
    dump(out/'status.json',dict(state=state,completed=len(records),expected=expected,elapsed_seconds=time.time()-started))
    return state


def measure(fn,batch,repeats):
    for _ in range(10):fn()
    rounds=[]
    for _ in range(2):
        t=time.perf_counter_ns()
        for _ in range(repeats):fn()
        rounds.append((time.perf_counter_ns()-t)/repeats/1e6)
    ms=float(np.median(rounds));return dict(round_mean_batch_ms=rounds,median_batch_ms=ms,median_ms_per_flow=ms/batch,rounds=2,repeats_per_round=repeats,warmup_calls=10)


@torch.inference_mode()
def cpu_cost(deadline):
    protocol,jobs=completed_jobs();evaluation=read(HERE/'evaluation/status.json')
    if evaluation['state']!='completed':raise RuntimeError('Monthly MPS evaluation must finish before CPU measurement')
    out=HERE/'cpu_benchmark';out.mkdir(exist_ok=True);records=[];common=provenance();started=time.time()
    policy=dict(threads=1,interop_threads=1,warmup=10,rounds=2,repeats={'1':100,'128':15},scope='Model forward from resident canonical PPI/precomputed stats; excludes capture, waiting, I/O and external statistic extraction.',memory='Parameter/tensor bytes only, not RSS.',aggregation='Median of two round means, then report across training seeds; not per-call p95.')
    for job in jobs:
        ident=dict(job=job['id'],dataset=job['dataset'],cohort=job['cohort'],variant=job['variant'],seed=job['seed'],checkpoint_sha256=digest(HERE/'recovered'/job['id']/'best.pt'),policy=policy,**common)
        dest=out/(job['id']+'.json');cached=reuse(dest,ident)
        if cached is not None:records.append(cached);continue
        if not before_deadline(deadline,20):break
        model,fit,_=load_model(job);train,_,_=runner.load_inputs(job,protocol)
        ix=np.random.default_rng(20261102+job['seed']).permutation(len(train['y']))[:128];x=train['X'][ix].astype(np.float32);s=helper.summaries(x,fit)
        tx=torch.from_numpy(x);ts=None if s is None else torch.from_numpy(s);state=runner.state_digest(model);forward={};extra={};combined={}
        for batch,repeats in [(1,100),(128,15)]:
            a=tx[:batch];b=None if ts is None else ts[:batch]
            forward[f'batch{batch}']=measure(lambda:model(a,b),batch,repeats)
            if job['variant']=='prefix_fullstats':
                def extract():return helper.summaries(x[:batch],fit)
                extra[f'batch{batch}']=measure(extract,batch,repeats)
                combined[f'batch{batch}']=measure(lambda:model(a,torch.from_numpy(extract())),batch,repeats)
        if runner.state_digest(model)!=state:raise ValueError('Benchmark changed weights')
        rec=dict(**ident,completed=True,measured_utc=utc(),parameters=sum(p.numel() for p in model.parameters()),parameter_bytes=sum(p.numel()*p.element_size() for p in model.parameters()),checkpoint_bytes=(HERE/'recovered'/job['id']/'best.pt').stat().st_size,sample_ids=train['id'][ix].tolist(),forward=forward,prefix_extraction=extra,prefix_extraction_and_forward=combined,environment=dict(torch=str(torch.__version__),numpy=str(np.__version__),python=platform.python_version(),platform=platform.platform()))
        dump(dest,rec);records.append(rec);dump(out/'status.json',dict(state='running',completed=len(records),expected=len(jobs)));print(json.dumps({'cpu':len(records),'expected':len(jobs),'job':job['id']}),flush=True)
    state='completed' if len(records)==len(jobs) else 'budget_stopped';dump(out/'results.json',dict(state=state,completed=state=='completed',records=records,expected=len(jobs),policy=policy,**common));dump(out/'status.json',dict(state=state,completed=len(records),expected=len(jobs),elapsed_seconds=time.time()-started));return state


def robustness(deadline):
    if not torch.backends.mps.is_available():raise RuntimeError('MPS required')
    protocol,jobs=completed_jobs();out=HERE/'robustness';out.mkdir(exist_ok=True);common=provenance();records=[];stop=False
    conditions=['clean','round32','jitter16','all_size_plus16']
    for cohort in protocol['cohorts']:
        subset=[j for j in jobs if j['cohort']==cohort]
        if not subset:continue
        for month in ['202504','202505']:
            data,src=helper.load_source(cohort,month);C=len(protocol['cohorts'][cohort]['classes']);rng=np.random.default_rng(20261102)
            ix=np.sort(np.concatenate([rng.permutation(np.flatnonzero(data['y']==c))[:200] for c in range(C)]));x=data['X'][ix].astype(np.float32);y=data['y'][ix];ids=data['id'][ix]
            old_probe_records=read(OLD/'robustness/results.json')['records']
            prior=[r for r in old_probe_records if r['cohort']==cohort and r['month']==month]
            if prior and any(r['probe_id_sha256']!=array_digest(ids) or r['source_sha256']!=src['source_sha256'] for r in prior):
                raise ValueError('Prior robustness population differs')
            probe_reuse='previous_exact_probe_and_policy' if prior else 'new_probe_from_frozen_month_same_sampling_policy'
            for job in subset:
                path=out/job['id']/month/'metrics.json';path.parent.mkdir(parents=True,exist_ok=True)
                ident=dict(job=job['id'],dataset=job['dataset'],cohort=cohort,variant=job['variant'],seed=job['seed'],max_epochs=job['max_epochs'],month=month,checkpoint_sha256=digest(HERE/'recovered'/job['id']/'best.pt'),probe_id_sha256=array_digest(ids),probe_rows=len(ids),probe_reuse=probe_reuse,conditions=conditions,**src,**common)
                cached=reuse(path,ident)
                if cached is not None:records.append(cached);continue
                if not before_deadline(deadline,30):stop=True;break
                model,fit,_=load_model(job);parity=helper.parity_check(model,x,helper.summaries(x,fit));rows={};predictions={};mask=x[:,1]!=0
                for cond in conditions:
                    q=x.copy()
                    if cond=='round32':q[:,2]=np.where(mask,np.clip(np.rint(q[:,2]/32)*32,1,1500),q[:,2])
                    elif cond=='jitter16':q[:,2]=np.where(mask,np.clip(q[:,2]+np.random.default_rng(20261102).integers(-16,17,size=q[:,2].shape),1,1500),q[:,2])
                    elif cond=='all_size_plus16':q[:,2]=np.where(mask,np.clip(q[:,2]+16,1,1500),q[:,2])
                    pred,logp=helper.infer(model,q,y,helper.summaries(q,fit));predictions[cond]=pred.astype(np.uint8)
                    rows[cond]=dict(**helper.metrics(y,pred,C),gt_cross_entropy=float(-logp.mean()),flip_rate=float(np.mean(pred!=predictions['clean'])))
                helper.save_npz(path.parent/'predictions.npz',id=ids,y=y,**predictions)
                rec=dict(**ident,completed=True,cpu_mps_logit_max_error=parity,metrics=rows,predictions_sha256=digest(path.parent/'predictions.npz'),note='Artificial size perturbations; protocol feasibility and label preservation not established. Each valid packet changed; not a single-packet intervention.')
                dump(path,rec);records.append(rec);print(json.dumps({'robustness_model_months':len(records),'job':job['id'],'month':month}),flush=True)
                del model;torch.mps.empty_cache()
            if stop:break
        if stop:break
    expected=len(jobs)*2;state='completed' if len(records)==expected else 'budget_stopped';dump(out/'results.json',dict(state=state,completed=state=='completed',expected_model_months=expected,input_evaluations=len(records)*4,records=records,**common));return state


def export_csv(path,rows):
    if not rows:return
    keys=list(rows[0]);
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)


def previous_q1():
    verification=read(OLD/'recovery_verification.json')
    if not verification.get('verified'):raise ValueError('Previous Q1 references were not verified')
    previous=read(OLD/'summary.json');raw=read(OLD/'evaluation/results.json')['records']
    select=lambda r:r.get('dataset')=='google_q1matched5000' and r.get('variant') in ['baseline','wide4','hybrid_jitter']
    fits=[r for r in previous['training'] if select(r)]
    verified={r['id']:r for r in verification['fits']}
    for fit in fits:
        directory=OLD/'recovered'/fit['id'];v=verified[fit['id']]
        if digest(directory/'best.pt')!=v['best_sha256'] or digest(directory/'metrics.json')!=v['metrics_sha256']:
            raise ValueError('Previous Q1 reference changed since recovery verification')
    ids={r['id'] for r in fits}
    return dict(source=str(OLD.relative_to(ROOT)),summary_sha256=digest(OLD/'summary.json'),
                recovery_verification_sha256=digest(OLD/'recovery_verification.json'),
                reused_only=True,new_training_fits=0,monthly=[r for r in previous['monthly'] if select(r)],
                monthly_records=[r for r in raw if select(r)],training=fits,
                cpu=[r for r in previous['cpu'] if r['job'] in ids],
                robustness=[r for r in previous['robustness'] if select(r)])


def paired_comparisons(records, prior):
    bykey={(r['seed'],r['month'],r['variant']):r for r in records}
    old={(r['seed'],r['month']):r for r in prior['monthly_records'] if r['variant']=='hybrid_jitter'}
    result=[];old_deltas=[]
    for seed,month in sorted({(r['seed'],r['month']) for r in records}):
        t=bykey.get((seed,month,'teacher'));ce=bykey.get((seed,month,'student_ce'));kd=bykey.get((seed,month,'student_kd'))
        previous=old.get((seed,month))
        for record in [q for q in [t,ce,kd] if q is not None]:
            if previous and (record['source_sha256']!=previous['source_sha256'] or record['classes']!=previous['classes']):
                raise ValueError('New/old comparison has different input or class order')
        if ce and previous:
            old_deltas.append(dict(seed=seed,month=month,previous_job=previous['job'],new_job=ce['job'],
                old_uniform_macro_f1=previous['uniform_macro_f1'],new_uniform_macro_f1=ce['uniform_macro_f1'],
                delta=ce['uniform_macro_f1']-previous['uniform_macro_f1'],
                note='Same source selection and initialization; new independent RNG and shared-augmentation training implementation.'))
        if not all(q is not None for q in [t,ce,kd]):continue
        gap=t['uniform_macro_f1']-ce['uniform_macro_f1'];gain=kd['uniform_macro_f1']-ce['uniform_macro_f1']
        result.append(dict(seed=seed,month=month,teacher_job=t['job'],ce_job=ce['job'],kd_job=kd['job'],
            teacher_f1=t['uniform_macro_f1'],ce_f1=ce['uniform_macro_f1'],kd_f1=kd['uniform_macro_f1'],
            teacher_ce_gap=gap,teacher_kd_gap=t['uniform_macro_f1']-kd['uniform_macro_f1'],kd_gain=gain,
            gap_reduction_fraction=gain/gap if gap>=.01 else None,
            gap_reduction_note='Fraction shown only when positive original gap >=1 percentage point.',
            previous_ce_delta=ce['uniform_macro_f1']-previous['uniform_macro_f1'] if previous else None,
            within_teacher_2pp=t['uniform_macro_f1']-kd['uniform_macro_f1']<=.02))
    return result,old_deltas


def assess_rule(comparisons, protocol):
    expected=set(protocol.get('seeds',[301,302]));months=['202504','202505']
    paired={(r['seed'],r['month']):r for r in comparisons}
    if any((seed,month) not in paired for seed in expected for month in months):
        return dict(state='incomplete_pairs',rule_met=None,note='Missing pairs are not imputed; no extension is automatically authorized.')
    monthly={m:float(np.mean([paired[s,m]['kd_gain'] for s in expected])) for m in months}
    per_seed={str(s):float(np.mean([paired[s,m]['kd_gain'] for m in months])) for s in sorted(expected)}
    mean=float(np.mean(list(monthly.values())))
    return dict(state='evaluated',mean_kd_gain=mean,month_mean_gains=monthly,seed_mean_gains=per_seed,
        rule_met=mean>=.01 and all(v>=0 for v in monthly.values()) and all(v>0 for v in per_seed.values()),
        note='Predeclared exploratory screen: mean gain >=1pp, no monthly mean loss, positive mean in both seeds. Not a significance test or authorization for more training.')


def summarize():
    protocol,jobs=completed_jobs();index=read(HERE/'inputs/index.json');fitrecords=[read(HERE/'recovered'/j['id']/'metrics.json') for j in jobs]
    ev=read(HERE/'evaluation/results.json') if (HERE/'evaluation/results.json').exists() else {'state':'not_started','records':[]}
    costs=read(HERE/'cpu_benchmark/results.json') if (HERE/'cpu_benchmark/results.json').exists() else {'state':'not_started','records':[]}
    rb=read(HERE/'robustness/results.json') if (HERE/'robustness/results.json').exists() else {'state':'not_started','records':[]}
    grouped=defaultdict(list)
    for r in ev['records']:grouped[r['dataset'],r['variant'],r['max_epochs'],r['month']].append(r)
    rows=[];pairs=[];services=[]
    for (dataset,variant,horizon,month),items in grouped.items():
        row=dict(dataset=dataset,cohort=items[0]['cohort'],variant=variant,max_epochs=horizon,month=month,seeds=[r['seed'] for r in items],seed_count=len(items),training_rows=items[0]['training_rows'],evaluation_rows=items[0]['n'])
        for m in ['accuracy','macro_f1','uniform_macro_f1','balanced_accuracy']:
            v=[r[m] for r in items];row[m+'_mean']=float(np.mean(v));row[m+'_sd']=float(np.std(v,ddof=1)) if len(v)>1 else None
        rows.append(row)
        for c,name in enumerate(items[0]['classes']):
            services.append(dict(dataset=dataset,variant=variant,max_epochs=horizon,month=month,service=name,support=items[0]['support'][c],seeds=len(items),precision_mean=float(np.mean([r['precision'][c] for r in items])),recall_mean=float(np.mean([r['recall'][c] for r in items])),f1_mean=float(np.mean([r['per_class_f1'][c] for r in items]))))
    bykey={(r['dataset'],r['variant'],r['max_epochs'],r['seed'],r['month']):r for r in ev['records']}
    for row in rows:
        if row['variant']=='student_ce':continue
        diffs=[];seeds=[]
        for seed in row['seeds']:
            a=bykey[row['dataset'],row['variant'],row['max_epochs'],seed,row['month']];b=bykey.get((row['dataset'],'student_ce',row['max_epochs'],seed,row['month']))
            if b:diffs.append(100*(a['uniform_macro_f1']-b['uniform_macro_f1']));seeds.append(seed)
        if diffs:pairs.append(dict(dataset=row['dataset'],variant=row['variant'],max_epochs=row['max_epochs'],month=row['month'],seeds=seeds,differences_pp=diffs,mean_pp=float(np.mean(diffs)),sd_pp=float(np.std(diffs,ddof=1)) if len(diffs)>1 else None,positive_seeds=int(sum(d>0 for d in diffs))))
    fitrows=[{k:r[k] for k in ['id','dataset','cohort','variant','seed','max_epochs','training_rows','completed_epochs','completed_updates','examples_seen','selected_epoch','stop_reason','elapsed_seconds','parameters']}|{'training_accuracy':r['training']['accuracy'],'validation_macro_f1':r['validation']['macro_f1']} for r in fitrecords]
    prior=previous_q1();comparisons,old_deltas=paired_comparisons(ev['records'],prior)
    export_csv(HERE/'monthly_summary.csv',rows);export_csv(HERE/'service_results.csv',services);export_csv(HERE/'paired_differences.csv',pairs);export_csv(HERE/'training_summary.csv',fitrows)
    export_csv(HERE/'teacher_student_comparisons.csv',comparisons);export_csv(HERE/'previous_ce_comparison.csv',old_deltas)
    recovery=read(HERE/'recovery_verification.json');summary=dict(created_utc=utc(),state='complete_for_recovered_fits' if ev['state']=='completed' and costs['state']=='completed' else 'partial_postprocessing',planned_jobs=len(protocol['jobs']),completed_fits=len(jobs),partial_fits=recovery['partial_fits'],unstarted_jobs=recovery['unstarted_jobs'],monthly_evaluations=len(ev['records']),cpu_models=len(costs['records']),robustness_input_evaluations=len(rb['records'])*4,stage_states={'monthly':ev['state'],'cpu':costs['state'],'robustness':rb['state']},datasets=index['datasets'],monthly=rows,paired_differences=pairs,training=fitrows,cpu=costs['records'],robustness=rb['records'],notes=['Same seed-specific Q1 IDs, labels, initial student states and class weighting; teacher has additional public pretraining history.', 'All evaluation months were inspected previously; this is exploratory, not blind confirmation.', 'Checkpoint selection remains February natural Macro-F1; primary reported score is service-uniform-prior Macro-F1.', 'Shared online SIZE jitter is used once per batch; CE and KD use the same augmented input sequence.', 'At most two seeds; partial models and missing paired conditions are not imputed.', 'Only first30 ordered PPI; no new data or training during postprocessing.'],**provenance())
    summary.update(comparisons=comparisons,previous_ce_comparisons=old_deltas,previous_q1=prior,
                   decision=assess_rule(comparisons,protocol),paired=pairs)
    if rb['state'] not in ['completed','not_started']:summary['state']='partial_postprocessing'
    dump(HERE/'summary.json',summary);return summary


def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['verify','evaluate','benchmark','robustness','summarize','all']);p.add_argument('--index',default=str(HERE/'recovered_archives/recovery_index.json'));p.add_argument('--archives',default=str(HERE/'recovered_archives'));p.add_argument('--deadline-utc',default=DEFAULT_DEADLINE);p.add_argument('--robustness',action='store_true');a=p.parse_args()
    if a.action=='verify':verify(a);return
    if a.action in ['evaluate','benchmark','robustness','all']: require_runtime_release()
    HERE.mkdir(exist_ok=True);lock=(HERE/'.postprocess.lock').open('a+')
    try:fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:raise RuntimeError('Q1 postprocessing already running')
    torch.set_num_threads(1)
    if torch.get_num_interop_threads()!=1:torch.set_num_interop_threads(1)
    deadline=timestamp(a.deadline_utc) if a.deadline_utc else time.time()+2*3600;started=time.time();state='completed'
    try:
        if a.action in ['evaluate','all']:
            state=monthly(deadline)
        if a.action=='benchmark' or (a.action=='all' and state=='completed'):
            state=cpu_cost(deadline)
        if a.action=='robustness' or (a.action=='all' and a.robustness and state=='completed'):
            state=robustness(deadline)
        if a.action in ['summarize','all']:summarize()
        dump(HERE/'postprocess_status.json',dict(state=state,action=a.action,finished_utc=utc(),elapsed_seconds=time.time()-started))
    except Exception:
        dump(HERE/'postprocess_status.json',dict(state='failed',action=a.action,utc=utc(),reason=traceback.format_exc()));raise
    finally:lock.close()

if __name__=='__main__':main()
