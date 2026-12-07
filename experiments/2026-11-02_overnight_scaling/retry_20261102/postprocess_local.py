"""Verify recovered scaling runs; MPS evaluation then CPU costs, never training.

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
ROOT = HERE.parents[2]
PREV = ROOT/'experiments/2026-11-02_student_followup'
MONTHS = ['202501','202504','202505']
DEFAULT_DEADLINE = '2026-11-02T10:55:06Z'
sys.path.insert(0, str(HERE))
import campaign as runner
from followup_models import make_model
from prefix_stats import prefix_statistics
_spec = importlib.util.spec_from_file_location('scaling_old_evaluation_helpers', PREV/'evaluate.py')
helper = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(helper)
digest, dump, array_digest = runner.digest, runner.dump, runner.array_digest


def read(path): return json.loads(Path(path).read_text())
def utc(): return datetime.now(timezone.utc).isoformat()
def timestamp(s): return datetime.fromisoformat(s.replace('Z','+00:00')).timestamp()
def before_deadline(deadline, reserve=0): return time.time()+reserve < deadline

def provenance():
    return dict(protocol_sha256=digest(HERE/'protocol.json'), code_hashes={
        str(p.relative_to(ROOT)):digest(p) for p in [Path(__file__), HERE/'campaign.py', HERE/'followup_models.py', HERE/'prefix_stats.py', PREV/'evaluate.py']})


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
    for name in ['protocol.json','input_hashes.json','campaign.py','followup_models.py','prefix_stats.py','inputs/index.json','initial_states/index.json']:
        if digest(HERE/'recovered/operations'/name)!=digest(HERE/name):
            raise ValueError(f'Remote operational source differs: {name}')
    fits=[];partial=[];missing=[]
    for job in protocol['jobs']:
        directory=HERE/'recovered'/job['id']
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
    result=dict(state='verified',verified=True,checked_utc=utc(),protocol_sha256=digest(HERE/'protocol.json'),
        remote_index_sha256=digest(Path(args.index)),archives=receipts,completed_fits=len(fits),fits=fits,
        partial_fits=partial,unstarted_jobs=missing,planned_jobs=len(jobs),remote_terminal=terminal,
        original_archives_preserved=True,note='Verified recovery may be partial relative to priority queue. Only completed fits are performance results.')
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
        for month in ['202501','202504']:
            data,src=helper.load_source(cohort,month);C=len(protocol['cohorts'][cohort]['classes']);rng=np.random.default_rng(20261102)
            ix=np.sort(np.concatenate([rng.permutation(np.flatnonzero(data['y']==c))[:200] for c in range(C)]));x=data['X'][ix].astype(np.float32);y=data['y'][ix];ids=data['id'][ix]
            for job in subset:
                path=out/job['id']/month/'metrics.json';path.parent.mkdir(parents=True,exist_ok=True)
                ident=dict(job=job['id'],dataset=job['dataset'],cohort=cohort,variant=job['variant'],seed=job['seed'],max_epochs=job['max_epochs'],month=month,checkpoint_sha256=digest(HERE/'recovered'/job['id']/'best.pt'),probe_id_sha256=array_digest(ids),probe_rows=len(ids),conditions=conditions,**src,**common)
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
        if row['variant']=='baseline':continue
        diffs=[];seeds=[]
        for seed in row['seeds']:
            a=bykey[row['dataset'],row['variant'],row['max_epochs'],seed,row['month']];b=bykey.get((row['dataset'],'baseline',row['max_epochs'],seed,row['month']))
            if b:diffs.append(100*(a['uniform_macro_f1']-b['uniform_macro_f1']));seeds.append(seed)
        if diffs:pairs.append(dict(dataset=row['dataset'],variant=row['variant'],max_epochs=row['max_epochs'],month=row['month'],seeds=seeds,differences_pp=diffs,mean_pp=float(np.mean(diffs)),sd_pp=float(np.std(diffs,ddof=1)) if len(diffs)>1 else None,positive_seeds=int(sum(d>0 for d in diffs))))
    fitrows=[{k:r[k] for k in ['id','dataset','cohort','variant','seed','max_epochs','training_rows','completed_epochs','completed_updates','examples_seen','selected_epoch','stop_reason','elapsed_seconds','parameters']}|{'training_accuracy':r['training']['accuracy'],'validation_macro_f1':r['validation']['macro_f1']} for r in fitrecords]
    export_csv(HERE/'monthly_summary.csv',rows);export_csv(HERE/'service_results.csv',services);export_csv(HERE/'paired_differences.csv',pairs);export_csv(HERE/'training_summary.csv',fitrows)
    recovery=read(HERE/'recovery_verification.json');summary=dict(created_utc=utc(),state='complete_for_recovered_fits' if ev['state']=='completed' and costs['state']=='completed' else 'partial_postprocessing',planned_jobs=len(protocol['jobs']),completed_fits=len(jobs),partial_fits=recovery['partial_fits'],unstarted_jobs=recovery['unstarted_jobs'],monthly_evaluations=len(ev['records']),cpu_models=len(costs['records']),robustness_input_evaluations=len(rb['records'])*4,stage_states={'monthly':ev['state'],'cpu':costs['state'],'robustness':rb['state']},datasets=index['datasets'],monthly=rows,paired_differences=pairs,training=fitrows,cpu=costs['records'],robustness=rb['records'],notes=['All displayed evaluation months were previously inspected: exploratory, not blind confirmation.','Capped budgets are unequal by class. Inverse-frequency weighted CE and batch512 are common to the new campaign, unlike prior runs.','Same-horizon small-data references are the primary data-scaling controls. Early stopping changes actual updates.','Milestones belong to one cosine schedule; not independently trained short-horizon controls.','Q1 matched regime has same per-class counts as January cap5000, but different source month composition.','No ordered PPI beyond30, no network capture, no new fitting during postprocessing.','At most2 seeds; missing pairs and unfinished priority jobs are retained, not imputed.'],**provenance())
    dump(HERE/'summary.json',summary);return summary


def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['verify','evaluate','benchmark','robustness','summarize','all']);p.add_argument('--index',default=str(HERE/'recovered_archives/recovery_index.json'));p.add_argument('--archives',default=str(HERE/'recovered_archives'));p.add_argument('--deadline-utc',default=DEFAULT_DEADLINE);p.add_argument('--robustness',action='store_true');a=p.parse_args()
    if a.action=='verify':verify(a);return
    HERE.mkdir(exist_ok=True);lock=(HERE/'.postprocess.lock').open('a+')
    try:fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:raise RuntimeError('Scaling postprocessing already running')
    torch.set_num_threads(1)
    if torch.get_num_interop_threads()!=1:torch.set_num_interop_threads(1)
    deadline=timestamp(a.deadline_utc);started=time.time();state='completed'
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
