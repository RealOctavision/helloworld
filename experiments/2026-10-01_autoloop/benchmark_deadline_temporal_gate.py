"""Measured CPU cost of the fixed entropy gate and conditional temporal classifier."""
import argparse,json,os,platform,resource,shutil,subprocess,sys,time
from pathlib import Path
import numpy as np
import torch
import runner
import generalization_lab as g
from benchmark_deadline_current import batch_indices
from run_deadline_latency_budget import cropped
from run_deadline_score_probe import ranking_scores
from run_frozen_rejector import read_npz
from run_deadline_teacher_ensemble import ANCHORS

LOCAL=Path(__file__).resolve().parent;ROOT=LOCAL/'current_runtime_results';OUT=ROOT/'deadline_temporal_gate_cpu_cost'
READ=lambda p:json.loads(p.read_text())
SHA=lambda p:runner.legacy.digest(p)
NEW_SHA='7306a68f532cc3e7209035e169b85fa2e4d06117a2ba3dd1a7ded95ff929b47d'


def pool_indices(y,composition):
    rng=np.random.default_rng(20261002)
    known=rng.permutation(np.flatnonzero(y>=0));unknown=rng.permutation(np.flatnonzero(y<0))
    indices=known[:512] if composition=='known' else np.r_[known[:256],unknown[:256]]
    rng.shuffle(indices);assert len(indices)==len(np.unique(indices))==512
    assert (y[indices]>=0).sum()==(512 if composition=='known' else 256)
    return indices


def predict(old,new,x,temperature,threshold,handoff_threshold=None):
    logits=old(x);score=ranking_scores(logits,temperature)['entropy'];accepted=score>=threshold
    pred=np.full(len(x),-1,np.int64);second_rows=0
    handoff=np.zeros(len(x),bool) if new is None else accepted
    if handoff_threshold is not None:
        assert new is not None and handoff_threshold>=threshold
        handoff=accepted&(score<=handoff_threshold)
    if new is None or handoff_threshold is not None:pred[accepted]=logits.argmax(1).numpy()[accepted]
    if handoff.any():
        second_rows=int(handoff.sum());pred[handoff]=new(x[torch.from_numpy(handoff)]).argmax(1).numpy()
    return pred,score,accepted,second_rows,handoff


def prepare():
    OUT.mkdir(exist_ok=False)
    gate=READ(ROOT/'deadline_temporal_existing_gate_readout/summary.json');receipt=READ(LOCAL/'deadline_temporal_existing_gate_backup_manifest.json')
    assert SHA(ROOT/'deadline_temporal_existing_gate_readout/summary.json')==receipt['files']['current_runtime_results/deadline_temporal_existing_gate_readout/summary.json']['sha256']
    old_study=READ(ROOT/'deadline500_entropy_control/seed42/summary.json');new_study=READ(ROOT/'deadline_temporal_mixture_pilot/summary.json')
    assert old_study['checkpoint_sha256']==ANCHORS[42] and new_study['record']['checkpoint_sha256']==NEW_SHA
    runs=dict(original=ROOT/'scaled_size_mixture/seed42/mix25/runs/seed42_n5000/Deadline_teacher_1000ms',temporal=ROOT/Path(new_study['run_dir']).relative_to('/content/quic_autoloop_20261001'))
    expected=dict(original=ANCHORS[42],temporal=NEW_SHA);refs={}
    for role,run in runs.items():
        assert SHA(run/'best.pt')==expected[role]
        refs[role]=dict(run_dir=str(run.resolve()),checkpoint_sha256=expected[role],checkpoint_bytes=(run/'best.pt').stat().st_size)
    cases=[]
    for cohort in ['202505','QUIC22_Week47']:
        row=next(r for r in gate['rows'] if r['seed']==42 and r['cohort']==cohort)
        rawpath=ROOT/'cross_period_quic22/cohort_raw.npz' if cohort=='QUIC22_Week47' else LOCAL/f'evaluation/open_set_{cohort}.npz'
        assert SHA(rawpath)==row['cohort_sha256'];raw=read_npz(rawpath)
        op=ROOT/f'deadline500_entropy_control/seed42/{cohort}_predictions.npz';np_=ROOT/f'deadline_temporal_mixture_pilot/{cohort}_500_predictions.npz'
        assert SHA(op)==row['source_predictions'][str(op.relative_to(ROOT))] and SHA(np_)==row['source_predictions'][str(np_.relative_to(ROOT))]
        old,new=read_npz(op),read_npz(np_);assert all(np.array_equal(a[k],raw[k]) for a in [old,new] for k in ['id','y'])
        for composition in ['known','half']:
            indices=pool_indices(raw['y'],composition);name=cohort+'_'+composition;path=OUT/(name+'_pool.npz')
            accepted=old['entropy'][indices]>=old_study['calibration']['thresholds']['entropy']
            np.savez_compressed(path,X=raw['X'][indices],id=raw['id'][indices],y=raw['y'][indices],source_indices=indices,entropy=old['entropy'][indices],accepted=accepted,original_pred=np.where(accepted,old['pred'][indices],-1),cascade_pred=np.where(accepted,new['pred'][indices],-1))
            cases.append(dict(name=name,cohort=cohort,composition=composition,pool_sha256=SHA(path),source_cohort_sha256=row['cohort_sha256'],source_predictions_sha256=row['source_predictions'],acceptance=float(accepted.mean()),rows=512))
    plan=dict(status='prepared',seed=42,models=refs,cases=cases,calibration=old_study['calibration'],source_readout_sha256=SHA(ROOT/'deadline_temporal_existing_gate_readout/summary.json'),
        batches=[1,64],policies=['original','cascade'],fresh_processes=4,timing_conditions=16,threads=1,interop_threads=1,precision='FP32',nnpack_enabled=False,
        batch1=dict(warmups=64,samples=512),batch64=dict(warmups=16,samples=64),new_fits=0,new_calibration_fits=0,
        policy='500ms crop+clip+tensor; existingranking_scores helper andfixedFebruary entropy threshold. Cascade packsacceptedrows andrunsnewteacher onlythere; rejectedoutputclass is-1. AuxiliaryMSP/margin calculations inreusedscorehelper areincluded.',
        scope='LocalMac, fixedseed42 checkpoints, naturalrandom known512 or256known+256outside percohort; allpolicies useidenticalpools. Excludes packetwaiting,capture,I/O/modelloading andserialization. Timing is nottargetdevice deployment throughput. PeakRSS iswholeprocess, notmodel-only memory.',
        source_sha256={Path(p).name:SHA(p) for p in [__file__,runner.__file__,runner.legacy.__file__,g.__file__,__import__('teacher_lab').__file__,__import__('run_deadline_latency_budget').__file__,__import__('run_deadline_score_probe').__file__,__import__('benchmark_deadline_current').__file__]})
    runner.atomic_json(OUT/'plan.json',plan);return plan


def prepare_selective():
    OUT.mkdir(exist_ok=False)
    olddir=ROOT/'deadline_temporal_gate_cpu_cost';oldpath=olddir/'summary.json'
    receipt=READ(LOCAL/'deadline_temporal_gate_cpu_cost_backup_manifest.json')
    assert SHA(oldpath)==receipt['files'][str(oldpath.relative_to(LOCAL))]['sha256']
    previous=READ(oldpath);assert previous['status']=='stage_complete';plan=previous['plan']
    for name,digest in plan['source_sha256'].items():
        if name!=Path(__file__).name:assert SHA(LOCAL/name)==digest
    path=ROOT/'deadline_temporal_selective_route_readout/summary.json'
    receipt=READ(LOCAL/'deadline_temporal_selective_route_backup_manifest.json')
    assert SHA(path)==receipt['files'][str(path.relative_to(LOCAL))]['sha256']
    routing=READ(path);assert routing['status']=='stage_complete'
    calibration=routing['plan']['calibrations']['42']
    assert calibration['accept_threshold']==plan['calibration']['thresholds']['entropy'] and calibration['temperature']==plan['calibration']['temperature']
    upper=next(b['handoff_threshold'] for b in calibration['budgets'] if b['quantile']==.3)
    for case in plan['cases']:
        pool=olddir/(case['name']+'_pool.npz');assert SHA(pool)==case['pool_sha256']
        shutil.copyfile(pool,OUT/pool.name);data=read_npz(pool)
        case['q30_handoff_fraction']=float((data['accepted']&(data['entropy']<=upper)).mean())
    for ref in plan['models'].values():assert SHA(Path(ref['run_dir'])/'best.pt')==ref['checkpoint_sha256']
    plan.update(policies=['original','q30','cascade'],fresh_processes=6,timing_conditions=24,handoff_threshold=upper,handoff_quantile=.3,
        source_cpu_summary_sha256=SHA(oldpath),source_routing_summary_sha256=SHA(path),
        policy='Original frozenentropy gate for allroles. q30 sendsacceptedrows withscore<=fixedFebruaryq30 totemporalmodel, keepsoriginalclass forotheracceptedrows. Cascade sendsallacceptedrows. Rejectedclass -1. Crop/clip/tensor/scorehelper/packing included; maskscheckedexactly againstsavedA100 scores.')
    plan['source_sha256'][Path(__file__).name]=SHA(Path(__file__))
    runner.atomic_json(OUT/'plan.json',plan);return plan


def child(role,batch):
    torch.set_num_threads(1);torch.set_num_interop_threads(1);plan=READ(OUT/'plan.json')
    before_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss;models=[]
    for name in (['original'] if role=='original' else ['original','temporal']):
        ref=plan['models'][name];run=Path(ref['run_dir']);model,config,record=g.load_run(run.parents[2],run,'cpu')
        assert record['checkpoint_sha256']==ref['checkpoint_sha256'] and config['drop'] is None
        models.append(model.requires_grad_(False))
    old=models[0];new=None if role=='original' else models[1];t=plan['calibration']['temperature'];th=plan['calibration']['thresholds']['entropy']
    upper=plan['handoff_threshold'] if role=='q30' else None
    parity=[];pools={}
    with torch.inference_mode():
        for case in plan['cases']:
            path=OUT/(case['name']+'_pool.npz');assert SHA(path)==case['pool_sha256'];data=read_npz(path);pools[case['name']]=data
            pred=[];score=[];accepted=[];handoff=[]
            for start in range(0,512,batch):
                result=predict(old,new,torch.from_numpy(runner.clip(cropped(data['X'][start:start+batch],500))),t,th,upper)
                pred.extend(result[0]);score.extend(result[1]);accepted.extend(result[2]);handoff.extend(result[4])
            expected_handoff=np.zeros(512,bool) if role=='original' else data['accepted']
            if role=='q30':expected_handoff=expected_handoff&(data['entropy']<=upper)
            expected_pred=np.where(expected_handoff,data['cascade_pred'],data['original_pred'])
            assert np.array_equal(pred,expected_pred),f'CPU/A100class mismatch: {role}/{batch}/{case["name"]}'
            assert np.array_equal(accepted,data['accepted']),f'CPU/A100gate mismatch: {role}/{batch}/{case["name"]}'
            assert np.array_equal(handoff,expected_handoff),f'CPU/A100handoff mismatch: {role}/{batch}/{case["name"]}'
            np.testing.assert_allclose(score,data['entropy'],atol=2e-6,rtol=2e-5)
            parity.append(dict(case=case['name'],rows=512,labels_exact=True,acceptance_exact=True,handoff_exact=True,max_entropy_abs_error=float(np.max(np.abs(np.asarray(score)-data['entropy'])))))
    results=[];warmups,samples=(64,512) if batch==1 else (16,64)
    with torch.inference_mode():
        for case in plan['cases']:
            data=pools[case['name']];prep=[];inference=[];total=[];second=[]
            for i in range(warmups+samples):
                raw=data['X'][batch_indices(i,batch,512)];start=time.perf_counter_ns()
                x=torch.from_numpy(runner.clip(cropped(raw,500)));prepared=time.perf_counter_ns();result=predict(old,new,x,t,th,upper);finish=time.perf_counter_ns()
                if i>=warmups:prep.append((prepared-start)/1e6);inference.append((finish-prepared)/1e6);total.append((finish-start)/1e6);second.append(result[3])
            if role=='cascade':assert np.mean(second)/batch==case['acceptance']
            elif role=='q30':assert np.mean(second)/batch==case['q30_handoff_fraction']
            else:assert not any(second)
            pct=lambda v:dict(p50_ms=float(np.percentile(v,50)),p95_ms=float(np.percentile(v,95)))
            name=f'{role}_b{batch}_{case["name"]}';path=OUT/(name+'_timings.npz');np.savez_compressed(path,preprocessing_ms=prep,inference_ms=inference,total_ms=total,second_model_rows=second)
            row=dict(role=role,batch=batch,case=case['name'],preprocessing=pct(prep),inference=pct(inference),total=pct(total),mean_total_ms=float(np.mean(total)),flows_per_second=batch*1000/float(np.mean(total)),second_model_rows_per_batch=float(np.mean(second)),flow_equivalent_model_calls=1+float(np.mean(second))/batch,measurements=samples,warmups=warmups,timings_sha256=SHA(path))
            results.append(row);print('TEMPORAL_GATE_CPU_CASE',json.dumps(row),flush=True)
    for name,ref in plan['models'].items():assert SHA(Path(ref['run_dir'])/'best.pt')==ref['checkpoint_sha256']
    unit=1024**2 if sys.platform=='darwin' else 1024
    record=dict(role=role,batch=batch,results=results,parity=parity,peak_process_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/unit,pre_model_peak_rss_mib=before_rss/unit,loaded_parameters=sum(p.numel() for model in models for p in model.parameters()),checkpoint_bytes=sum(plan['models'][name]['checkpoint_bytes'] for name in (['original'] if role=='original' else ['original','temporal'])),platform=platform.platform(),torch_version=torch.__version__,numpy_version=np.__version__)
    runner.atomic_json(OUT/f'{role}_b{batch}.json',record)


def main(selective=False):
    plan=prepare_selective() if selective else prepare();records=[]
    order=[(1,['original','q30','cascade']),(64,['cascade','q30','original'])] if selective else [(1,['original','cascade']),(64,['cascade','original'])]
    for batch,roles in order:
        for role in roles:
            runner.atomic_json(OUT/'progress.json',dict(status='running',role=role,batch=batch,completed=len(records)))
            command=[sys.executable,str(Path(__file__).resolve()),'--role',role,'--batch',str(batch)]
            if selective:command.append('--selective')
            process=subprocess.run(command,env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1'),text=True,capture_output=True)
            (OUT/f'{role}_b{batch}.log').write_text(process.stdout+process.stderr);assert process.returncode==0,process.stderr
            record=READ(OUT/f'{role}_b{batch}.json');records.append(record);print('TEMPORAL_GATE_CPU_WORKER',role,batch,'complete',flush=True)
    rows=[v for record in records for v in record['results']];assert len(rows)==plan['timing_conditions'] and len({(r['platform'],r['torch_version'],r['numpy_version']) for r in records})==1
    pairs=[]
    for batch in [1,64]:
        for case in plan['cases']:
            for role in plan['policies'][1:]:
                a=next(r for r in rows if r['case']==case['name'] and r['batch']==batch and r['role']=='original');b=next(r for r in rows if r['case']==case['name'] and r['batch']==batch and r['role']==role)
                pairs.append(dict(batch=batch,case=case['name'],policy=role,original_mean_ms=a['mean_total_ms'],candidate_mean_ms=b['mean_total_ms'],mean_time_ratio=b['mean_total_ms']/a['mean_total_ms'],original_p95_ms=a['total']['p95_ms'],candidate_p95_ms=b['total']['p95_ms'],original_flows_per_second=a['flows_per_second'],candidate_flows_per_second=b['flows_per_second']))
    runner.atomic_json(OUT/'summary.json',dict(status='stage_complete',plan=plan,records=records,rows=rows,paired=pairs));runner.atomic_json(OUT/'progress.json',dict(status='stage_complete',completed=len(records)));print('TEMPORAL_GATE_CPU_COMPLETE',len(rows),flush=True)


def self_check():
    y=np.r_[np.zeros(1000,int),-np.ones(1000,int)]
    for mode in ['known','half']:assert np.array_equal(pool_indices(y,mode),pool_indices(y,mode))
    class Toy(torch.nn.Module):
        def __init__(self,label):super().__init__();self.label=label;self.rows=[]
        def forward(self,x):
            self.rows.append(len(x));v=torch.zeros((len(x),20));v[:,self.label]=x[:,0,0]*20;return v
    old,new=Toy(0),Toy(1);x=torch.zeros((3,3,30));x[:,0,0]=torch.tensor([1.,0.,1.])
    with torch.inference_mode():
        a=predict(old,None,x,1.,.5);b=predict(old,new,x,1.,.5);assert a[0].tolist()==[0,-1,0] and b[0].tolist()==[1,-1,1] and b[3]==2 and new.rows==[2]
        c=predict(old,new,torch.zeros_like(x),1.,.5);assert c[3]==0 and new.rows==[2] and c[0].tolist()==[-1,-1,-1]
        x[:,0,0]=torch.tensor([.2,0.,1.]);scores=ranking_scores(old(x),1.)['entropy'];boundary=float(scores[0]);assert 0<boundary<scores[2]
        d=predict(old,new,x,1.,boundary,boundary);assert d[0].tolist()==[1,-1,0] and d[3]==1 and d[4].tolist()==[True,False,False] and new.rows==[2,1]
        e=predict(old,new,x[[2]],1.,boundary,boundary);assert e[0].tolist()==[0] and e[3]==0 and new.rows==[2,1]
    print('PASS: fixedpools, packedconditionalrows, inclusiveboundary, originalfallback, rejection, zero-handoff skipssecondmodel')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--role',choices=['original','q30','cascade']);p.add_argument('--batch',type=int,choices=[1,64]);p.add_argument('--self-check',action='store_true');p.add_argument('--selective',action='store_true');a=p.parse_args()
    if a.selective:OUT=ROOT/'deadline_temporal_selective_cpu_cost'
    if a.role=='q30' and not a.selective:p.error('q30 requires --selective')
    if a.self_check:self_check()
    elif a.role:
        assert a.batch
        with torch.backends.nnpack.flags(enabled=False):child(a.role,a.batch)
    else:main(a.selective)
