"""Eight-hour sequential campaign; decisions use development data only."""
from datetime import datetime,timezone
import argparse
import fcntl
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import threading
import traceback
import statistics

import numpy as np
import torch

from models import Teacher,Student,OFFICIAL_SOURCE,digest,parameter_digest
from train import load_split,train_stage,cache_targets,predict,metrics,write_json,log,utc

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
DEADLINE=1791165929.0 # 2026-10-05 02:05:29 UTC, including preparation.
TRAIN_DEADLINE=DEADLINE-600 # Reserve ten minutes for frozen evaluation/reporting.
STATUS=HERE/'status.json'


def update(**values):
    old=json.loads(STATUS.read_text()) if STATUS.exists() else {}
    old.update(values,updated_utc=utc(),deadline_utc=datetime.fromtimestamp(DEADLINE,timezone.utc).isoformat())
    write_json(STATUS,old)


def decide(key,reason,**values):
    path=HERE/'decisions.json';a=json.loads(path.read_text()) if path.exists() else []
    if not any(x['key']==key for x in a):
        a.append(dict(key=key,utc=utc(),reason=reason,**values));write_json(path,a)
    log('decision',key=key,reason=reason,**values)


def build(cfg):
    torch.manual_seed(cfg['seed'])
    if cfg['role']=='teacher':return Teacher(pretrained=cfg['pretrained'],freeze_bn=cfg['freeze_bn'],neck=cfg.get('neck',True))
    if cfg['kind']=='embedded':
        from representation_model import EmbeddedStudent
        if digest(HERE/'representation_model.py')!=cfg['representation_source_sha256']:
            raise ValueError('Input-representation model source changed')
        return EmbeddedStudent(cfg['embedding_init']=='public',feature_kd=bool(cfg['feature_weight']))
    return Student(cfg['kind'],feature_kd=bool(cfg['feature_weight']))


def config(name,role,seed=42,budget=1000,**changes):
    c=dict(name=name,role=role,seed=seed,budget=budget,kind='small',epochs=60 if role=='teacher' else 100,
           batch=64,lr=.004 if role=='teacher' else .001,weight_decay=0. if role=='teacher' else .0001,
           mode='layerwise' if role=='teacher' else 'standard',warmup_epochs=2,
           alpha=0.,tau=2.,feature_weight=0.,patience=0 if role=='teacher' else 20,
           pretrained=True,freeze_bn=True,neck=True)
    c.update(changes);return c


def evaluation_routes(selection):
    routes={}
    for section in ['main','followups','prefixes','representations','optimization','privileged','semi','prefix_representations','budget_teachers','volumes','prefix_semis','robustness']:
        for comparison,arms in selection.get(section,{}).items():
            tag='prefix'+comparison.split('_')[0].removeprefix('packet') if section in ['prefixes','privileged','prefix_representations','prefix_semis','robustness'] else 'original_full30'
            if tag not in ['original_full30','prefix5','prefix10','prefix30']:
                raise ValueError('Unknown evaluation input '+tag)
            for path in arms.values():
                if path in routes and routes[path]!=tag:raise ValueError('Model registered for incompatible test inputs')
                routes[path]=tag
    return routes


def development_recommendations(selection):
    """Prespecify economical candidates before any temporal test is prepared."""
    routes=evaluation_routes(selection);groups={}
    for section in ['main','followups','prefixes','representations','optimization','privileged','semi','prefix_representations','budget_teachers','volumes','prefix_semis']:
        for arms in selection.get(section,{}).values():
            for arm,name in arms.items():
                r=json.loads((Path(name)/'metrics.json').read_text());c=r['config']
                if c['role']!='student':continue
                key=(routes[name],c['budget'],arm)
                groups.setdefault(key,[]).append(dict(seed=c['seed'],path=name,
                    macro_f1=r['validation']['macro_f1'],parameters=r['inference_parameters']))
    candidates={}
    for (dataset,budget,arm),runs in groups.items():
        if len(runs)!=3 or {r['seed'] for r in runs}!={42,43,44}:continue
        if len({r['parameters'] for r in runs})!=1:raise ValueError('Candidate architecture differs across seeds')
        candidate=dict(dataset=dataset,budget=budget,arm=arm,parameters=runs[0]['parameters'],
            mean_development_macro_f1=statistics.mean(r['macro_f1'] for r in runs),runs=sorted(runs,key=lambda r:r['seed']))
        candidates.setdefault((dataset,budget),[]).append(candidate)
    selected=[]
    for key,items in sorted(candidates.items()):
        best=max(r['mean_development_macro_f1'] for r in items)
        eligible=[r for r in items if r['mean_development_macro_f1']>=best-.01]
        selected.append(min(eligible,key=lambda r:(r['parameters'],-r['mean_development_macro_f1'],r['arm'])))
    return selected


def preparation_binding(selection):
    base=json.loads((HERE/'data/manifest.json').read_text())
    if digest(HERE/'prepare.py')!=base['script_sha256']:raise ValueError('Original preparation source changed')
    if digest(Path(base['source']))!=base['source_sha256']:raise ValueError('Source dataset checksum changed')
    binding=dict(development_manifest_sha256=digest(HERE/'data/manifest.json'),source_sha256=base['source_sha256'])
    if selection.get('prefixes') or selection.get('privileged') or selection.get('prefix_representations') or selection.get('prefix_semis') or selection.get('robustness'):
        prefix=json.loads((HERE/'prefix_data/manifest.json').read_text())
        if digest(HERE/'prepare_prefix.py')!=prefix['script_sha256']:raise ValueError('Prefix preparation source changed')
        if prefix['base_manifest_sha256']!=binding['development_manifest_sha256']:raise ValueError('Prefix base manifest changed')
        binding['prefix_manifest_sha256']=digest(HERE/'prefix_data/manifest.json')
    return binding


class Campaign:
    def __init__(self):
        self.device=torch.device('mps');self.splits={};self.targets={}
        self.main=json.loads((HERE/'main_results.json').read_text()) if (HERE/'main_results.json').exists() else {}

    def data(self,seed,budget):
        key=(seed,budget)
        if key not in self.splits:
            self.splits[key]=tuple(load_split(HERE/'data'/f'seed{seed}_n{budget}_{role}.npz') for role in ['train','validation'])
        return self.splits[key]

    def fit(self,cfg,teacher_path=None):
        out=HERE/'results'/cfg['name'];tr,val=self.data(cfg['seed'],cfg['budget'])
        update(status='running',phase=self.phase,current_stage=cfg['name'],current_result=str(out),pid=os.getpid())
        target=None
        if teacher_path is not None:
            key=(str(teacher_path),cfg['seed'],cfg['budget'])
            if key not in self.targets:
                tc=json.loads((teacher_path/'metrics.json').read_text())['config'];t=build(tc)
                t.load_state_dict(torch.load(teacher_path/'best.pt',map_location='cpu',weights_only=True),strict=True)
                t.to(self.device).eval()
                self.targets[key]=cache_targets(HERE/'targets'/cfg['name'].split('_student')[0],t,tr,self.device,deadline=TRAIN_DEADLINE)
                t.cpu();del t;torch.mps.empty_cache()
            target=self.targets[key]
        r=train_stage(out,build(cfg),tr,val,cfg,self.device,TRAIN_DEADLINE,targets=target)
        if r['status']!='complete':raise TimeoutError('Campaign training deadline reached')
        return out,r

    def teacher_probe(self):
        self.phase='teacher_configuration'
        candidates=[dict(lr=.001,mode='standard',freeze_bn=True),dict(lr=.004,mode='layerwise',freeze_bn=True),
                    dict(lr=.01,mode='layerwise',freeze_bn=True),dict(lr=.004,mode='layerwise',freeze_bn=False)]
        results=[]
        for i,c in enumerate(candidates):
            path,r=self.fit(config(f'probe_teacher_{i}',role='teacher',**c));results.append((path,r))
        path,r=max(results,key=lambda x:(x[1]['validation']['accuracy'],x[1]['validation']['macro_f1'],-x[1]['validation']['cross_entropy']))
        settings={k:r['config'][k] for k in ['lr','mode','freeze_bn','neck','weight_decay','epochs','batch','warmup_epochs']}
        write_json(HERE/'teacher_selection.json',dict(settings=settings,path=str(path),validation=r['validation'],
            selection='Seed42 budget1000 February development accuracy; four prespecified candidates; no test used',
            tuning_budget_labels_per_class=1000,candidate_results=[dict(path=str(p),config=a['config'],validation=a['validation']) for p,a in results]))
        decide('teacher_selection','Use official transfer procedure with dataset-specific settings chosen on development data',path=str(path),settings=settings)
        return settings,path

    def main_comparisons(self,settings,selected_teacher):
        self.phase='matched_baselines'
        for budget in [1000,200,50]:
            for seed in [42,43,44]:
                prefix=f'seed{seed}_n{budget}'
                tpath=selected_teacher if (seed,budget)==(42,1000) else self.fit(config(prefix+'_teacher_pretrained','teacher',seed,budget,**settings))[0]
                scratch_path,_=self.fit(config(prefix+'_teacher_scratch_matched','teacher',seed,budget,pretrained=False,**settings))
                scratch_trainbn=None
                if settings['freeze_bn']:
                    alternative=dict(settings);alternative['freeze_bn']=False
                    scratch_trainbn=self.fit(config(prefix+'_teacher_scratch_trainbn','teacher',seed,budget,pretrained=False,**alternative))[0]
                arms=dict(teacher_pretrained=str(tpath),teacher_scratch_matched=str(scratch_path))
                if scratch_trainbn:arms['teacher_scratch_trainbn']=str(scratch_trainbn)
                for kind in ['small','width4']:
                    ce_path,ce=self.fit(config(prefix+f'_student_{kind}_CE','student',seed,budget,kind=kind))
                    kd_path,kd=self.fit(config(prefix+f'_student_{kind}_KD','student',seed,budget,kind=kind,alpha=.5,tau=2.),tpath)
                    if ce['binding']['initial_parameter_sha256']!=kd['binding']['initial_parameter_sha256']:
                        raise ValueError('CE/KD student initialization differs')
                    arms[kind+'_CE']=str(ce_path);arms[kind+'_KD']=str(kd_path)
                self.main[prefix]=arms;write_json(HERE/'main_results.json',self.main)
                log('comparison_complete',comparison=prefix,arms=arms)

    def student_followups(self):
        self.phase='adaptive_student_diagnostics';pilot=self.main['seed42_n1000'];tpath=Path(pilot['teacher_pretrained'])
        results={}
        for kind in ['small','width4']:
            ce=json.loads((Path(pilot[kind+'_CE'])/'metrics.json').read_text())
            kd=json.loads((Path(pilot[kind+'_KD'])/'metrics.json').read_text())
            gain=100*(kd['validation']['macro_f1']-ce['validation']['macro_f1'])
            proposals=[]
            if gain<.5:
                proposals=[dict(alpha=.2,tau=1.),dict(alpha=.5,tau=1.),dict(alpha=.2,tau=4.),dict(alpha=.5,tau=4.)]
                decide('kd_probe_'+kind,'Standard KD development gain is below 0.5pp; test a bounded alpha/temperature set',gain_pp=gain)
            else:decide('kd_probe_'+kind,'Standard KD already gains at least 0.5pp; prioritize replication instead of a larger grid',gain_pp=gain)
            trials=[(Path(pilot[kind+'_KD']),kd)]
            for i,params in enumerate(proposals):trials.append(self.fit(config(f'probe_student_{kind}_KD_{i}','student',kind=kind,**params),tpath))
            # Feature alignment is an explicit diagnostic when output KD falls short.
            if gain<.5:
                trials.append(self.fit(config(f'probe_student_{kind}_featureKD','student',kind=kind,alpha=.5,tau=2.,feature_weight=.1),tpath))
            chosen_path,chosen=max(trials,key=lambda x:(x[1]['validation']['macro_f1'],-x[1]['validation']['cross_entropy']))
            selected_params={k:chosen['config'][k] for k in ['alpha','tau','feature_weight','lr','epochs','batch','patience','weight_decay','warmup_epochs']}
            candidate_gain=100*(chosen['validation']['macro_f1']-ce['validation']['macro_f1'])
            decide('student_selection_'+kind,'Select follow-up only from February development; repeat the same setting at every budget/seed',
                   path=str(chosen_path),params=selected_params,pilot_gain_pp=candidate_gain)
            for budget in [1000,200,50]:
                for seed in [42,43,44]:
                    prefix=f'seed{seed}_n{budget}';teacher=Path(self.main[prefix]['teacher_pretrained'])
                    if (seed,budget)==(42,1000):path=chosen_path
                    elif selected_params['alpha']==.5 and selected_params['tau']==2. and selected_params['feature_weight']==0.:
                        path=Path(self.main[prefix][kind+'_KD'])
                    else:path=self.fit(config(prefix+f'_student_{kind}_selectedKD','student',seed,budget,kind=kind,**selected_params),teacher)[0]
                    results.setdefault(prefix,{})[kind+'_selectedKD']=str(path)
            write_json(HERE/'followup_results.json',results)
        # A residual student directly probes whether the continuous-input plain
        # CNN, rather than teacher quality alone, limits the retained knowledge.
        ce_path,ce=self.fit(config('probe_student_residual_CE','student',kind='residual'))
        kd_path,kd=self.fit(config('probe_student_residual_KD','student',kind='residual',alpha=.5,tau=2.),tpath)
        standard=json.loads((Path(pilot['small_CE'])/'metrics.json').read_text())
        residual_gain=100*(max(ce['validation']['macro_f1'],kd['validation']['macro_f1'])-standard['validation']['macro_f1'])
        if residual_gain>=.5:
            decide('residual_replication','Residual student improves the seed42 development result by at least 0.5pp; repeat both CE and KD controls',gain_pp=residual_gain)
            for budget in [1000,200,50]:
                for seed in [42,43,44]:
                    prefix=f'seed{seed}_n{budget}';teacher=Path(self.main[prefix]['teacher_pretrained'])
                    for method in ['CE','KD']:
                        path=(ce_path if method=='CE' else kd_path) if (seed,budget)==(42,1000) else self.fit(
                            config(prefix+f'_student_residual_{method}','student',seed,budget,kind='residual',alpha=.5 if method=='KD' else 0.),teacher if method=='KD' else None)[0]
                        results.setdefault(prefix,{})['residual_'+method]=str(path)
                    write_json(HERE/'followup_results.json',results)
        else:decide('residual_replication','Residual architecture has less than 0.5pp pilot gain; preserve the pilot and stop its expensive replication',gain_pp=residual_gain)
        return results

    def summarize(self):
        rows=[]
        for path in sorted((HERE/'results').glob('*/metrics.json')):
            r=json.loads(path.read_text());c=r['config']
            rows.append(dict(name=r['name'],seed=c['seed'],budget=c['budget'],kind=c['kind'],role=c['role'],
                macro_f1=r['validation']['macro_f1'],accuracy=r['validation']['accuracy'],seconds=r['training_seconds'],
                parameters=r['inference_parameters'],path=str(path.parent)))
        write_json(HERE/'summary.json',dict(status='development_phase_complete',rows=rows,main=self.main,
            limitations=['February selected checkpoints/settings; single pilot choices have selection bias',
                         'Class/data changes mean scores are not directly comparable to the previous 20-class experiment',
                         'Official transfer components are reused; this does not reproduce the original paper dataset/score',
                         'MPS FP32 with CPU FP64 stable GeM; repeats are not bitwise deterministic']))

    def evaluate(self):
        if time.time()>=DEADLINE:return False
        self.phase='frozen_temporal_evaluation'
        frozen=HERE/'frozen_selection.json'
        if not frozen.exists():
            selection=dict(main=self.main,frozen_utc=utc(),
                rule='All registered comparators on their matching temporal input cohorts; no selection from March')
            for key,file in [('followups','followup_results.json'),('prefixes','prefix_results.json'),('representations','representation_results.json'),('optimization','optimization_results.json'),('privileged','privileged_results.json'),('semi','semi_results.json'),('prefix_representations','prefix_representation_results.json'),('budget_teachers','budget_teacher_results.json'),('volumes','volume_results.json'),('prefix_semis','prefix_semi_results.json'),('robustness','robustness_results.json')]:
                selection[key]=json.loads((HERE/file).read_text()) if (HERE/file).exists() else {}
            selection['checkpoints']={}
            for name,tag in evaluation_routes(selection).items():
                p=Path(name);r=json.loads((p/'metrics.json').read_text());expected=r['artifacts']['best.pt']
                if digest(p/'best.pt')!=expected:raise ValueError('Selected checkpoint changed '+name)
                selection['checkpoints'][name]=dict(best_sha256=expected,metrics_sha256=digest(p/'metrics.json'),dataset=tag)
            selection['development_recommendations']=development_recommendations(selection)
            selection['candidate_rule']='For each input cohort/budget, smallest student within 1pp of best three-seed development mean; no temporal-test selection'
            selection['preparation']=preparation_binding(selection)
            write_json(frozen,selection)
        selection=json.loads(frozen.read_text());freeze_sha=digest(frozen)
        self.main=selection['main'];routes=evaluation_routes(selection);tests={};evaluations={}
        for tag in sorted(set(routes.values())):
            is_prefix=tag.startswith('prefix');directory=HERE/('prefix_data' if is_prefix else 'data')
            manifest=directory/'test_manifest.json'
            if not manifest.exists():
                remaining=DEADLINE-time.time()
                if remaining<=0:return False
                script='prepare_prefix.py' if is_prefix else 'prepare.py'
                try:subprocess.run([str(ROOT/'research/2026-09-22_plan_support/data/.venv/bin/python'),str(HERE/script),'--test'],check=True,timeout=remaining)
                except subprocess.TimeoutExpired:return False
            if time.time()>=DEADLINE:return False
            meta=json.loads(manifest.read_text())
            if meta.get('frozen_sha256',meta.get('frozen_selection_sha256'))!=freeze_sha:
                raise ValueError('Test data was prepared against a different frozen selection')
            filename=f'packet{tag.removeprefix("prefix")}_test_march.npz' if is_prefix else 'test_march.npz'
            artifact=meta['artifacts'][filename] if is_prefix else meta['artifact']
            if digest(directory/filename)!=artifact['sha256']:raise ValueError('Temporal input artifact changed')
            tests[tag]=load_split(directory/filename)
        for name,tag in sorted(routes.items()):
            if time.time()>=DEADLINE:break
            p=Path(name);r=json.loads((p/'metrics.json').read_text());out=p/'test_march.json';test=tests[tag]
            expected=selection.get('checkpoints',{}).get(name,{}).get('best_sha256',r['artifacts']['best.pt'])
            if digest(p/'best.pt')!=expected:raise ValueError('Frozen checkpoint changed '+name)
            pinned_metrics=selection.get('checkpoints',{}).get(name,{}).get('metrics_sha256')
            if pinned_metrics and digest(p/'metrics.json')!=pinned_metrics:raise ValueError('Frozen configuration changed '+name)
            binding=dict(test_sha256=test['source_sha256'],model_sha256=expected,frozen_selection_sha256=freeze_sha,dataset=tag)
            if out.exists():
                cached=json.loads(out.read_text())
                if any(cached.get(k)!=v for k,v in binding.items()):raise ValueError('Cached evaluation binding differs')
                evaluations[name]=cached;continue
            m=build(r['config']);m.load_state_dict(torch.load(p/'best.pt',map_location='cpu',weights_only=True),strict=True);m.to(self.device)
            try:z=predict(m,test['x'],self.device,deadline=DEADLINE)
            except TimeoutError:break
            v=metrics(test['y'],z)
            np.savez_compressed(p/'test_march_predictions.npz',logits=z.numpy(),y=test['y'],id=test['id'],date=test['date'])
            e=dict(status='evaluated',**binding,metrics=v,scope='Temporal holdout from this campaign')
            write_json(out,e);evaluations[name]=e;m.cpu();del m;torch.mps.empty_cache()
        write_json(HERE/'temporal_evaluation.json',dict(status='complete' if len(evaluations)==len(routes) else 'deadline',
                  evaluated=len(evaluations),requested=len(routes),results=evaluations))
        return len(evaluations)==len(routes)


def main(finalize=False):
    if not finalize and (HERE/'frozen_selection.json').exists():raise RuntimeError('Selection is frozen; no further tuning is allowed')
    if time.time()>=DEADLINE:
        update(status='evaluation_deadline' if finalize else 'training_deadline',phase='deadline',current_stage=None);return
    HERE.mkdir(exist_ok=True);lock=(HERE/'campaign.lock').open('a+')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:raise SystemExit('Another campaign trainer already holds the lock')
    lock.seek(0);lock.truncate();lock.write(str(os.getpid()));lock.flush()
    if not torch.backends.mps.is_available():raise RuntimeError('Mac GPU unavailable; launch outside the restricted sandbox')
    torch.set_num_threads(2);awake=subprocess.Popen(['/usr/bin/caffeinate','-i','-w',str(os.getpid())])
    def hard_stop():
        write_json(HERE/'deadline_expired.json',dict(status='hard_deadline',utc=utc(),pid=os.getpid(),
            recovery='Atomic last.pt contains the last committed epoch and its selected best state'))
        os._exit(124)
    watchdog=threading.Timer(max(0,DEADLINE-time.time()),hard_stop);watchdog.daemon=True;watchdog.start()
    update(status='running',pid=os.getpid(),started_utc=utc(),phase='starting',
        versions={n:importlib.metadata.version(n) for n in ['torch','numpy','cesnet-models','scikit-learn']},
        official_optimizer_source_sha256=digest(OFFICIAL_SOURCE),official_commit='5a8aa0fc022668a991148ce0576354eaa2a775f7')
    campaign=Campaign()
    try:
        if finalize:
            complete=campaign.evaluate();campaign.summarize()
            update(status='complete' if complete else 'evaluation_deadline',phase='complete' if complete else 'incomplete_evaluation',finished_utc=utc(),current_stage=None)
        else:
            settings,tpath=campaign.teacher_probe();campaign.main_comparisons(settings,tpath)
            campaign.student_followups();campaign.summarize()
            update(status='development_phase_complete',phase='awaiting_next_decision',finished_phase_utc=utc(),current_stage=None)
            log('phase_complete',remaining_seconds=max(0,TRAIN_DEADLINE-time.time()),
                next='Inspect replicated results, run only justified follow-ups before freezing March evaluation')
    except TimeoutError:
        campaign.summarize();update(status='training_deadline',phase='needs_frozen_evaluation',current_stage=None)
    except BaseException as error:
        update(status='failed',error=repr(error),traceback=traceback.format_exc(),current_stage=None);raise
    finally:
        watchdog.cancel()
        if awake.poll() is None:awake.terminate();awake.wait(timeout=5)
        lock.close()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--finalize',action='store_true');a=p.parse_args();main(a.finalize)
