"""Teacher-labelled January inputs versus an equal-step supervised control."""
import json
import os
from pathlib import Path
import numpy as np
import torch
import campaign
from campaign import Campaign as BaseCampaign,HERE,config,decide,digest,build,update,TRAIN_DEADLINE
from models import prepare_inputs
from train import load_split,predict,train_stage,write_json,log,utc,CLASSES

INITIALIZATION={50:'public',200:'public',1000:'random'}
ROWS_PER_CLASS=1600


def select_rows(pool_ids,known,pred,per_class,seed,pseudo):
    """No pool ground truth is accepted: extras use teacher argmax alone."""
    order=np.argsort(pool_ids);pos=np.searchsorted(pool_ids[order],known['id'])
    if (pos>=len(order)).any() or not np.array_equal(pool_ids[order[np.minimum(pos,len(order)-1)]],known['id']):
        raise ValueError('Labelled ID absent from January pool')
    labelled=order[pos]
    if len(np.unique(pool_ids))!=len(pool_ids) or len(np.unique(labelled))!=len(labelled):
        raise ValueError('Repeated source ID')
    rng=np.random.default_rng(seed);rows=[];labels=[];origins=[]
    eligible=np.ones(len(pool_ids),dtype=bool);eligible[labelled]=False
    if pseudo:
        rows.extend(labelled.tolist());labels.extend(known['y'].tolist());origins.extend([True]*len(labelled))
    for c in range(6):
        source=labelled[known['y']==c]
        if len(source)==0 or len(source)>per_class:raise ValueError('Invalid labelled class support')
        if pseudo:
            n=per_class-len(source);candidates=np.flatnonzero(eligible & (pred==c))
            if len(candidates)<n:raise ValueError(f'Insufficient teacher-predicted class {c}: {len(candidates)} < {n}')
            chosen=rng.choice(candidates,n,replace=False)
        else:
            chosen=np.resize(rng.permutation(source),per_class)
        rows.extend(chosen.tolist());labels.extend([c]*len(chosen));origins.extend([not pseudo]*len(chosen))
    return np.asarray(rows,dtype=np.int64),np.asarray(labels,dtype=np.int64),np.asarray(origins,dtype=bool)


def save_npz(path,**arrays):
    temp=path.with_suffix('.tmp.npz');np.savez_compressed(temp,**arrays);temp.replace(path)


class SemiCampaign(BaseCampaign):
    def __init__(self):
        super().__init__();self.original=self.main;self.done=False;self.replicate=None;self.expected_rows=8
        f=HERE/'semi_results.json';self.main=json.loads(f.read_text()) if f.exists() else {}
        self.mixtures={};self.pool_targets={};self.pool=None

    def teacher_probe(self):
        self.phase='additional_teacher_labelled_inputs'
        decide('semi_data_protocol','Lookup students improve substantially, but stronger privileged-input teachers did not close the early-input gap; isolate more teacher-labelled examples from more optimizer updates',
            initialization=INITIALIZATION,arms=['embedded_supervised_CE','embedded_supervised_KD','embedded_pseudo_CE','embedded_pseudo_KD'],
            controls='9600 rows, batch64, 50epochs, warmup1, patience0, 7500updates, equal initialization and unchanged February development split',
            pseudo_selection='Uniform within teacher-predicted class; exclude current labelled training IDs; retain their manual labels once; never read pool y',
            supervised_control='Repeat only original labelled inputs to the same row and optimizer-step count',
            pilot='Seed42 budgets50/1000; repeat three seeds/all budgets if either same-method input-regime difference reaches 0.5pp in absolute development macro F1',
            limitation='Benchmark labels already defined the source six classes; current-model unlabelled extras are not globally unseen labels or strict total-label-cost savings')
        return None,None

    def full_targets(self,seed,budget,teacher):
        key=(seed,budget)
        source=HERE/'data/pool_train.npz';pool_sha=digest(source)
        if self.pool is None:
            manifest=json.loads((HERE/'data/manifest.json').read_text())
            if manifest['artifacts'][source.name]['sha256']!=pool_sha:raise ValueError('January pool changed')
            with np.load(source,allow_pickle=False) as a:
                self.pool={k:a[k].copy() for k in ['X','id','date','hash']}
            if not np.all(np.char.startswith(self.pool['date'],'202501')):raise ValueError('Extra inputs must be January only')
        result=json.loads((teacher/'metrics.json').read_text());teacher_sha=result['artifacts']['best.pt']
        if digest(teacher/'best.pt')!=teacher_sha:raise ValueError('Teacher checkpoint changed')
        if key in self.pool_targets:return self.pool_targets[key]
        directory=HERE/'semi_data'/f'seed{seed}_n{budget}';directory.mkdir(parents=True,exist_ok=True)
        path=directory/'pool_logits.npz';meta=directory/'pool_logits.json'
        binding=dict(pool_sha256=pool_sha,teacher_checkpoint_sha256=teacher_sha,teacher=str(teacher),classes=CLASSES)
        if path.exists() and meta.exists():
            info=json.loads(meta.read_text())
            if info['binding']!=binding or info['sha256']!=digest(path):raise ValueError('Full-pool target binding changed')
        else:
            update(status='running',phase=self.phase,current_stage=f'semi_seed{seed}_n{budget}_pool_targets',pid=os.getpid())
            model=build(result['config']);model.load_state_dict(torch.load(teacher/'best.pt',map_location='cpu',weights_only=True),strict=True)
            model.to(self.device).eval()
            z=predict(model,prepare_inputs(self.pool['X']),self.device,deadline=TRAIN_DEADLINE)
            save_npz(path,logits=z.numpy(),id=self.pool['id'])
            write_json(meta,dict(binding=binding,sha256=digest(path),scope='January input-only cache; no stored ground-truth labels used'))
            model.cpu();del model;torch.mps.empty_cache()
        with np.load(path,allow_pickle=False) as a:
            if not np.array_equal(a['id'],self.pool['id']):raise ValueError('Full-pool target row order differs')
            logits=a['logits'].copy()
        if logits.shape!=(len(self.pool['id']),6) or not np.isfinite(logits).all():raise ValueError('Invalid full-pool logits')
        self.pool_targets[key]=dict(logits=logits,sha256=digest(path),binding=binding)
        return self.pool_targets[key]

    def prepare_group(self,seed,budget,teacher):
        target=self.full_targets(seed,budget,teacher);pool=self.pool
        known_path=HERE/'data'/f'seed{seed}_n{budget}_train.npz'
        teacher_result=json.loads((teacher/'metrics.json').read_text())
        if teacher_result['binding']['train_sha256']!=digest(known_path):raise ValueError('Teacher and student manual labels differ')
        with np.load(known_path,allow_pickle=False) as a:known={k:a[k].copy() for k in a.files}
        val=load_split(HERE/'data'/f'seed{seed}_n{budget}_validation.npz')
        pred=target['logits'].argmax(1);directory=HERE/'semi_data'/f'seed{seed}_n{budget}'
        for regime in ['supervised','pseudo']:
            rows,y,origin=select_rows(pool['id'],known,pred,ROWS_PER_CLASS,seed,regime=='pseudo')
            # The known rows used for ground truth must map to the same raw inputs.
            by_id={int(i):j for j,i in enumerate(pool['id'])}
            if not np.array_equal(pool['X'][[by_id[int(i)] for i in known['id']]],known['X']):
                raise ValueError('Known input/source ID mapping changed')
            path=directory/(regime+'_train.npz');meta=directory/(regime+'_train.json')
            binding=dict(regime=regime,seed=seed,budget=budget,rows_per_class=ROWS_PER_CLASS,
                known_train_sha256=digest(known_path),pool_sha256=target['binding']['pool_sha256'],pool_logits_sha256=target['sha256'],
                preparation_source_sha256=digest(HERE/'semi_campaign.py'))
            if path.exists() and meta.exists():
                info=json.loads(meta.read_text())
                if info['binding']!=binding or info['sha256']!=digest(path):raise ValueError('Mixture input binding changed')
            else:
                save_npz(path,X=pool['X'][rows],y=y,id=np.arange(len(rows),dtype=np.uint32),
                    source_id=pool['id'][rows],source_index=rows,label_origin=origin.astype(np.uint8),date=pool['date'][rows],hash=pool['hash'][rows])
                write_json(meta,dict(binding=binding,sha256=digest(path),rows=len(rows),
                    original_labelled_unique_inputs=len(known['id']),unique_source_inputs=len(np.unique(rows)),
                    ground_truth_occurrences=int(origin.sum()),teacher_labelled_occurrences=int((~origin).sum()),
                    predicted_pool_class_counts=np.bincount(pred,minlength=6).tolist(),
                    label_provenance='label_origin1=existing manual training label; 0=teacher argmax. id is occurrence ID; source_id is the original flow ID'))
            tr=load_split(path)
            if not np.array_equal(tr['source_index'],rows) or not np.array_equal(tr['y'],y) or not np.array_equal(tr['label_origin'],origin):
                raise ValueError('Mixture selection or provenance differs')
            if not np.array_equal(tr['source_id'],pool['id'][rows]):raise ValueError('Mixture source IDs differ')
            tpath=directory/(regime+'_targets.npz');tmeta=directory/(regime+'_targets.json')
            tbinding=dict(train_sha256=tr['source_sha256'],pool_logits_sha256=target['sha256'])
            if tpath.exists() and tmeta.exists():
                info=json.loads(tmeta.read_text())
                if info['binding']!=tbinding or info['sha256']!=digest(tpath):raise ValueError('Mixture target binding changed')
            else:
                save_npz(tpath,logits=target['logits'][rows],id=tr['id'],source_id=tr['source_id'])
                write_json(tmeta,dict(binding=tbinding,sha256=digest(tpath)))
            with np.load(tpath,allow_pickle=False) as a:
                if not np.array_equal(a['id'],tr['id']) or not np.array_equal(a['source_id'],tr['source_id']):
                    raise ValueError('Mixture target row order differs')
                if not np.array_equal(a['logits'],target['logits'][rows]):raise ValueError('Mixture logits do not match selected source rows')
                t=dict(logits=torch.from_numpy(a['logits'].copy()),sha256=digest(tpath))
            self.mixtures[(seed,budget,regime)]=(tr,val,t)

    def fit(self,cfg,teacher_path=None):
        tr,val,target=self.mixtures[(cfg['seed'],cfg['budget'],cfg['input_regime'])]
        out=HERE/'results'/cfg['name']
        update(status='running',phase=self.phase,current_stage=cfg['name'],current_result=str(out),pid=os.getpid())
        result=train_stage(out,build(cfg),tr,val,cfg,self.device,TRAIN_DEADLINE,targets=target if cfg['alpha'] else None)
        if result['status']!='complete':raise TimeoutError('Additional-data training cutoff reached')
        if result['epochs_run']!=50:raise ValueError('Equal-step schedule was not completed')
        return out,result

    def comparison(self,seed,budget):
        key=f'seed{seed}_n{budget}';teacher=Path(self.original[key]['teacher_pretrained']);arms=dict(self.main.get(key,{}))
        self.prepare_group(seed,budget,teacher)
        for regime in ['supervised','pseudo']:
            for method in ['CE','KD']:
                arm=f'embedded_{regime}_{method}'
                cfg=config('semi_'+key+'_student_'+arm,'student',seed,budget,kind='embedded',embedding_init=INITIALIZATION[budget],
                    representation_source_sha256=digest(HERE/'representation_model.py'),input_regime=regime,epochs=50,warmup_epochs=1,patience=0,
                    alpha=.5 if method=='KD' else 0.,tau=2.,additional_data_source_sha256=digest(HERE/'semi_campaign.py'),
                    original_unique_labelled_training_rows=6*(budget*4//5),training_occurrences=9600,planned_optimizer_updates=7500,
                    source_teacher=str(teacher),source_teacher_sha256=digest(teacher/'best.pt'),
                    protocol='Teacher-labelled additional January inputs versus repeated existing labels at equal optimization steps')
                path,result=self.fit(cfg,teacher);arms[arm]=str(path);self.main[key]=dict(arms);write_json(HERE/'semi_results.json',self.main)
        initial={json.loads((Path(p)/'metrics.json').read_text())['binding']['initial_parameter_sha256'] for p in arms.values()}
        if len(initial)!=1:raise ValueError('Additional-data arms have different student initializations')
        log('semi_comparison_complete',comparison=key,arms=arms)

    def main_comparisons(self,*unused):
        evidence=[]
        for budget in [50,1000]:
            self.comparison(42,budget);arms=self.main[f'seed42_n{budget}']
            for method in ['CE','KD']:
                scores={r:json.loads((Path(arms[f'embedded_{r}_{method}'])/'metrics.json').read_text())['validation']['macro_f1'] for r in ['supervised','pseudo']}
                evidence.append(dict(budget=budget,method=method,scores=scores,input_regime_difference_pp=100*(scores['pseudo']-scores['supervised'])))
        self.replicate=any(abs(x['input_regime_difference_pp'])>=.5 for x in evidence);self.expected_rows=36 if self.replicate else 8
        decide('semi_data_replication','Prespecified extra-input comparison decision from February only; retain negative results',replicate=self.replicate,evidence=evidence)
        if self.replicate:
            for budget in [50,200,1000]:
                for seed in [42,43,44]:
                    if (seed,budget) not in [(42,50),(42,1000)]:self.comparison(seed,budget)
        self.done=True

    def student_followups(self):return {}

    def summarize(self):
        rows=[]
        for key,arms in self.main.items():
            for arm,path in arms.items():
                r=json.loads((Path(path)/'metrics.json').read_text())
                rows.append(dict(comparison=key,arm=arm,path=path,config=r['config'],macro_f1=r['validation']['macro_f1'],seconds=r['training_seconds']))
        write_json(HERE/'semi_summary.json',dict(status='development_phase_complete' if self.done else 'incomplete',
            expected_rows=self.expected_rows,replicate=self.replicate,rows=rows,updated_utc=utc(),
            limitations=['Additional inputs have no manual labels in the current model but the labelled benchmark defined source classes',
                'Lookup initialization/settings selected from earlier development; not a strict total-label-cost experiment',
                'Repeated manual-label control matches occurrences and updates; pseudo arm changes data diversity and label origin together']))


if __name__=='__main__':
    campaign.Campaign=SemiCampaign;campaign.main(finalize=False)
