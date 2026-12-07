"""Teacher-labelled extra January inputs with strictly short packet observations."""
import hashlib
import json
import os
from pathlib import Path
import numpy as np
import torch
import campaign
from campaign import Campaign as BaseCampaign,HERE,build,config,digest,decide,update,TRAIN_DEADLINE
from models import prepare_inputs
from train import load_split,predict,train_stage,write_json,log,utc
from semi_campaign import select_rows,save_npz


def visible_pool(source,packets):
    x=source['X'].copy();x[:,:,packets:]=0
    clipped=prepare_inputs(x).numpy().astype('<f4')
    hashes=np.asarray([hashlib.sha256(r.tobytes()).hexdigest() for r in clipped],dtype='S64')
    return dict(X=x,id=source['id'].copy(),date=source['date'].copy(),hash=hashes)


def extra_eligible(ids,hashes,known_ids):
    manual=np.isin(ids,known_ids)
    if int(manual.sum())!=len(known_ids):raise ValueError('Manual source ID absent from prefix pool')
    seen=set(hashes[manual]);keep=manual.copy()
    for i,h in enumerate(hashes):
        if manual[i]:continue
        if h not in seen:keep[i]=True;seen.add(h)
    return keep


def mixture_rows(ids,hashes,known,pred,unique,occurrences,seed,pseudo):
    if not pseudo:return select_rows(ids,known,pred,occurrences,seed,False)
    keep=extra_eligible(ids,hashes,known['id']);eligible=np.flatnonzero(keep)
    selected,y,origin=select_rows(ids[keep],known,pred[keep],unique,seed,True);selected=eligible[selected]
    rows=selected[origin].tolist();labels=y[origin].tolist();origins=[True]*int(origin.sum())
    for c in range(6):
        extras=selected[(y==c)&~origin];n=occurrences-int(((y==c)&origin).sum())
        repeated=np.resize(extras,n);rows.extend(repeated.tolist());labels.extend([c]*n);origins.extend([False]*n)
    return np.asarray(rows,dtype=np.int64),np.asarray(labels,dtype=np.int64),np.asarray(origins,dtype=bool)


def cached_npz(path,binding,arrays=None):
    meta=path.with_suffix('.json')
    if path.exists() and meta.exists():
        info=json.loads(meta.read_text())
        if info['binding']!=binding or info['sha256']!=digest(path):raise ValueError('Short-input artifact binding changed '+str(path))
    else:
        if arrays is None:return None
        save_npz(path,**arrays);write_json(meta,dict(binding=binding,sha256=digest(path)))
    with np.load(path,allow_pickle=False) as a:result={k:a[k].copy() for k in a.files}
    return result,digest(path)


class PrefixSemiCampaign(BaseCampaign):
    def __init__(self):
        super().__init__();self.original=json.loads((HERE/'prefix_results.json').read_text())
        f=HERE/'prefix_semi_results.json';self.main=json.loads(f.read_text()) if f.exists() else {}
        self.done=False;self.expected_rows=8;self.replicate_packets=[];self.visible={};self.mixtures={}

    def teacher_probe(self):
        self.phase='short_input_teacher_labelled_data'
        decide('prefix_semi_protocol','The n50 short-input teacher/student gap remains10.26pp at5 packets and1.58pp at10; efficient full30 extra-input distillation motivates matched short-input data',
            packet_counts=[5,10],budgets=[50,200],initialization='public lookup',unique_inputs_per_predicted_class=800,
            controls='9600 occurrences/50epochs/7500updates, batch64/warmup1/patience0; true manual inputs once in pseudo arm, teacher extras repeated; supervised-only equal-step CE/KD controls',
            visibility='Mask later packets for both teacher and student before processing; no pool y read; extras visibly deduplicated and exclude current manual input hashes',
            replication='Seed42/n50 per packet count; repeat n50/n200 over3seeds if either pseudo CE/KD differs from its supervised control by0.5pp in absolute development F1',
            limitation='800 unique per class and public initialization were informed by earlier development; source-class filtering is not free target supervision')
        return None,None

    def prepare_group(self,packets,seed,budget,teacher):
        source=HERE/'prefix_data/pool_train.npz';pool_sha=digest(source)
        if packets not in self.visible:
            manifest=json.loads((HERE/'prefix_data/manifest.json').read_text())
            if manifest['artifacts'][source.name]['sha256']!=pool_sha:raise ValueError('Prefix January pool changed')
            with np.load(source,allow_pickle=False) as a:base={k:a[k].copy() for k in ['X','id','date']}
            self.visible[packets]=visible_pool(base,packets)
        pool=self.visible[packets]
        if pool['X'][:,:,packets:].any() or not np.all(np.char.startswith(pool['date'],'202501')):raise ValueError('Pool observation/month differs')
        tc=json.loads((teacher/'metrics.json').read_text());teacher_sha=tc['artifacts']['best.pt']
        if digest(teacher/'best.pt')!=teacher_sha:raise ValueError('Prefix teacher checkpoint changed')
        known_path=HERE/'prefix_data'/f'packet{packets}_seed{seed}_n{budget}_train.npz'
        if tc['binding']['train_sha256']!=digest(known_path):raise ValueError('Teacher manual training set differs')
        directory=HERE/'prefix_semi_data'/f'packet{packets}_seed{seed}_n{budget}';directory.mkdir(parents=True,exist_ok=True)
        binding=dict(pool_sha256=pool_sha,packet_count=packets,teacher_checkpoint_sha256=teacher_sha,
            visible_hash_sha256=hashlib.sha256(pool['hash'].tobytes()).hexdigest(),source_sha256=digest(HERE/'prefix_semi_campaign.py'))
        path=directory/'pool_logits.npz';cached=cached_npz(path,binding)
        if cached is None:
            update(status='running',phase=self.phase,current_stage=f'prefix_semi_packet{packets}_seed{seed}_n{budget}_targets',pid=os.getpid())
            model=build(tc['config']);model.load_state_dict(torch.load(teacher/'best.pt',map_location='cpu',weights_only=True),strict=True)
            model.to(self.device).eval();z=predict(model,prepare_inputs(pool['X']),self.device,deadline=TRAIN_DEADLINE)
            cached=cached_npz(path,binding,dict(logits=z.numpy(),id=pool['id']))
            model.cpu();del model;torch.mps.empty_cache()
        target,target_sha=cached
        if not np.array_equal(target['id'],pool['id']):raise ValueError('Prefix pool targets not aligned')
        logits=target['logits'];pred=logits.argmax(1)
        with np.load(known_path,allow_pickle=False) as a:known={k:a[k].copy() for k in a.files}
        by_id={int(i):j for j,i in enumerate(pool['id'])}
        if not np.array_equal(pool['X'][[by_id[int(i)] for i in known['id']]],known['X']):raise ValueError('Known visible packet values differ')
        val=load_split(HERE/'prefix_data'/f'packet{packets}_seed{seed}_n{budget}_validation.npz')
        for regime in ['supervised','pseudo']:
            rows,y,origin=mixture_rows(pool['id'],pool['hash'],known,pred,800,1600,seed,regime=='pseudo')
            bind=dict(**binding,known_train_sha256=digest(known_path),pool_targets_sha256=target_sha,regime=regime,unique_per_class=800,occurrences_per_class=1600)
            trpath=directory/(regime+'_train.npz')
            arrays=dict(X=pool['X'][rows],y=y,id=np.arange(len(rows),dtype=np.uint32),source_id=pool['id'][rows],source_index=rows,
                hash=pool['hash'][rows],label_origin=origin.astype(np.uint8),date=pool['date'][rows])
            saved,train_sha=cached_npz(trpath,bind,arrays)
            if any(not np.array_equal(saved[k],v) for k,v in arrays.items()):raise ValueError('Short mixture selection/provenance changed')
            tr=load_split(trpath)
            tpath=directory/(regime+'_targets.npz')
            t,tsha=cached_npz(tpath,dict(train_sha256=train_sha,pool_targets_sha256=target_sha),
                dict(logits=logits[rows],id=tr['id'],source_id=tr['source_id']))
            if not np.array_equal(t['id'],tr['id']) or not np.array_equal(t['source_id'],tr['source_id']) or not np.array_equal(t['logits'],logits[rows]):
                raise ValueError('Short mixture target/source row mismatch')
            write_json(directory/(regime+'_provenance.json'),dict(occurrences=len(rows),unique_source_ids=len(np.unique(tr['source_id'])),
                unique_visible_inputs=len(np.unique(tr['hash'])),manual_occurrences=int(origin.sum()),teacher_labelled_occurrences=int((~origin).sum()),
                unique_teacher_labelled_visible_inputs=len(np.unique(tr['hash'][~origin])),predicted_pool_class_counts=np.bincount(pred,minlength=6).tolist(),
                scope='Extras deduplicated by clipped visible input; manual conflicting short inputs retained; source pool ground truth not loaded'))
            self.mixtures[(packets,seed,budget,regime)]=(tr,val,dict(logits=torch.from_numpy(t['logits']),sha256=tsha))

    def comparison(self,packets,seed,budget):
        key=f'packet{packets}_seed{seed}_n{budget}';teacher=Path(self.original[key]['teacher_pretrained']);arms=dict(self.main.get(key,{}))
        self.prepare_group(packets,seed,budget,teacher)
        for regime in ['supervised','pseudo']:
            for method in ['CE','KD']:
                arm=f'embedded_{regime}_{method}'
                cfg=config('prefix_semi_'+key+'_student_'+arm,'student',seed,budget,kind='embedded',embedding_init='public',packet_count=packets,
                    representation_source_sha256=digest(HERE/'representation_model.py'),prefix_semi_source_sha256=digest(HERE/'prefix_semi_campaign.py'),
                    input_regime=regime,epochs=50,warmup_epochs=1,patience=0,alpha=.5 if method=='KD' else 0.,tau=2.,
                    original_unique_labelled_training_rows=6*(budget*4//5),training_occurrences=9600,planned_optimizer_updates=7500,
                    source_teacher=str(teacher),source_teacher_sha256=digest(teacher/'best.pt'),unique_inputs_per_predicted_class=800,
                    protocol='Same short inputs to teacher/student; extra teacher-labelled January data versus equal-step supervised-only control')
                tr,val,target=self.mixtures[(packets,seed,budget,regime)];out=HERE/'results'/cfg['name']
                update(status='running',phase=self.phase,current_stage=cfg['name'],current_result=str(out),pid=os.getpid())
                result=train_stage(out,build(cfg),tr,val,cfg,self.device,TRAIN_DEADLINE,targets=target if method=='KD' else None)
                if result['status']!='complete':raise TimeoutError('Short-input extra-data training cutoff reached')
                if result['epochs_run']!=50:raise ValueError('Short-input equal-step schedule did not complete')
                arms[arm]=str(out);self.main[key]=dict(arms);write_json(HERE/'prefix_semi_results.json',self.main)
        initial={json.loads((Path(p)/'metrics.json').read_text())['binding']['initial_parameter_sha256'] for p in arms.values()}
        if len(initial)!=1:raise ValueError('Short-input data controls initialize differently')
        log('prefix_semi_complete',comparison=key,arms=arms)

    def main_comparisons(self,*unused):
        evidence=[]
        for packets in [5,10]:
            self.comparison(packets,42,50);key=f'packet{packets}_seed42_n50';scores={a:json.loads((Path(p)/'metrics.json').read_text())['validation']['macro_f1'] for a,p in self.main[key].items()}
            gains={m:100*(scores[f'embedded_pseudo_{m}']-scores[f'embedded_supervised_{m}']) for m in ['CE','KD']}
            replicate=any(abs(g)>=.5 for g in gains.values())
            if replicate:self.replicate_packets.append(packets)
            evidence.append(dict(packets=packets,scores=scores,pseudo_gain_pp=gains,replicate=replicate))
        self.expected_rows=8+20*len(self.replicate_packets)
        decide('prefix_semi_replication','Prespecified short-input extra-data replication decision from February only',evidence=evidence)
        for packets in self.replicate_packets:
            for budget in [50,200]:
                for seed in [42,43,44]:
                    if (seed,budget)!=(42,50):self.comparison(packets,seed,budget)
        self.done=True

    def student_followups(self):return {}

    def summarize(self):
        rows=[]
        for key,arms in self.main.items():
            for arm,path in arms.items():
                r=json.loads((Path(path)/'metrics.json').read_text())
                rows.append(dict(comparison=key,arm=arm,path=path,config=r['config'],macro_f1=r['validation']['macro_f1'],seconds=r['training_seconds']))
        write_json(HERE/'prefix_semi_summary.json',dict(status='development_phase_complete' if self.done else 'incomplete',expected_rows=self.expected_rows,
            replicate_packets=self.replicate_packets,rows=rows,updated_utc=utc(),
            limitations=['Efficient input volume/public initialization were selected from earlier development',
                'Both teacher/student see the same short input; no later-packet or source-pool-ground-truth access',
                'Manual contradictory identical short inputs retained; extra-input selection is visible-input deduplicated',
                'Labelled source filtering/earlier architecture selection prevent strict total-label-cost claims']))


if __name__=='__main__':
    campaign.Campaign=PrefixSemiCampaign;campaign.main(finalize=False)
