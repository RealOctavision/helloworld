"""Reduce unique teacher-labelled inputs with occurrence counts and weights fixed."""
import json
import os
from pathlib import Path
import numpy as np
import torch
import campaign
from campaign import Campaign as BaseCampaign,HERE,build,digest,decide,update,TRAIN_DEADLINE
from train import load_split,train_stage,write_json,log,utc
from semi_campaign import save_npz


def subset_rows(base,unique_per_class,seed):
    rng=np.random.default_rng(seed);rows=np.arange(len(base['y']),dtype=np.int64)
    for c in range(6):
        known=np.flatnonzero((base['y']==c)&(base['label_origin']==1))
        extra=np.flatnonzero((base['y']==c)&(base['label_origin']==0))
        n=unique_per_class-len(known)
        if n<1 or n>len(extra):raise ValueError('Invalid unique input volume for class '+str(c))
        # One permutation per class, independent of n, makes the unique sets nested.
        selected=rng.permutation(extra)[:n]
        rows[extra]=np.resize(selected,len(extra))
    if not np.array_equal(base['y'][rows],base['y']) or not np.array_equal(base['label_origin'][rows],base['label_origin']):
        raise ValueError('Volume reduction changed class or manual/pseudo weight')
    return rows


class VolumeCampaign(BaseCampaign):
    def __init__(self):
        super().__init__();self.original=self.main;self.done=False;self.pairs={}
        self.reference=json.loads((HERE/'semi_results.json').read_text())
        f=HERE/'volume_results.json';self.main=json.loads(f.read_text()) if f.exists() else {}

    def teacher_probe(self):
        self.phase='unique_additional_input_volume'
        decide('unique_input_volume_protocol','Three-seed pseudo KD gains persist over equal-step supervised controls; measure how many distinct extra examples are needed without changing manual-label weight',
            budgets=[50,200],seeds=[42,43,44],unique_inputs_per_class=[320,800,1600],new_fits=24,
            controls='All9600 occurrences/50epochs/7500updates; manual inputs once at identical positions; class/label-origin vectors fixed; lower-volume extras repeated',
            sampling='Nested subsets of the existing teacher-labelled January mixture; no new source-pool labels or teacher inference',
            reuse='Existing exact same supervised CE/KD controls at every volume; existing1600 pseudo reference',
            limitation='Only diversity among teacher-labelled extras varies; duplicate occurrence IDs and original source IDs are distinguished; original source/development caveats remain')
        return None,None

    def prepare_pair(self,seed,budget,volume):
        source=HERE/'semi_data'/f'seed{seed}_n{budget}'
        path=source/'pseudo_train.npz';tpath=source/'pseudo_targets.npz'
        meta=json.loads((source/'pseudo_train.json').read_text());tmeta=json.loads((source/'pseudo_targets.json').read_text())
        train_sha=digest(path);target_sha=digest(tpath)
        if train_sha!=meta['sha256'] or target_sha!=tmeta['sha256'] or tmeta['binding']['train_sha256']!=train_sha:
            raise ValueError('Parent mixture or target checksum changed')
        if meta['binding']['preparation_source_sha256']!=digest(HERE/'semi_campaign.py'):raise ValueError('Parent preparation source changed')
        pool_meta=json.loads((source/'pool_logits.json').read_text())
        teacher=Path(self.original[f'seed{seed}_n{budget}']['teacher_pretrained'])
        if pool_meta['binding']['teacher_checkpoint_sha256']!=digest(teacher/'best.pt'):
            raise ValueError('Parent target teacher changed')
        if tmeta['binding']['pool_logits_sha256']!=pool_meta['sha256']:raise ValueError('Parent target cache differs')
        with np.load(path,allow_pickle=False) as a:base={k:a[k].copy() for k in a.files}
        with np.load(tpath,allow_pickle=False) as a:
            if not np.array_equal(a['id'],base['id']) or not np.array_equal(a['source_id'],base['source_id']):
                raise ValueError('Parent targets are not aligned with input sources')
            logits=a['logits'].copy()
        if not np.all(np.char.startswith(base['date'],'202501')):raise ValueError('Extra inputs must remain January')
        rows=subset_rows(base,volume,seed);out=HERE/'volume_data';out.mkdir(exist_ok=True)
        name=f'seed{seed}_n{budget}_u{volume}';trpath=out/(name+'_train.npz');target_path=out/(name+'_targets.npz');info_path=out/(name+'.json')
        binding=dict(parent_train_sha256=train_sha,parent_targets_sha256=target_sha,seed=seed,budget=budget,
            unique_inputs_per_class=volume,source_sha256=digest(HERE/'volume_campaign.py'))
        if info_path.exists():
            info=json.loads(info_path.read_text())
            if info['binding']!=binding or info['train_sha256']!=digest(trpath) or info['targets_sha256']!=digest(target_path):
                raise ValueError('Reduced-volume input/target binding changed')
        else:
            arrays={k:v[rows] for k,v in base.items()};arrays['id']=np.arange(len(rows),dtype=np.uint32)
            save_npz(trpath,**arrays)
            save_npz(target_path,logits=logits[rows],id=arrays['id'],source_id=arrays['source_id'])
            write_json(info_path,dict(binding=binding,train_sha256=digest(trpath),targets_sha256=digest(target_path),
                occurrences=len(rows),unique_inputs=len(np.unique(arrays['source_id'])),
                unique_manual_inputs=int((arrays['label_origin']==1).sum()),
                unique_teacher_labelled_inputs=len(np.unique(arrays['source_id'][arrays['label_origin']==0])),
                teacher_labelled_occurrences=int((arrays['label_origin']==0).sum())))
        tr=load_split(trpath);val=load_split(HERE/'data'/f'seed{seed}_n{budget}_validation.npz')
        if not np.array_equal(tr['y'],base['y']) or not np.array_equal(tr['label_origin'],base['label_origin']):
            raise ValueError('Reduced volume changed label/provenance weight')
        if not np.array_equal(tr['source_id'],base['source_id'][rows]):raise ValueError('Reduced source IDs differ')
        with np.load(target_path,allow_pickle=False) as a:
            if not np.array_equal(a['id'],tr['id']) or not np.array_equal(a['source_id'],tr['source_id']) or not np.array_equal(a['logits'],logits[rows]):
                raise ValueError('Reduced-volume targets differ from selected parent rows')
            targets=dict(logits=torch.from_numpy(a['logits'].copy()),sha256=digest(target_path))
        self.pairs[(seed,budget,volume)]=(tr,val,targets)

    def fit(self,cfg,teacher_path=None):
        tr,val,targets=self.pairs[(cfg['seed'],cfg['budget'],cfg['unique_inputs_per_class'])]
        out=HERE/'results'/cfg['name']
        update(status='running',phase=self.phase,current_stage=cfg['name'],current_result=str(out),pid=os.getpid())
        result=train_stage(out,build(cfg),tr,val,cfg,self.device,TRAIN_DEADLINE,targets=targets if cfg['alpha'] else None)
        if result['status']!='complete':raise TimeoutError('Unique-input-volume cutoff reached')
        history=json.loads((out/'history.json').read_text())
        if result['epochs_run']!=50 or history[-1]['optimizer_steps']!=7500:raise ValueError('Volume schedule did not match')
        return out,result

    def comparison(self,seed,budget):
        key=f'seed{seed}_n{budget}';reference=self.reference[key];arms=dict(self.main.get(key,{}))
        for volume in [320,800,1600]:
            for method in ['CE','KD']:arms[f'embedded_v{volume}_supervised_{method}']=reference[f'embedded_supervised_{method}']
        for method in ['CE','KD']:arms[f'embedded_v1600_pseudo_{method}']=reference[f'embedded_pseudo_{method}']
        self.main[key]=dict(arms);write_json(HERE/'volume_results.json',self.main)
        for volume in [320,800]:
            self.prepare_pair(seed,budget,volume)
            for method in ['CE','KD']:
                parent=json.loads((Path(reference[f'embedded_pseudo_{method}'])/'metrics.json').read_text())
                cfg=dict(parent['config'],name=f'volume_{key}_student_embedded_v{volume}_pseudo_{method}',
                    unique_inputs_per_class=volume,unique_training_inputs=volume*6,
                    volume_source_sha256=digest(HERE/'volume_campaign.py'),
                    protocol='Reduce distinct extra January inputs; occurrence count/manual-pseudo weight/label vector and optimization schedule fixed')
                path,result=self.fit(cfg)
                if result['binding']['initial_parameter_sha256']!=parent['binding']['initial_parameter_sha256']:
                    raise ValueError('Volume student initialization differs from reference')
                arms[f'embedded_v{volume}_pseudo_{method}']=str(path);self.main[key]=dict(arms);write_json(HERE/'volume_results.json',self.main)
        log('unique_input_volume_complete',comparison=key,arms=arms)

    def main_comparisons(self,*unused):
        for budget in [50,200]:
            for seed in [42,43,44]:self.comparison(seed,budget)
        self.done=True

    def student_followups(self):return {}

    def summarize(self):
        rows=[]
        for key,arms in self.main.items():
            for arm,path in arms.items():
                r=json.loads((Path(path)/'metrics.json').read_text())
                rows.append(dict(comparison=key,arm=arm,path=path,config=r['config'],macro_f1=r['validation']['macro_f1'],seconds=r['training_seconds']))
        write_json(HERE/'volume_summary.json',dict(status='development_phase_complete' if self.done else 'incomplete',
            expected_rows=72,planned_new_fits=24,rows=rows,updated_utc=utc(),
            limitations=['Aliases reference identical existing controls; registered arms are not additional fits',
                'Extra-label source/class filtering and public initialization inherited from development-informed campaign',
                'Reduced unique extras are repeated with nearly equal weights to keep total occurrence/manual-pseudo ratio fixed']))


if __name__=='__main__':
    campaign.Campaign=VolumeCampaign;campaign.main(finalize=False)
