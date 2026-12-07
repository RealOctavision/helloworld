"""Fixed five-packet extra-input recipe on ten new sampling/initialization seeds."""
import json
import os
from pathlib import Path
import numpy as np
import campaign
from campaign import Campaign as BaseCampaign,HERE,build,config,digest,decide,update,TRAIN_DEADLINE
from prefix_semi_campaign import PrefixSemiCampaign,cached_npz
from train import load_split,train_stage,write_json,utc

SEEDS=list(range(45,55))


def sampled_short_split(source,seed,per_class):
    rng=np.random.default_rng(seed)
    indices=np.concatenate([rng.permutation(np.flatnonzero(source['y']==c))[:per_class] for c in range(6)])
    if np.bincount(source['y'][indices],minlength=6).tolist()!=[per_class]*6:raise ValueError('Insufficient class support')
    result={k:v[indices].copy() for k,v in source.items()};result['X'][:,:,5:]=0
    return result


class RobustnessCampaign(PrefixSemiCampaign):
    def __init__(self):
        BaseCampaign.__init__(self)
        f=HERE/'robustness_results.json';self.main=json.loads(f.read_text()) if f.exists() else {}
        self.original={};self.visible={};self.mixtures={};self.done=False

    def teacher_probe(self):
        self.phase='fixed_recipe_new_seeds'
        decide('robustness_protocol','Five-packet extra-data gain replicated, but three seeds and ten development examples per class leave substantial sampling uncertainty',
            seeds=SEEDS,packets=5,budget=50,teacher='Fixed original lr.004/layerwise/unfrozen BN/60epochs; no new hyperparameter search',
            student='Public lookup;800 unique inputs/class,1600 occurrences/class,50epochs/7500updates; same four supervised/pseudo CE/KD arms',
            scope='New seeds45..54 separately aggregated; original42..44 remain discovery results; all choices fixed before new results and March',
            limitation='New manual train/development subsets add campaign supervision and overlap other development subsets; not ten new independent traffic periods or strict global-label-cost evidence')
        source=HERE/'prefix_data/manifest.json';manifest=json.loads(source.read_text());directory=HERE/'robustness_data';directory.mkdir(exist_ok=True)
        binding=dict(prefix_manifest_sha256=digest(source),source_sha256=digest(HERE/'robustness_campaign.py'),seeds=SEEDS,packets=5,budget=50)
        artifacts={}
        for role,n,offset in [('train',40,0),('validation',10,100000)]:
            poolpath=HERE/'prefix_data'/f'pool_{role}.npz'
            if digest(poolpath)!=manifest['artifacts'][poolpath.name]['sha256']:raise ValueError('Common prefix pool changed')
            with np.load(poolpath,allow_pickle=False) as a:pool={k:a[k].copy() for k in a.files}
            month='202501' if role=='train' else '202502'
            if not np.all(np.char.startswith(pool['date'],month)):raise ValueError('Manual split month differs')
            for seed in SEEDS:
                path=HERE/'prefix_data'/f'packet5_seed{seed}_n50_{role}.npz'
                arrays=sampled_short_split(pool,seed+offset,n)
                saved,sha=cached_npz(path,dict(**binding,role=role,seed=seed,pool_sha256=digest(poolpath)),arrays)
                if any(not np.array_equal(saved[k],v) for k,v in arrays.items()):raise ValueError('New seed split changed')
                artifacts[str(path)]=sha
        write_json(directory/'manifest.json',dict(binding=binding,artifacts=artifacts,scope='January training/February development only; no March access'))
        return None,None

    def main_comparisons(self,*unused):
        for seed in SEEDS:
            key=f'packet5_seed{seed}_n50';arms=dict(self.main.get(key,{}))
            cfg=config('robust_'+key+'_teacher','teacher',seed,50,freeze_bn=False,packet_count=5,
                robustness_source_sha256=digest(HERE/'robustness_campaign.py'),protocol='Fixed discovery procedure; no per-seed hyperparameter search')
            trainpath=HERE/'prefix_data'/f'{key}_train.npz';valpath=HERE/'prefix_data'/f'{key}_validation.npz'
            tr,val=load_split(trainpath),load_split(valpath)
            if np.intersect1d(tr['id'],val['id']).size:raise ValueError('Manual train/development IDs overlap')
            teacher=HERE/'results'/cfg['name'];update(status='running',phase=self.phase,current_stage=cfg['name'],current_result=str(teacher),pid=os.getpid())
            result=train_stage(teacher,build(cfg),tr,val,cfg,self.device,TRAIN_DEADLINE)
            if result['status']!='complete':raise TimeoutError('New-seed teacher reached cutoff')
            arms['robust_teacher_pretrained']=str(teacher);self.main[key]=dict(arms);write_json(HERE/'robustness_results.json',self.main)
            self.original[key]={'teacher_pretrained':str(teacher)}
            self.prepare_group(5,seed,50,teacher)
            for regime in ['supervised','pseudo']:
                for method in ['CE','KD']:
                    arm=f'robust_embedded_{regime}_{method}'
                    cfg=config('robust_'+key+'_student_'+arm,'student',seed,50,kind='embedded',embedding_init='public',packet_count=5,
                        representation_source_sha256=digest(HERE/'representation_model.py'),robustness_source_sha256=digest(HERE/'robustness_campaign.py'),
                        input_regime=regime,epochs=50,warmup_epochs=1,patience=0,alpha=.5 if method=='KD' else 0.,tau=2.,
                        original_unique_labelled_training_rows=240,training_occurrences=9600,planned_optimizer_updates=7500,
                        source_teacher=str(teacher),source_teacher_sha256=digest(teacher/'best.pt'),unique_inputs_per_predicted_class=800,
                        protocol='Prespecified five-packet discovery recipe repeated on ten new seeds, separately from original discovery runs')
                    tr,val,target=self.mixtures[(5,seed,50,regime)];out=HERE/'results'/cfg['name']
                    update(status='running',phase=self.phase,current_stage=cfg['name'],current_result=str(out),pid=os.getpid())
                    result=train_stage(out,build(cfg),tr,val,cfg,self.device,TRAIN_DEADLINE,targets=target if method=='KD' else None)
                    if result['status']!='complete':raise TimeoutError('New-seed student reached cutoff')
                    if result['epochs_run']!=50:raise ValueError('New-seed equal-step schedule differs')
                    arms[arm]=str(out);self.main[key]=dict(arms);write_json(HERE/'robustness_results.json',self.main)
            initial={json.loads((Path(p)/'metrics.json').read_text())['binding']['initial_parameter_sha256'] for a,p in arms.items() if a.startswith('robust_embedded')}
            if len(initial)!=1:raise ValueError('New-seed student initialization mismatch')
            self.mixtures.clear()
        self.done=True

    def summarize(self):
        rows=[]
        for key,arms in self.main.items():
            for arm,path in arms.items():
                m=json.loads((Path(path)/'metrics.json').read_text());rows.append(dict(comparison=key,arm=arm,path=path,macro_f1=m['validation']['macro_f1'],seconds=m['training_seconds']))
        write_json(HERE/'robustness_summary.json',dict(status='development_phase_complete' if self.done else 'incomplete',expected_rows=50,
            seeds=SEEDS,rows=rows,updated_utc=utc(),limitations=['Fixed development-informed recipe; ten new sampling/initialization seeds, not independent traffic periods',
                'Additional source and development supervision prevent strict global-label-budget claims']))


if __name__=='__main__':
    campaign.Campaign=RobustnessCampaign;campaign.main(finalize=False)
