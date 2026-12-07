"""Separate sample scarcity from an insufficient student optimization budget."""
import json
from pathlib import Path
import campaign
from campaign import Campaign as BaseCampaign,HERE,config,decide
from train import write_json,utc,log


EPOCHS={50:[100,500,2500],200:[100,500]}


class OptimizationCampaign(BaseCampaign):
    def __init__(self):
        super().__init__();self.original=self.main;self.done=False;self.replicate=None
        f=HERE/'optimization_results.json';self.main=json.loads(f.read_text()) if f.exists() else {}

    def teacher_probe(self):
        self.phase='student_optimization_budget'
        evidence=[]
        for budget in [50,200]:
            for seed in [42,43,44]:
                path=Path(self.original[f'seed{seed}_n{budget}']['small_CE'])
                history=json.loads((path/'history.json').read_text())
                evidence.append(dict(seed=seed,budget=budget,last_train_CE=history[-1]['train_objective'],
                    completed_epochs=history[-1]['epoch'],steps=history[-1]['optimizer_steps']))
        decide('optimization_budget_protocol','Small continuous CNN has high training CE at low label counts; test longer prescribed schedules to separate optimization shortage from generalization',
            observed=evidence,epoch_schedules=EPOCHS,student='small continuous CNN',arms=['CE','standard KD alpha=.5 T=2'],
            controls='Same IDs, teacher, initialization, batch64, lr.001, weight decay.0001, warmup2; patience0 for every arm including fresh100epoch controls',
            optimizer_steps='n50:300/1500/7500; n200:1500/7500. 7500 matches original n1000 planned student steps.',
            selection='Inherited train_stage second-half checkpoint eligibility; cosine length changes with the prescribed schedule. Not a pure fixed-LR iteration ablation.',
            replication_rule='Repeat all schedules over three seeds if a seed42 long schedule gains 0.5pp macro F1 or lowers CE training loss by at least 0.5.')
        return None,None

    def comparison(self,seed,budget):
        key=f'seed{seed}_n{budget}';teacher=Path(self.original[key]['teacher_pretrained']);arms=dict(self.main.get(key,{}))
        for epochs in EPOCHS[budget]:
            for method in ['CE','KD']:
                cfg=config('optimization_'+key+f'_student_small_e{epochs}_{method}','student',seed,budget,
                    kind='small',epochs=epochs,patience=0,alpha=.5 if method=='KD' else 0.,tau=2.,
                    protocol='Fixed planned optimization steps with paired CE/KD and second-half checkpoint selection')
                path,result=self.fit(cfg,teacher if method=='KD' else None);arms[f'small_e{epochs}_{method}']=str(path)
                self.main[key]=dict(arms);write_json(HERE/'optimization_results.json',self.main)
            ce=json.loads((Path(arms[f'small_e{epochs}_CE'])/'metrics.json').read_text())
            kd=json.loads((Path(arms[f'small_e{epochs}_KD'])/'metrics.json').read_text())
            if ce['binding']['initial_parameter_sha256']!=kd['binding']['initial_parameter_sha256']:
                raise ValueError('Optimization CE/KD initialization differs')
            for r in [ce,kd]:
                if r['epochs_run']!=epochs:raise ValueError('Optimization schedule did not finish its planned epochs')
        self.main[key]=arms;write_json(HERE/'optimization_results.json',self.main)
        log('optimization_comparison_complete',comparison=key,arms=arms)

    def main_comparisons(self,*unused):
        evidence=[]
        for budget in [50,200]:
            self.comparison(42,budget);arms=self.main[f'seed42_n{budget}']
            baseline=Path(arms['small_e100_CE']);base=json.loads((baseline/'metrics.json').read_text())
            loss0=json.loads((baseline/'history.json').read_text())[-1]['train_objective']
            for epochs in EPOCHS[budget][1:]:
                path=Path(arms[f'small_e{epochs}_CE']);r=json.loads((path/'metrics.json').read_text())
                last=json.loads((path/'history.json').read_text())[-1]
                evidence.append(dict(budget=budget,epochs=epochs,
                    development_gain_pp=100*(r['validation']['macro_f1']-base['validation']['macro_f1']),
                    training_CE_reduction=loss0-last['train_objective']))
        self.replicate=any(x['development_gain_pp']>=.5 or x['training_CE_reduction']>=.5 for x in evidence)
        decide('optimization_budget_replication','Long-schedule pilot decision from development and training loss only; March remains closed',replicate=self.replicate,evidence=evidence)
        if self.replicate:
            for budget in [50,200]:
                for seed in [43,44]:self.comparison(seed,budget)
        self.done=True

    def student_followups(self):return {}

    def summarize(self):
        rows=[]
        for key,arms in self.main.items():
            for arm,path in arms.items():
                r=json.loads((Path(path)/'metrics.json').read_text());h=json.loads((Path(path)/'history.json').read_text())
                rows.append(dict(comparison=key,arm=arm,path=path,config=r['config'],macro_f1=r['validation']['macro_f1'],
                    training_loss=h[-1]['train_objective'],optimizer_steps=h[-1]['optimizer_steps'],seconds=r['training_seconds']))
        write_json(HERE/'optimization_summary.json',dict(status='development_phase_complete' if self.done else 'incomplete',
            replicate=self.replicate,rows=rows,updated_utc=utc(),
            limitations=['Cosine schedule duration and half-training checkpoint eligibility both scale with epochs',
                         'Standard KD target is unchanged; its objective includes soft-target entropy and is not comparable directly to CE loss',
                         'High-budget-informed diagnostic and development-based replication; temporal validation required']))


if __name__=='__main__':
    campaign.Campaign=OptimizationCampaign;campaign.main(finalize=False)
