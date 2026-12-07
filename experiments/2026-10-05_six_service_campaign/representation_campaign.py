"""Test continuous versus random/public packet lookups, with paired CE/KD."""
import json
from pathlib import Path
import campaign
from campaign import Campaign as BaseCampaign,HERE,config,decide,digest
from train import write_json,log,utc


class RepresentationCampaign(BaseCampaign):
    def __init__(self):
        super().__init__();self.original=self.main
        f=HERE/'representation_results.json';self.main=json.loads(f.read_text()) if f.exists() else {}
        self.done=False;self.replicate=None

    def teacher_probe(self):
        self.phase='input_representation_diagnostic'
        decide('representation_protocol','Residual connections substantially improve over the plain continuous-input CNN; isolate discrete packet representation and public embedding reuse with equal-architecture random controls',
            arms=['embedded_random_CE','embedded_random_KD','embedded_public_CE','embedded_public_KD'],
            dataset='Original full30 January/February, existing matched IDs and teacher per seed/budget',
            inference_parameters=56122,teacher_information='Public CESNET pretrained packet lookup only; all lookups remain trainable',
            pilot='Seed42 budgets50 and1000; replicate if either lookup CNN beats continuous small CE by 0.5pp or public/random difference reaches 0.5pp',
            scope='Architecture/representation ablation, not equal-parameter comparison against the continuous model or strict low-label selection')
        return None,None

    def comparison(self,seed,budget):
        prefix=f'seed{seed}_n{budget}';teacher=Path(self.original[prefix]['teacher_pretrained'])
        arms=dict(self.main.get(prefix,{}))
        for initialization in ['random','public']:
            for method in ['CE','KD']:
                cfg=config('representation_'+prefix+f'_student_embedded_{initialization}_{method}','student',seed,budget,
                    kind='embedded',embedding_init=initialization,alpha=.5 if method=='KD' else 0.,tau=2.,
                    representation_source_sha256=digest(HERE/'representation_model.py'),
                    protocol='Random/public packet lookups with identical CNN/head initialization; matched CE/KD')
                path,r=self.fit(cfg,teacher if method=='KD' else None);arms[f'embedded_{initialization}_{method}']=str(path)
                self.main[prefix]=dict(arms);write_json(HERE/'representation_results.json',self.main)
            ce=json.loads((Path(arms[f'embedded_{initialization}_CE'])/'metrics.json').read_text())
            kd=json.loads((Path(arms[f'embedded_{initialization}_KD'])/'metrics.json').read_text())
            if ce['binding']['initial_parameter_sha256']!=kd['binding']['initial_parameter_sha256']:
                raise ValueError('Representation CE/KD initialization differs')
        self.main[prefix]=arms;write_json(HERE/'representation_results.json',self.main)
        log('representation_comparison_complete',comparison=prefix,arms=arms)

    def main_comparisons(self,*unused):
        for budget in [50,1000]:self.comparison(42,budget)
        evidence=[]
        for budget in [50,1000]:
            key=f'seed42_n{budget}';arms=self.main[key]
            scores={arm:json.loads((Path(path)/'metrics.json').read_text())['validation']['macro_f1'] for arm,path in arms.items()}
            continuous=json.loads((Path(self.original[key]['small_CE'])/'metrics.json').read_text())['validation']['macro_f1']
            evidence.append(dict(budget=budget,scores=scores,continuous_small_CE=continuous,
                best_lookup_gain_pp=100*(max(scores.values())-continuous),
                public_random_CE_difference_pp=100*(scores['embedded_public_CE']-scores['embedded_random_CE'])))
        self.replicate=any(x['best_lookup_gain_pp']>=.5 or abs(x['public_random_CE_difference_pp'])>=.5 for x in evidence)
        decide('representation_replication','Pilot-based decision made before March; retain both initialization and CE/KD controls if replication is justified',replicate=self.replicate,evidence=evidence)
        if self.replicate:
            for budget in [1000,200,50]:
                for seed in [42,43,44]:
                    if (seed,budget) not in [(42,50),(42,1000)]:self.comparison(seed,budget)
        self.done=True

    def student_followups(self):return {}

    def summarize(self):
        rows=[]
        for key,arms in self.main.items():
            for arm,path in arms.items():
                r=json.loads((Path(path)/'metrics.json').read_text())
                rows.append(dict(comparison=key,arm=arm,path=path,config=r['config'],macro_f1=r['validation']['macro_f1'],
                    parameters=r['inference_parameters'],seconds=r['training_seconds']))
        write_json(HERE/'representation_summary.json',dict(status='development_phase_complete' if self.done else 'incomplete',
            replicate=self.replicate,rows=rows,updated_utc=utc(),
            limitations=['Additional parameters versus raw continuous CNN; random/public models have exactly the same architecture',
                         'Public lookup reuse is partial parameter transfer in addition to any output KD',
                         'Pilot-selected replication and inherited high-budget settings; temporal evaluation still required']))


if __name__=='__main__':
    campaign.Campaign=RepresentationCampaign;campaign.main(finalize=False)
