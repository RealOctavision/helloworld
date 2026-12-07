"""Is the successful packet lookup representation useful with fewer packets?"""
import json
from pathlib import Path
import campaign
from campaign import HERE,config,decide,digest
from prefix_campaign import PrefixCampaign
from train import write_json,log,utc


class PrefixRepresentationCampaign(PrefixCampaign):
    def __init__(self):
        super().__init__();self.original=self.main;self.done=False;self.replicate_packets=[];self.expected_rows=24
        f=HERE/'prefix_representation_results.json';self.main=json.loads(f.read_text()) if f.exists() else {}

    def teacher_probe(self):
        self.phase='short_input_representation'
        decide('prefix_representation_protocol','Full30 lookup representation improves compact students; test it on the same-ID short-input cohort, where privileged full30 teachers did not materially help',
            packet_counts=[5,10,30],inference_parameters=56122,arms=['embedded_random_CE','embedded_random_KD','embedded_public_CE','embedded_public_KD'],
            controls='Reuse matched prefix IDs/labels/teachers; same CNN and head initialization; standard alpha.5 T2 and existing schedules',
            replication_rule='For each packet count, seed42 at50/1000 labels: replicate all seeds/budgets if best lookup beats residual CE by0.5pp or abs public/random CE difference>=0.5pp',
            limitation='Development-informed representation; common-prefix30 reference required because original full30 is a different cohort')
        return None,None

    def comparison(self,packets,seed,budget):
        self.packets=packets;key=f'packet{packets}_seed{seed}_n{budget}'
        teacher=Path(self.original[key]['teacher_pretrained']);arms=dict(self.main.get(key,{}))
        teacher_result=json.loads((teacher/'metrics.json').read_text())
        if digest(teacher/'best.pt')!=teacher_result['artifacts']['best.pt']:raise ValueError('Prefix teacher checkpoint changed')
        tr,val=self.data(seed,budget)
        if tr['source_sha256']!=teacher_result['binding']['train_sha256']:raise ValueError('Prefix teacher/student inputs differ')
        for initialization in ['random','public']:
            for method in ['CE','KD']:
                cfg=config('prefix_representation_'+key+f'_student_embedded_{initialization}_{method}','student',seed,budget,
                    kind='embedded',embedding_init=initialization,alpha=.5 if method=='KD' else 0.,tau=2.,packet_count=packets,
                    representation_source_sha256=digest(HERE/'representation_model.py'),
                    protocol='Random/public lookup representation on same-ID prefix cohort with matched-input teacher')
                path,result=self.fit(cfg,teacher if method=='KD' else None)
                arms[f'embedded_{initialization}_{method}']=str(path);self.main[key]=dict(arms)
                write_json(HERE/'prefix_representation_results.json',self.main)
            ce=json.loads((Path(arms[f'embedded_{initialization}_CE'])/'metrics.json').read_text())
            kd=json.loads((Path(arms[f'embedded_{initialization}_KD'])/'metrics.json').read_text())
            if ce['binding']['initial_parameter_sha256']!=kd['binding']['initial_parameter_sha256']:
                raise ValueError('Prefix lookup CE/KD initialization differs')
        log('prefix_representation_complete',comparison=key,arms=arms)

    def main_comparisons(self,*unused):
        evidence=[]
        for packets in [5,10,30]:
            packet_evidence=[]
            for budget in [50,1000]:
                self.comparison(packets,42,budget);key=f'packet{packets}_seed42_n{budget}'
                scores={a:json.loads((Path(p)/'metrics.json').read_text())['validation']['macro_f1'] for a,p in self.main[key].items()}
                baseline=json.loads((Path(self.original[key]['residual_CE'])/'metrics.json').read_text())['validation']['macro_f1']
                packet_evidence.append(dict(budget=budget,scores=scores,residual_CE=baseline,
                    best_lookup_gain_pp=100*(max(scores.values())-baseline),
                    public_random_CE_difference_pp=100*(scores['embedded_public_CE']-scores['embedded_random_CE'])))
            replicate=any(x['best_lookup_gain_pp']>=.5 or abs(x['public_random_CE_difference_pp'])>=.5 for x in packet_evidence)
            if replicate:self.replicate_packets.append(packets)
            evidence.append(dict(packets=packets,replicate=replicate,evidence=packet_evidence))
        self.expected_rows=24+28*len(self.replicate_packets)
        decide('prefix_representation_replication','Prespecified development-only decision per packet count; do not tune on March',evidence=evidence)
        for packets in self.replicate_packets:
            for budget in [1000,200,50]:
                for seed in [42,43,44]:
                    if (seed,budget) not in [(42,50),(42,1000)]:self.comparison(packets,seed,budget)
        self.done=True

    def summarize(self):
        rows=[]
        for key,arms in self.main.items():
            for arm,path in arms.items():
                r=json.loads((Path(path)/'metrics.json').read_text())
                rows.append(dict(comparison=key,arm=arm,path=path,config=r['config'],macro_f1=r['validation']['macro_f1'],seconds=r['training_seconds']))
        write_json(HERE/'prefix_representation_summary.json',dict(status='development_phase_complete' if self.done else 'incomplete',
            expected_rows=self.expected_rows,replicate_packets=self.replicate_packets,rows=rows,updated_utc=utc(),
            limitations=['Same-ID common-prefix cohort; not interchangeable with original full30 cohort',
                'Public packet lookup reuse adds partial source-weight transfer to output KD',
                'Earlier high-budget/full30 development informed the diagnostic; not strict total-label-cost selection']))


if __name__=='__main__':
    campaign.Campaign=PrefixRepresentationCampaign;campaign.main(finalize=False)
