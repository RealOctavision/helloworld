"""Matched input-budget experiments after the original campaign phase."""
import json
from pathlib import Path
import statistics

import torch
import campaign
from campaign import Campaign as BaseCampaign,config,decide,HERE
from train import load_split,write_json,log,utc


class PrefixCampaign(BaseCampaign):
    def __init__(self):
        super().__init__();self.packets=30
        self.main=json.loads((HERE/'prefix_results.json').read_text()) if (HERE/'prefix_results.json').exists() else {}

    def data(self,seed,budget):
        key=(self.packets,seed,budget)
        if key not in self.splits:
            self.splits[key]=tuple(load_split(HERE/'prefix_data'/f'packet{self.packets}_seed{seed}_n{budget}_{role}.npz') for role in ['train','validation'])
        return self.splits[key]

    def teacher_probe(self):
        self.phase='packet_budget_selection'
        settings=json.loads((HERE/'teacher_selection.json').read_text())['settings']
        original=json.loads((HERE/'main_results.json').read_text())
        follow=json.loads((HERE/'followup_results.json').read_text()) if (HERE/'followup_results.json').exists() else {}
        candidates=[]
        for kind in ['width4','residual']:
            scores=[];parameters=None;seeds=[]
            for seed in [42,43,44]:
                prefix=f'seed{seed}_n1000';arms={**original.get(prefix,{}),**follow.get(prefix,{})}
                if kind+'_CE' not in arms:continue
                r=json.loads((Path(arms[kind+'_CE'])/'metrics.json').read_text())
                scores.append(r['validation']['macro_f1']);parameters=r['inference_parameters'];seeds.append(seed)
            if len(scores)==3:candidates.append(dict(kind=kind,mean_macro_f1=statistics.mean(scores),parameters=parameters,seeds=seeds))
        if not candidates:raise RuntimeError('Finish original three-seed comparisons before prefix experiment')
        best=max(x['mean_macro_f1'] for x in candidates)
        self.champion=min((x for x in candidates if x['mean_macro_f1']>=best-.01),key=lambda x:x['parameters'])['kind']
        decide('packet_budget_protocol','Small student output KD remains below CE in initial repetitions; test 5/10/30 packets on the same IDs, retaining conflicting short-input labels',
            selected_comparison_student=self.champion,candidates=candidates,teacher_settings=settings,
            selection_scope='Original full30 February development only; no March read and no packet-specific hyperparameter tuning',
            student_KD='Prespecified standard alpha=.5, T=2 for controlled input-budget contrast')
        write_json(HERE/'prefix_selection.json',dict(champion=self.champion,candidates=candidates,teacher_settings=settings,
            prepared_manifest_sha256=campaign.digest(HERE/'prefix_data/manifest.json'),registered_utc=utc()))
        return settings,None

    def main_comparisons(self,settings,unused):
        self.phase='packet_budget_comparisons'
        for packets in [30,10,5]:
            self.packets=packets
            for budget in [1000,200,50]:
                for seed in [42,43,44]:
                    prefix=f'packet{packets}_seed{seed}_n{budget}'
                    extra=dict(packet_count=packets,protocol='Same-ID cohort across packet counts; full30-selected settings held fixed')
                    tpath,_=self.fit(config(prefix+'_teacher','teacher',seed,budget,**settings,**extra))
                    arms=dict(teacher_pretrained=str(tpath))
                    for kind in ['small',self.champion]:
                        ce_path,ce=self.fit(config(prefix+f'_student_{kind}_CE','student',seed,budget,kind=kind,**extra))
                        kd_path,kd=self.fit(config(prefix+f'_student_{kind}_KD','student',seed,budget,kind=kind,alpha=.5,tau=2.,**extra),tpath)
                        if ce['binding']['initial_parameter_sha256']!=kd['binding']['initial_parameter_sha256']:
                            raise ValueError('Prefix CE/KD initialization differs')
                        arms[kind+'_CE']=str(ce_path);arms[kind+'_KD']=str(kd_path)
                    self.main[prefix]=arms;write_json(HERE/'prefix_results.json',self.main)
                    log('prefix_comparison_complete',comparison=prefix,student=self.champion)

    def student_followups(self):return {}

    def summarize(self):
        rows=[]
        for key,arms in self.main.items():
            for arm,path in arms.items():
                r=json.loads((Path(path)/'metrics.json').read_text())
                rows.append(dict(comparison=key,arm=arm,config=r['config'],macro_f1=r['validation']['macro_f1'],
                                 parameters=r['inference_parameters'],seconds=r['training_seconds'],path=path))
        write_json(HERE/'prefix_summary.json',dict(status='development_phase_complete',rows=rows,
            limitations=['Same-ID unique-prefix cohort, not all operational traffic',
                        'Conflicting labels for identical 5-packet inputs are retained and may be unidentifiable',
                        'No online waiting-latency guarantee or packet-specific tuning',
                        'Lower label counts inherit higher-budget/full30 settings; not a strict total-label-cost claim']))


if __name__=='__main__':
    campaign.Campaign=PrefixCampaign
    campaign.main(finalize=False)
