"""Early-input students learning from the same-ID full30 teacher."""
import json
from pathlib import Path
import statistics
import os
import numpy as np
import torch
import campaign
from campaign import HERE,config,decide,digest,build,update,TRAIN_DEADLINE
from prefix_campaign import PrefixCampaign
from train import load_split,cache_targets,train_stage,write_json,log,utc


def verify_alignment(student,full,packets):
    for field in ['id','y','date']:
        if not np.array_equal(student[field],full[field]):raise ValueError('Privileged target row alignment differs: '+field)
    if not torch.equal(student['x'][:,:,:packets],full['x'][:,:,:packets]):raise ValueError('Privileged prefix values differ')
    if student['x'][:,:,packets:].count_nonzero():raise ValueError('Student has access to extra packets')


class PrivilegedCampaign(PrefixCampaign):
    def __init__(self):
        super().__init__();self.prefixes=self.main;self.done=False;self.replicate_packets=[];self.expected_rows=4
        f=HERE/'privileged_results.json';self.main=json.loads(f.read_text()) if f.exists() else {}

    def teacher_probe(self):
        self.phase='privileged_teacher_inputs'
        evidence=[]
        for packets in [5,10]:
            scores={}
            for n in [packets,30]:
                scores[n]=statistics.mean(json.loads((Path(self.prefixes[f'packet{n}_seed{s}_n1000']['teacher_pretrained'])/'metrics.json').read_text())['validation']['macro_f1'] for s in [42,43,44])
            evidence.append(dict(packets=packets,teacher_gain_pp=100*(scores[30]-scores[packets])))
        self.teacher_gaps={x['packets']:x['teacher_gain_pp'] for x in evidence}
        decide('privileged_input_protocol','Same-ID full30 teacher outperforms short-input teacher; test extra teacher observations without changing student inference inputs or label counts',
            evidence=evidence,students=['small','residual'],KD='alpha=.5,T=2 held fixed',
            source='Use existing full30 prefix-cohort teachers and same training row IDs; teacher target inputs are 30 packets, student inputs remain 5/10',
            replication_rule='For each packet count, repeat all budgets/seeds if full30 teacher mean gains 1pp or either seed42 n1000 privileged KD differs from matched-input KD by at least 0.5pp',
            limitation='Learning with privileged training observations; cannot create information absent from early student inputs')
        return None,None

    def fit(self,cfg,teacher_path=None):
        tr,val=self.data(cfg['seed'],cfg['budget'])
        full=load_split(HERE/'prefix_data'/f"packet30_seed{cfg['seed']}_n{cfg['budget']}_train.npz")
        verify_alignment(tr,full,self.packets)
        tc=json.loads((teacher_path/'metrics.json').read_text());expected=tc['artifacts']['best.pt']
        if digest(teacher_path/'best.pt')!=expected:raise ValueError('Full30 teacher checkpoint changed')
        cfg=dict(cfg,teacher_packet_count=30,student_packet_count=self.packets,
                 target_input_sha256=full['source_sha256'],source_teacher=str(teacher_path),source_teacher_sha256=expected)
        out=HERE/'results'/cfg['name']
        update(status='running',phase=self.phase,current_stage=cfg['name'],current_result=str(out),pid=os.getpid())
        key=(str(teacher_path),cfg['seed'],cfg['budget'])
        if key not in self.targets:
            model=build(tc['config']);model.load_state_dict(torch.load(teacher_path/'best.pt',map_location='cpu',weights_only=True),strict=True)
            model.to(self.device).eval()
            self.targets[key]=cache_targets(HERE/'targets'/f"privileged_seed{cfg['seed']}_n{cfg['budget']}_full30",model,full,self.device,deadline=TRAIN_DEADLINE)
            model.cpu();del model;torch.mps.empty_cache()
        result=train_stage(out,build(cfg),tr,val,cfg,self.device,TRAIN_DEADLINE,targets=self.targets[key])
        if result['status']!='complete':raise TimeoutError('Privileged training cutoff reached')
        return out,result

    def comparison(self,packets,seed,budget):
        self.packets=packets;key=f'packet{packets}_seed{seed}_n{budget}'
        teacher=Path(self.prefixes[f'packet30_seed{seed}_n{budget}']['teacher_pretrained'])
        arms=dict(self.main.get(key,{}))
        for kind in ['small','residual']:
            cfg=config('privileged_'+key+f'_student_{kind}_KD','student',seed,budget,kind=kind,alpha=.5,tau=2.,packet_count=packets,
                protocol='Identical short-input student and labels; KD targets from same-ID full30 teacher')
            path,result=self.fit(cfg,teacher)
            baseline=json.loads((Path(self.prefixes[key][kind+'_CE'])/'metrics.json').read_text())
            if baseline['binding']['initial_parameter_sha256']!=result['binding']['initial_parameter_sha256']:
                raise ValueError('Privileged and CE initialization differs')
            arms[kind+'_privilegedKD']=str(path);self.main[key]=dict(arms);write_json(HERE/'privileged_results.json',self.main)
        log('privileged_comparison_complete',comparison=key,arms=arms)

    def main_comparisons(self,*unused):
        self.phase='privileged_teacher_inputs';evidence=[]
        for packets in [5,10]:
            self.comparison(packets,42,1000);key=f'packet{packets}_seed42_n1000';gains=[]
            for kind in ['small','residual']:
                r=json.loads((Path(self.main[key][kind+'_privilegedKD'])/'metrics.json').read_text())
                baseline=json.loads((Path(self.prefixes[key][kind+'_KD'])/'metrics.json').read_text())
                gains.append(100*(r['validation']['macro_f1']-baseline['validation']['macro_f1']))
            replicate=self.teacher_gaps[packets]>=1. or any(abs(g)>=.5 for g in gains)
            if replicate:self.replicate_packets.append(packets)
            evidence.append(dict(packets=packets,teacher_gain_pp=self.teacher_gaps[packets],student_KD_difference_pp=gains,replicate=replicate))
        self.expected_rows=4+16*len(self.replicate_packets)
        decide('privileged_input_replication','Prespecified replication decision on development only, retaining negative as well as positive effects',evidence=evidence)
        for packets in self.replicate_packets:
            for budget in [1000,200,50]:
                for seed in [42,43,44]:
                    if (seed,budget)!=(42,1000):self.comparison(packets,seed,budget)
        self.done=True

    def summarize(self):
        rows=[]
        for key,arms in self.main.items():
            for arm,path in arms.items():
                r=json.loads((Path(path)/'metrics.json').read_text())
                rows.append(dict(comparison=key,arm=arm,path=path,config=r['config'],macro_f1=r['validation']['macro_f1'],seconds=r['training_seconds']))
        write_json(HERE/'privileged_summary.json',dict(status='development_phase_complete' if self.done else 'incomplete',
            expected_rows=self.expected_rows,replicate_packets=self.replicate_packets,rows=rows,updated_utc=utc(),
            limitations=['Extra teacher packets are available only during training; student inference remains early-input',
                         'Higher teacher score does not guarantee student gains when relevant information is absent',
                         'Settings inherited from full30/high-budget development, with pilot-based replication']))


if __name__=='__main__':
    campaign.Campaign=PrivilegedCampaign;campaign.main(finalize=False)
