"""Select the teacher transfer procedure using the current budget's development labels."""
import json
from pathlib import Path
import campaign
from campaign import Campaign as BaseCampaign,HERE,config,decide
from train import write_json,log,utc

SETTINGS=['lr','mode','freeze_bn','neck','weight_decay','epochs','batch','warmup_epochs']


class BudgetTeacherCampaign(BaseCampaign):
    def __init__(self):
        super().__init__();self.original=self.main;self.done=False
        self.representations=json.loads((HERE/'representation_results.json').read_text())
        self.followups=json.loads((HERE/'followup_results.json').read_text())
        selection=json.loads((HERE/'teacher_selection.json').read_text())
        self.candidates=[{k:r['config'][k] for k in SETTINGS} for r in selection['candidate_results']]
        f=HERE/'budget_teacher_results.json';self.main=json.loads(f.read_text()) if f.exists() else {}
        f=HERE/'budget_teacher_selection.json';self.selections=json.loads(f.read_text()) if f.exists() else {}

    def teacher_probe(self):
        self.phase='budget_specific_teacher_selection'
        decide('budget_teacher_protocol','Earlier teachers inherit the n1000 choice; isolate whether selecting the already-prespecified transfer procedure with each lower budget improves teacher and matched-student KD',
            budgets=[50,200],seeds=[42,43,44],teacher_candidates=self.candidates,
            selection='Current seed/budget February accuracy, then macro F1, then lower CE; no higher-budget score used to choose winner',
            students=['public lookup CNN','residual CNN'],KD='Same original labelled inputs, initialization, schedule and alpha.5/T2; only teacher choice changes',
            scope='Budget-specific teacher setting selection within this development-informed campaign; architectures/source-class filtering and candidate design are inherited, so not strict global total-label-cost selection')
        return None,None

    def comparison(self,seed,budget):
        key=f'seed{seed}_n{budget}';arms=dict(self.main.get(key,{}));candidate_results=[]
        original_teacher=Path(self.original[key]['teacher_pretrained'])
        original=json.loads((original_teacher/'metrics.json').read_text())
        for index,settings in enumerate(self.candidates):
            if all(original['config'][k]==v for k,v in settings.items()):
                path,result=original_teacher,original
            else:
                cfg=config('budget_teacher_'+key+f'_candidate{index}','teacher',seed,budget,**settings,
                    protocol='Select teacher transfer procedure using this seed/budget development labels only')
                path,result=self.fit(cfg)
            if result['binding']['initial_parameter_sha256']!=original['binding']['initial_parameter_sha256']:
                raise ValueError('Teacher procedure candidates have different initial parameters')
            arms[f'teacher_budget_candidate{index}']=str(path)
            self.main[key]=dict(arms);write_json(HERE/'budget_teacher_results.json',self.main)
            candidate_results.append((path,result))
        selected,result=max(candidate_results,key=lambda x:(x[1]['validation']['accuracy'],x[1]['validation']['macro_f1'],-x[1]['validation']['cross_entropy']))
        arms['teacher_budgetselected']=str(selected);self.main[key]=dict(arms);write_json(HERE/'budget_teacher_results.json',self.main)
        self.selections[key]=dict(path=str(selected),config=result['config'],validation=result['validation'],
            original_path=str(original_teacher),teacher_gain_pp=100*(result['validation']['macro_f1']-original['validation']['macro_f1']),
            development_rows=result['validation_rows'],rule='Accuracy then macro F1 then lower CE; four inherited prespecified settings, current budget development only')
        write_json(HERE/'budget_teacher_selection.json',self.selections)
        for kind,base in [('embedded_public',self.representations[key]),('residual',self.followups[key])]:
            original_kd=Path(base[kind+'_KD']);original_student=json.loads((original_kd/'metrics.json').read_text())
            if selected==original_teacher:path,student=original_kd,original_student
            else:
                cfg=dict(original_student['config'],name='budget_teacher_'+key+f'_student_{kind}_KD',
                    source_teacher=str(selected),source_teacher_sha256=campaign.digest(selected/'best.pt'),
                    protocol='Only teacher choice changes from the original matched-input student KD')
                path,student=self.fit(cfg,selected)
            ce=json.loads((Path(base[kind+'_CE'])/'metrics.json').read_text())
            if student['binding']['initial_parameter_sha256']!=ce['binding']['initial_parameter_sha256']:
                raise ValueError('Selected-teacher KD differs from CE initialization')
            if student['binding']['train_sha256']!=ce['binding']['train_sha256']:
                raise ValueError('Selected-teacher KD uses different training samples')
            arms[kind+'_selectedteacherKD']=str(path);self.main[key]=dict(arms);write_json(HERE/'budget_teacher_results.json',self.main)
        log('budget_teacher_comparison_complete',comparison=key,selected_teacher=str(selected),teacher_gain_pp=self.selections[key]['teacher_gain_pp'])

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
        write_json(HERE/'budget_teacher_summary.json',dict(status='development_phase_complete' if self.done else 'incomplete',
            expected_rows=42,rows=rows,selections=self.selections,updated_utc=utc(),
            limitations=['Registered paths reuse the original teacher/student when the selected settings are identical; alias rows are not additional fits',
                'Select with current-budget development only, but source filtering and architecture/candidate design were previously informed',
                'Higher development score is selection-biased; frozen temporal evaluation is needed']))


if __name__=='__main__':
    campaign.Campaign=BudgetTeacherCampaign;campaign.main(finalize=False)
