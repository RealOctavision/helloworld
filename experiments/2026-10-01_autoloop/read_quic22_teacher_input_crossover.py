"""Read out the completed paired input crossover without fitting or forwarding."""
import csv,hashlib,json,statistics
from pathlib import Path

ROOT=Path(__file__).resolve().parent/'current_runtime_results'
READ=lambda p:json.loads(p.read_text())
SHA=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest()


def main():
    folder=ROOT/'quic22_teacher_input_crossover';study=READ(folder/'summary.json');process=READ(ROOT/'quic22_teacher_input_crossover_process.json')
    assert study['status']=='stage_complete' and process['exit_code']==0 and len(study['rows'])==48 and len(study['paired_input_effects'])==24
    assert study['new_test_forwards']==21 and study['reused_conditions']==27 and study['parameters_unchanged']
    periods={'2025_MarchMay':['202503','202504','202505'],'2022_Week47':['QUIC22_Week47']};means=[];effects=[];classes=[]
    for period,cohorts in periods.items():
        for model in study['plan']['models']:
            for mode in ['full','1000ms']:
                rows=[r for r in study['rows'] if r['cohort'] in cohorts and (r['model'],r['input_mode'])==(model,mode)]
                assert len(rows)==3*len(cohorts)
                means.append(dict(period=period,model=model,input_mode=mode,conditions=len(rows),f1=statistics.mean(r['metrics']['macro_f1'] for r in rows),accuracy=statistics.mean(r['metrics']['accuracy'] for r in rows)))
            paired=[r for r in study['paired_input_effects'] if r['cohort'] in cohorts and r['model']==model]
            effects.append(dict(period=period,model=model,f1_delta_1s_minus_full_pp=statistics.mean(r['f1_delta_1s_minus_full_pp'] for r in paired),accuracy_delta_1s_minus_full_pp=statistics.mean(r['accuracy_delta_1s_minus_full_pp'] for r in paired),
                seed_f1_delta_pp={str(seed):statistics.mean(r['f1_delta_1s_minus_full_pp'] for r in paired if r['seed']==seed) for seed in [42,43,44]},
                changed_predictions_mean=statistics.mean(r['changed_predictions'] for r in paired),correct_to_wrong_mean=statistics.mean(r['correct_to_wrong'] for r in paired),wrong_to_correct_mean=statistics.mean(r['wrong_to_correct'] for r in paired)))
            for i,label in enumerate(paired[0]['per_class']):
                classes.append(dict(period=period,model=model,name=label['name'],support_per_cohort_mean=statistics.mean(r['per_class'][i]['support'] for r in paired),full_f1=statistics.mean(r['per_class'][i]['full_f1'] for r in paired),limited_f1=statistics.mean(r['per_class'][i]['limited_f1'] for r in paired)))
    gaps=[]
    for model in study['plan']['models']:
        for mode in ['full','1000ms']:
            recent=next(r for r in means if (r['period'],r['model'],r['input_mode'])==('2025_MarchMay',model,mode));old=next(r for r in means if (r['period'],r['model'],r['input_mode'])==('2022_Week47',model,mode))
            gaps.append(dict(model=model,input_mode=mode,old_minus_recent_f1_pp=100*(old['f1']-recent['f1'])))
    result=dict(status='stage_complete',source_summary_sha256=SHA(folder/'summary.json'),reader_sha256=SHA(Path(__file__)),means=means,input_effects=effects,temporal_gaps=gaps,per_class=classes,
        actual_new_forward_executions_including_failed_attempt=42,unique_new_forward_conditions=21,reused_conditions=27,new_neural_fits=0,
        weighting='Equalweight for each seed and recentmonth. Identicalknown cohort rows withper-class supports shown; no confidenceintervalclaim.',
        protocol_correction='The initialfailedsourcev1 limitation incorrectly said validationinput alsochanged. Allsix actualconfigs verify selection_input=1000ms. V2corrects the text; botharms shareFebruary1sselectioncriterion butselectdifferentepochs.',
        limitations=study['plan']['limitations'])
    (folder/'readout.json').write_text(json.dumps(result,indent=2)+'\n')
    for name,rows in [('means.csv',means),('per_class.csv',classes)]:
        with (folder/name).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(json.dumps({k:result[k] for k in ['means','input_effects','temporal_gaps']},indent=2))


if __name__=='__main__':main()
