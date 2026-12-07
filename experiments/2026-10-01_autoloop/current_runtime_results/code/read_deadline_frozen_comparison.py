"""Read completed fixed heads and their unchanged teacher anchor."""
import argparse,csv,hashlib,json
from pathlib import Path
from statistics import mean


def main(native256=False):
    root=Path(__file__).resolve().parent/'current_runtime_results'
    read=lambda p:json.loads(p.read_text())
    sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
    studies={name:read(root/name/'summary.json') for name in ['deadline_frozen_public','deadline_frozen_public_pooled','deadline_frozen_teacher']}
    public,pooled,teacher=[studies[k] for k in ['deadline_frozen_public','deadline_frozen_public_pooled','deadline_frozen_teacher']]
    assert all(x['status']=='stage_complete' for x in studies.values())
    for key in ['head','classes','train_sha256','validation_sha256','evaluation_sha256','teacher_checkpoint_sha256','versions']:
        assert public['plan'][key]==teacher['plan'][key]==pooled['plan'][key],key
    records=[]
    for label,study,key in [('public_features_C1',public,'groups'),('public_pooled_C1',pooled,'groups'),('teacher_features_C1',teacher,'groups'),('original_teacher',teacher,'teacher_groups')]:
        records.extend((label,r['month'],r[key]) for r in study['rows'])
    if native256:
        native=read(root/'deadline_frozen_native256/summary.json');past=read(root/'deadline_frozen_quic22/summary.json')
        assert native['status']==past['status']=='stage_complete' and len(native['rows'])==4
        assert read(root/'deadline_frozen_native256_process.json')['exit_code']==0
        for key in ['head','classes','train_sha256','validation_sha256']:assert native['plan'][key]==public['plan'][key],key
        assert all(native['plan']['versions'][k]==v for k,v in public['plan']['versions'].items())
        assert all(native['plan']['cohort_sha256'][k]==v for k,v in public['plan']['evaluation_sha256'].items())
        assert native['plan']['cohort_sha256']['QUIC22_Week47']==past['plan']['cohort_sha256']
        records.extend(('native256_C1',r['cohort'],r['groups']) for r in native['rows'])
        labels={'deadline_frozen_public':'public_features_C1','deadline_frozen_public_pooled':'public_pooled_C1','deadline_frozen_teacher':'teacher_features_C1'}
        records.extend((labels[r['label']],'QUIC22_Week47',r['groups']) for r in past['rows'])
        records.append(('original_teacher','QUIC22_Week47',past['teacher_baseline']['groups']['msp']))
        studies.update(deadline_frozen_native256=native,deadline_frozen_quic22=past)
    rows=[]
    for label,month,groups in records:
        for group,a in groups.items():
            q=next(x for x in a['matched'] if x['target_known_retention']==.9)
            rows.append(dict(model=label,month=month,group=group,rows=a['rows'],macro_f1=a['metrics']['natural']['macro_f1'],known_retention=a['operating']['known_coverage'],named_far_fixed=a['breakdown']['named_unknown_apps']['accept_rate'],named_far90=q['named_false_accept'],outside_far90=q['outside_false_accept'],accepted_accuracy90=q['accepted_known_accuracy'],named_auroc=a['named_auroc']))
    measures=[k for k in rows[0] if k not in ['model','month','group','rows']]
    periods={'2025_MarchMay':['202503','202504','202505']}
    if native256:
        periods['2022_Week47']=['QUIC22_Week47'];assert len(rows)==35
    means=[]
    for period,months in periods.items():
        for label in dict.fromkeys(r['model'] for r in rows):
            for group in dict.fromkeys(r['group'] for r in rows):
                subset=[r for r in rows if r['model']==label and r['group']==group and r['month'] in months]
                if not subset:continue
                assert len(subset)==len(months)
                entry=dict(model=label,group=group,**{k:mean(r[k] for r in subset) for k in measures})
                if native256:entry['period']=period
                means.append(entry)
    out=root/('deadline_frozen_native256' if native256 else 'deadline_frozen_teacher')
    with (out/'comparison.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    result=dict(rows=rows,monthly_means=means,source_summary_sha256={name:sha(root/name/'summary.json') for name in studies},reader_sha256=sha(Path(__file__)),averaging='Equalweight acrossrecentthree months; pastcohort separately; not pooledpredictions.',limitations='Observedadaptivecohorts. C1 heads share training/calibration/protocol; representations carrydifferenttraininghistories. OriginalOE headcomparisonchangesheadtrainingaswell. Matched-retention uses diagnosticevaluationthresholds.')
    (out/'readout.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(means,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--native256',action='store_true');main(p.parse_args().native256)
