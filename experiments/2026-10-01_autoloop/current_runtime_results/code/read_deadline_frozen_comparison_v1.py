"""Read three completed matched heads and their unchanged original teacher anchor."""
import csv
import json
from pathlib import Path
from statistics import mean


def main():
    root=Path(__file__).resolve().parent/'current_runtime_results'
    read=lambda p:json.loads(p.read_text())
    public=read(root/'deadline_frozen_public/summary.json')
    teacher=read(root/'deadline_frozen_teacher/summary.json')
    pooled=read(root/'deadline_frozen_public_pooled/summary.json')
    assert public['status']==teacher['status']==pooled['status']=='stage_complete'
    for key in ['head','classes','train_sha256','validation_sha256','evaluation_sha256','teacher_checkpoint_sha256','versions']:
        assert public['plan'][key]==teacher['plan'][key]==pooled['plan'][key],key
    rows=[]
    for label,study,key in [('public_features_C1',public,'groups'),('public_pooled_C1',pooled,'groups'),('teacher_features_C1',teacher,'groups'),('original_teacher',teacher,'teacher_groups')]:
        for row in study['rows']:
            for group,a in row[key].items():
                q=next(x for x in a['matched'] if x['target_known_retention']==.9)
                rows.append(dict(model=label,month=row['month'],group=group,rows=a['rows'],
                    macro_f1=a['metrics']['natural']['macro_f1'],known_retention=a['operating']['known_coverage'],
                    named_far_fixed=a['breakdown']['named_unknown_apps']['accept_rate'],named_far90=q['named_false_accept'],
                    outside_far90=q['outside_false_accept'],accepted_accuracy90=q['accepted_known_accuracy'],named_auroc=a['named_auroc']))
    measures=[k for k in rows[0] if k not in ['model','month','group','rows']]
    means=[]
    for label in dict.fromkeys(r['model'] for r in rows):
        for group in dict.fromkeys(r['group'] for r in rows):
            subset=[r for r in rows if r['model']==label and r['group']==group];assert len(subset)==3
            means.append(dict(model=label,group=group,**{k:mean(r[k] for r in subset) for k in measures}))
    out=root/'deadline_frozen_teacher'
    with (out/'comparison.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    result=dict(rows=rows,monthly_means=means,averaging='Equal weight across three months; not pooled predictions.',
        limitations='Observed/adaptive cohorts. C1 heads share training/calibration/protocol; representations carry different training histories. Original OE head comparison changes head training as well. Matched-retention scores use diagnostic evaluation thresholds.')
    (out/'readout.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(means,indent=2))


if __name__=='__main__':main()
