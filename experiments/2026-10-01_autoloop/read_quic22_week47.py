"""Read the five fixed checkpoints without selecting or refitting on Week47."""
import csv
import hashlib
import json
from pathlib import Path
from read_score_probe import metrics


def main(root):
    source=root/'summary.json';study=json.loads(source.read_text())
    cohort=json.loads((root/'cohort_manifest.json').read_text())
    assert study['status']==cohort['status']=='stage_complete' and len(study['rows'])==5
    assert study['plan']['cohort_sha256']==cohort['cohort_sha256']
    rows=[]
    for model in study['rows']:
        assert model['calibration']['validation_prediction_replay_exact']
        assert model['calibration']['original_msp_threshold_exact']
        for name,groups in model['groups'].items():
            group=groups['all'];assert group['rows']==200000
            assert group['breakdown']['named_unknown_apps']['rows']==71245
            assert group['breakdown']['background']['rows']==28755
            rows.append(dict(label=model['label'],score=name,**metrics(group),
                balanced_f1=group['metrics']['balanced']['macro_f1']))
    assert len(rows)==10
    lookup={(r['label'],r['score']):r for r in rows}
    differences={}
    for role in ['clean','joint']:
        for score in ['msp','entropy']:
            before=lookup[role+'_frozen',score];after=lookup[role+'_trainable',score]
            differences[role+'_'+score]={k:100*(after[k]-before[k]) for k in after if k not in ['label','score']}
    report=dict(status='stage_complete',rows=rows,trainable_minus_frozen_pp=differences,
        new_fits=0,source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        cohort_sha256=cohort['cohort_sha256'],limitations=study['plan']['limitations'])
    (root/'readout.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    with (root/'comparison.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main(Path(__file__).resolve().parent/'current_runtime_results/cross_period_quic22')
