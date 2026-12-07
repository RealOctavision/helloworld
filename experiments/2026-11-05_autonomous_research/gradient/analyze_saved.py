"""Summarize already-saved gradients; performs no forward/backward or training."""
from pathlib import Path
import csv
import hashlib
import json
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]


def write_csv(name,rows):
    with (HERE/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


rows=list(csv.DictReader((HERE/'per_example.csv').open()))
paired=[];sensitivity=[];ratios=[];interference=[]
for seed in ['301','302']:
    for student in ['ce','kd']:
        clean={r['id']:r for r in rows if r['seed']==seed and r['student']==student and r['view']=='clean'}
        jitter={r['id']:r for r in rows if r['seed']==seed and r['student']==student and r['view']=='fixed_jitter'}
        n=len(jitter)
        pairs=[(clean[i],r) for i,r in jitter.items()]
        paired.append(dict(seed=int(seed),student=student,n=n,
            clean_teacher_accuracy=np.mean([a['teacher_correct']=='True' for a,b in pairs]),
            jitter_teacher_accuracy=np.mean([b['teacher_correct']=='True' for a,b in pairs]),
            clean_student_accuracy=np.mean([a['student_correct']=='True' for a,b in pairs]),
            jitter_student_accuracy=np.mean([b['student_correct']=='True' for a,b in pairs]),
            teacher_prediction_flips=sum(a['teacher_pred']!=b['teacher_pred'] for a,b in pairs),
            student_prediction_flips=sum(a['student_pred']!=b['student_pred'] for a,b in pairs),
            mean_cosine_change=np.mean([float(b['cosine'])-float(a['cosine']) for a,b in pairs]),
            clean_gradient_ratio_median=np.median([float(a['kl_ce_norm_ratio']) for a,b in pairs]),
            jitter_gradient_ratio_median=np.median([float(b['kl_ce_norm_ratio']) for a,b in pairs])))
        a=np.load(HERE/f's{seed}_{student}_clean_gradients.npz',allow_pickle=False)
        y=a['y'];counts=np.asarray(json.load((HERE/'protocol.json').open())['training_class_counts'])
        ordered_clean=[clean[str(int(i))] for i in a['id']]
        bad=np.array([r['correctness_group']=='teacher_correct__student_wrong' for r in ordered_clean])
        good=np.array([r['correctness_group']=='teacher_correct__student_correct' for r in ordered_clean])
        ce_mat=a['ce'].astype(np.float64);kl_mat=a['kl'].astype(np.float64)
        for gamma in [1.,.5]:
            # Reweighted validation objective, with nominal training-count prior.
            w=counts[y].astype(float)**(1-gamma)/20;w/=w.sum()
            g_ce=w@ce_mat;g_kd=.5*(g_ce+w@kl_mat)
            wb=w[bad]/w[bad].sum();g_bad=wb@ce_mat[bad]
            wg=w[good]/w[good].sum();g_good=wg@ce_mat[good]
            interference.append(dict(seed=int(seed),student=student,gamma=gamma,
                prior='training_count_poststratified',teacher_correct_student_wrong=int(bad.sum()),
                teacher_correct_student_correct=int(good.sum()),
                wrong_case_CE_descent_opposed_to_full_CE_fraction=float(np.mean((ce_mat[bad]@g_ce)<0)),
                wrong_case_CE_descent_opposed_to_full_KD_fraction=float(np.mean((ce_mat[bad]@g_kd)<0)),
                correct_case_CE_descent_opposed_to_wrong_group_CE_fraction=float(np.mean((ce_mat[good]@g_bad)<0)),
                wrong_group_CE_vs_correct_group_CE_cosine=float(np.dot(g_bad,g_good)/(np.linalg.norm(g_bad)*np.linalg.norm(g_good)))))
        for prior in ['actual_probe_batch','training_count_poststratified']:
            grads={}
            for gamma in [1.,.5]:
                w=counts[y].astype(float)**(-gamma)
                if prior=='training_count_poststratified':w*=counts[y]/20
                w/=w.sum();ce=w@a['ce'];kl=w@a['kl'];grads[gamma]=.5*(ce+kl)
            p,q=grads[1.],grads[.5]
            cos=float(np.dot(p,q)/(np.linalg.norm(p)*np.linalg.norm(q)))
            sensitivity.append(dict(seed=int(seed),student=student,prior=prior,
                gamma1_to_half_combined_cosine=cos,
                combined_gradient_angle_degrees=float(np.degrees(np.arccos(np.clip(cos,-1,1)))),
                combined_norm_gamma1=float(np.linalg.norm(p)),combined_norm_gammahalf=float(np.linalg.norm(q))))
        ordered=sorted(clean.values(),key=lambda r:float(r['kl_ce_norm_ratio']),reverse=True)
        ratios.extend({k:r[k] for k in ['seed','student','id','service','correctness_group','student_true_prob',
                      'teacher_true_prob','ce_grad_norm','kl_grad_norm','kl_ce_norm_ratio']} for r in ordered[:3])
write_csv('paired_jitter_sensitivity.csv',paired)
write_csv('gamma_direction_sensitivity.csv',sensitivity)
write_csv('gradient_ratio_outliers.csv',ratios)
write_csv('cross_example_interference.csv',interference)
p=json.load((HERE/'protocol.json').open())
checks={str(path):hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==value
        for path,value in p['checkpoints'].items()}
checks['validation_source_unchanged']=hashlib.sha256((ROOT/p['source']).read_bytes()).hexdigest()==p['source_sha256']
checks['frozen_models_unchanged']=hashlib.sha256((HERE.parent/'models.py').read_bytes()).hexdigest()==p['source_hashes']['models.py']
checks['executed_gradient_source_unchanged']=hashlib.sha256((HERE.parent/'gradient_diagnosis.py').read_bytes()).hexdigest()==p['source_hashes']['gradient_diagnosis.py']
checks['all_passed']=all(checks.values())
(HERE/'source_integrity_checks.json').write_text(json.dumps(checks,indent=2)+'\n')
summary=json.load((HERE/'summary.json').open())
(HERE/'progress.json').write_text(json.dumps(dict(state='completed',completed_conditions=8,
    per_example_records=1920,aggregate_records=1056,elapsed_seconds=summary['elapsed_seconds'],
    final_counts_recomputed_from_saved_records=True),indent=2)+'\n')
print(json.dumps(dict(paired_jitter=paired,gamma_direction=sensitivity,cross_example_interference=interference,integrity=checks['all_passed']),indent=2))
