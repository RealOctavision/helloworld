"""Summarize selected teacher/student systems and diagnose changed Google20 predictions."""
import csv
import json
from pathlib import Path

import numpy as np

from route import DEV, TEST, HERE, D, HIST, ROLES, read, sha


def store(name, rows):
    with (HERE / name).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summary_and_changes():
    source = read(HERE/'gates.json')['choice']
    labels = read(HIST.parent/'2026-11-05_all_services/inventory.json')['classes']
    scores = list(csv.DictReader((HERE/'metrics.csv').open()))
    service = list(csv.DictReader((HERE/'services.csv').open()))
    gaps, contributions, changed_pairs, disagreement = [], [], [], []
    for pop in (*DEV, *TEST):
        for seed in (501,502):
            block = { (r['role'],r['scope'],r['mode'],r['guard']):r for r in scores
                     if r['population']==pop and int(r['seed'])==seed }
            scoped = {(r['role'],r['scope'],r['mode'],r['guard'],r['service']):r for r in service
                      if r['population']==pop and int(r['seed'])==seed}
            with np.load(HERE/f'predictions/{pop}_{seed}.npz') as pred:
                for scope in ('google','nongoogle','both'):
                    arms = {}
                    for role in ROLES:
                        mode = source[role][scope]['chosen']
                        arms[role] = ('none','baseline','none') if mode=='baseline' else (scope, mode, 'guard')
                    teachers, students = (block[role,*arms[role]] for role in ROLES)
                    for metric in ('natural','uniform'):
                        baseline_gap = float(block['teacher','none','baseline','none'][metric])-float(block['student','none','baseline','none'][metric])
                        tg, sg = float(teachers[metric]), float(students[metric])
                        gaps.append(dict(population=pop,seed=seed,scope=scope,metric=metric,teacher=arms['teacher'][1],
                                         student=arms['student'][1],teacher_pct=tg,student_pct=sg,gap_pp=tg-sg,
                                         gap_change_pp=tg-sg-baseline_gap))
                y, w = pred['y'], pred['weight']
                for role in ROLES:
                    base = pred[role+'_base']
                    for scope in ('google','nongoogle'):
                        candidate = pred[role+'__'+scope+'__blend__guard']
                        for i, cls in enumerate(labels):
                            raw = scoped[role,'none','baseline','none',cls]
                            revised = scoped[role,scope,'blend','guard',cls]
                            effect = float(revised['f1'])-float(raw['f1'])
                            if abs(effect)<1e-12: continue
                            ch = candidate!=base
                            # Includes changes in false positives originating from any of the 53 services.
                            credited_tp = w[ch&(y==i)&(candidate==i)].sum()
                            new_fn = w[ch&(y==i)&(base==i)].sum()
                            fp_away = w[ch&(y!=i)&(base==i)].sum()
                            fp_new = w[ch&(y!=i)&(candidate==i)].sum()
                            contributions.append(dict(population=pop,seed=seed,role=role,scope=scope,service=cls,
                                                      f1_before=float(raw['f1']),f1_after=float(revised['f1']),delta_pp=effect,
                                                      contribution_macro_pp=effect/53,weighted_recovered_tp=credited_tp,
                                                      weighted_lost_tp=new_fn,weighted_fp_removed=fp_away,weighted_fp_added=fp_new))
                        # Identify true service / old guess / new guess combinations. Only aggregate nonzero cells.
                        ch = candidate!=base
                        combos = y[ch].astype('i8')*53**2 + base[ch].astype('i8')*53 + candidate[ch]
                        count = np.bincount(combos,minlength=53**3)
                        mass = np.bincount(combos,weights=w[ch],minlength=53**3)
                        for index in np.argsort(-mass,kind='stable')[:10]:
                            if mass[index]==0: break
                            truth, old, new = np.unravel_index(index,(53,53,53))
                            changed_pairs.append(dict(population=pop,seed=seed,role=role,scope=scope,truth=labels[truth],
                                                      old=labels[old],new=labels[new],rows=count[index],mass=mass[index],
                                                      was_correct=truth==old,now_correct=truth==new))
                        hard = pred[role+'__'+scope+'__hard__guard']
                        disagree = hard != base
                        disagreement.append(dict(population=pop,seed=seed,role=role,scope=scope,
                             rows=int(disagree.sum()),mass=w[disagree].sum(),
                             share_original_correct=100*w[disagree & (base==y)].sum()/w[disagree].sum(),
                             share_expert_correct=100*w[disagree & (hard==y)].sum()/w[disagree].sum(),
                             share_neither_correct=100*w[disagree&(base!=y)&(hard!=y)].sum()/w[disagree].sum()))
    store('selected_gaps.csv',gaps)
    store('service_contributions.csv',contributions)
    store('changed_pairs_top10.csv',changed_pairs)
    store('hard_disagreements.csv',disagreement)


def remaining_errors():
    chosen = read(HERE/'gates.json')['choice']['student']['nongoogle']['chosen']
    assert chosen == 'blend'
    cohorts = read(HIST/'protocol.json')['cohorts']
    region = np.zeros(53, dtype='u1')
    region[cohorts['google20']['codes']] = 1
    region[cohorts['nongoogle13']['codes']] = 2
    rows = []
    for pop in (*DEV, *TEST):
        for seed in (501, 502):
            with np.load(HERE/f'predictions/{pop}_{seed}.npz') as pred:
                y, w, base = pred['y'], pred['weight'], pred['student_base']
                final = pred['student__nongoogle__blend__guard']
                wrong = final != y
                for scope, regions in [('nongoogle', [2]), ('both', [1, 2])]:
                    target = np.isin(region[y], regions)
                    right_region = target & (region[y] == region[base])
                    across_boundary = target & (region[y] != region[base])
                    assert np.array_equal(np.ones(len(y), bool), right_region | across_boundary | ~target)
                    for key, mask in [('same_expert', right_region), ('wrong_expert_region', across_boundary),
                                      ('outside_covered_services', ~target)]:
                        rows.append(dict(population=pop, seed=seed, measured_after='student_nongoogle_blend',
                                         scope=scope, placement=key, all_errors=int(wrong.sum()),
                                         weighted_all_errors=float(w[wrong].sum()), rows=int((mask & wrong).sum()),
                                         weighted_share_pct=100*w[mask & wrong].sum()/w[wrong].sum()))
    store('remaining_errors.csv', rows)


if __name__ == '__main__':
    summary_and_changes()
    remaining_errors()
