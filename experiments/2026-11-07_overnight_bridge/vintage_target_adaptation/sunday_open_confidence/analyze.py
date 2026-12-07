"""Describe one pre-existing confidence cutoff on Sunday; never fit or run a model."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
VINTAGE = HERE.parent
PROJECT = VINTAGE.parents[2]
THRESHOLD = 0.90


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def dump_table(name, data):
    with (HERE/name).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=data[0])
        writer.writeheader()
        writer.writerows(data)


def load_json(p):
    return json.loads(p.read_text())


def main():
    manifest = load_json(VINTAGE/'score_receipt.json')
    labels = load_json(VINTAGE/'test_label_receipt.json')
    infer = load_json(VINTAGE/'test_inference.json')
    checked = {}
    def bind(p, reference=None):
        digest = sha(p)
        if reference:
            assert digest == reference, p
        checked[str(p.relative_to(PROJECT))] = digest
        return p

    frozen_panel = bind(VINTAGE/'test_panel.npz', labels['panel'])
    bind(VINTAGE/'test_selection.json', infer['selection'])
    assert infer['selection'] == labels['selection']
    bind(VINTAGE/'test_label_receipt.json')
    bind(VINTAGE/'test_inference.json')
    bind(VINTAGE/'score_receipt.json')
    bind(VINTAGE.parent/'earlier_release_only/confidence_only/score_confidence.py')
    frozen_summary = bind(VINTAGE/'summary.csv', manifest['outputs']['summary.csv'])
    with frozen_summary.open() as f:
        previous = {(r['role'],int(r['seed'])):r for r in csv.DictReader(f) if r['rule']=='original'}
    cls = load_json(bind(VINTAGE.parent/'student_support/portable/classes.json'))
    assert len(set(cls)) == 20
    lookup = {name:i for i,name in enumerate(cls)}
    with np.load(frozen_panel) as z:
        ids, y, names = (z[k] for k in ('id','y','app'))
    assert len(ids) == len(np.unique(ids)) == 100000
    np.testing.assert_array_equal(y, [lookup.get(n,-1) for n in names])
    assert dict(Counter(names.tolist())) == labels['counts']
    inside, outside = y >= 0, y < 0
    n, ni, no = len(y), int(inside.sum()), int(outside.sum())
    assert (ni,no) == (66718,33282)
    names_out, src = np.unique(names[outside],return_inverse=True)
    assert len(names_out) == len(set(names.tolist()) - set(cls))
    scores, pairs = [], []
    for role in ('champion','expanded_KD'):
        for seed in [301,302]:
            tag = f'{role}_{seed}'
            packet = infer['checkpoints'][tag]
            p = bind(VINTAGE/f'prob_test_{tag}.npy',packet['probs_sha'])
            i = bind(VINTAGE/f'prob_test_{tag}.ids.npy',packet['id_sha'])
            assert manifest['inputs'][p.name] == sha(p) and manifest['inputs'][i.name] == sha(i)
            np.testing.assert_array_equal(ids, np.load(i))
            q = np.load(p)
            assert q.shape == (n,len(cls)) and np.isfinite(q).all() and (q>=0).all()
            np.testing.assert_allclose(q.sum(1), 1., atol=1e-5)
            pred = q.argmax(1)
            confidence = q.max(1).astype('f8')  # identical comparison dtype to original W47 script
            hit = pred == y
            assert np.isclose(hit.sum()/ni, float(previous[role,seed]['accuracy']), atol=1e-12)
            high = confidence>=THRESHOLD
            for policy, accept in [('all',np.ones(n,dtype=bool)), ('p_ge_0.90', high)]:
                # Truth states are known-right, known-wrong, outside. Decisions are answer or hold.
                ac = int(accept.sum())
                ai, ao = int((accept & inside).sum()), int((accept & outside).sum())
                held_o, kept, lost = no-ao, int((hit & accept).sum()), int((hit & ~accept).sum())
                assert kept+lost == int(hit.sum()) and ac == ai+ao
                tpr = held_o/no
                tnr = ai/ni
                rec=dict(day='2022-11-13',model=role,seed=seed,policy=policy,
                    sample=n,in_scope=ni,out_of_scope=no,answered=ac,held=n-ac,
                    coverage_pct=100*ac/n,answered_in=ai,held_in=ni-ai,
                    answered_outside=ao,held_outside=held_o,
                    oos_hold_rate_pct=100*tpr,in_scope_answer_rate_pct=100*tnr,
                    scope_balanced_accuracy_pct=50*(tpr+tnr),
                    original_in_scope_correct=int(hit.sum()),answered_correct=kept,
                    held_previously_correct=lost,previous_correct_lost_pct=100*lost/hit.sum(),
                    previously_correct_kept_pct=100*kept/hit.sum(),
                    answered_known_wrong=ai-kept,all_answered_wrong=ac-kept,
                    correct_share_of_answers_pct=100*kept/ac,
                    correct_name_per_100k_rows=kept,pct_correct_name_full=100*kept/n)
                # Independent 3 x 2 event count on the same probability file, without threshold tuning.
                truth_state=np.where(outside,2,np.where(hit,0,1))
                mat=np.bincount(2*truth_state+accept.astype('i8'),minlength=6).reshape(3,2)
                np.testing.assert_array_equal(mat,[[lost,kept],[ni-ai-lost,ai-kept],[held_o,ao]])
                scores.append(rec)
            code=src*len(cls)+pred[outside]
            all_pairs=np.bincount(code,minlength=len(cls)*len(names_out)).reshape(-1,20)
            high_pairs=np.bincount(code[high[outside]],minlength=all_pairs.size).reshape(-1,20)
            assert all_pairs.sum()==no and high_pairs.sum()==ao
            for si, pi in zip(*np.nonzero(all_pairs)):
                a = int(all_pairs[si,pi]); h = int(high_pairs[si,pi])
                pairs.append(dict(model=role,seed=seed,out_of_scope_truth=names_out[si],
                     output_if_answered=cls[pi],all_count=a,high_confident_count=h,held_count=a-h))
    dump_table('metrics.csv',scores)
    dump_table('oos_source_output.csv',pairs)
    receipt=dict(day='2022-11-13',source_rows=n,true_inside=ni,true_outside=no,
                 unique_inside=len(np.unique(y[inside])),unique_outside=len(names_out),
                 rules=['all','max probability >= 0.90'],checks=checked,
                 accuracy_original_verified=4,input_probability_rows=4*n, model_runs=0,
                 outputs={f:sha(HERE/f) for f in ['PLAN.md','analyze.py','metrics.csv','oos_source_output.csv']})
    (HERE/'receipt.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n')
    for s in scores:
        print(s['model'],s['seed'],s['policy'],s['answered'],s['held_outside'],s['answered_outside'],s['held_previously_correct'],s['answered_correct'],round(s['coverage_pct'],2),round(s['correct_share_of_answers_pct'],2),round(s['scope_balanced_accuracy_pct'],2))

if __name__ == '__main__':
    main()
