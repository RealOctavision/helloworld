"""Fit the unchanged operating policy separately and score aligned historical panels."""
import argparse
import csv
from pathlib import Path
import sys
import time

import joblib
import numpy as np
import torch

from train import OUT, P, SEEDS, ARM, st
sys.path[:0] = [str(st.D/'review'), str(st.D/'errors')]
from contrasts import internal
from models import make_general, general
from fixed_assessment import cohort_data, save_csv
from setup_kd import atomic_npz

PANELS = {'S_May': ('may_S','MayS'), '202504_reference':('202504','202504'),
          '202505_reference':('202505','202505')}
CONFIG = 'macro/0.03'


def calibration_data():
    dd = st.rc.read(P/'decision.json')
    assert dd['config'] == CONFIG and dd['script'] == st.rc.sha(P/'assess.py')
    splits = st.D/'errors/signals/dev_splits.npz'
    assert dd['split'] == st.rc.sha(splits)
    inputs, labels, ids, mos = [], [], [], []
    for month in (202407,202411,202503):
        with np.load(st.BASE/f'val_{month}.npz') as a:
            inputs.append(a['X']); labels.append(a['y']); ids.append(a['id'])
            mos.append(np.full(len(ids[-1]), month))
    with np.load(splits) as a:
        np.testing.assert_array_equal(np.concatenate(ids), a['id'])
        fit = a['fit']
    assert fit.sum() == dd['fit_rows'] == 52061
    return [np.concatenate(v)[fit] for v in (inputs, labels, mos)]


def panel_data(tag, source):
    short, overlap_key = PANELS[tag]
    x, y, ids, day, prior = cohort_data(tag)
    with np.load(st.D/f'errors/signals/{short}.npz') as z:
        for k,v in [('id',ids),('y',y),('day',day)]:
            np.testing.assert_array_equal(z[k],v)
        w = z['weight']
        np.testing.assert_allclose(w, (prior / np.bincount(y,minlength=20))[y], rtol=1e-6)
    with np.load(st.D/'compact/audit'/f'{tag.split("_")[0] if short!="may_S" else tag}.npz') as z:
        np.testing.assert_array_equal(z['id'], ids)
        keep = z['keep_mixed']
    with np.load(st.D/f'teacher/overlap/{overlap_key}_matches.npz') as z:
        keep = keep & ~z['extended']
    teacher = st.D/f'pair_policy/predictions/{short}_champion_{source}.npz'
    with np.load(teacher) as a:
        assert str(a['freeze']) == st.rc.sha(st.D/'pair_policy/selected.json')
        np.testing.assert_array_equal(a['id'], ids)
        predictions = {k: a[k] for k in ('raw','natural')}
    return dict(x=x, y=y, id=ids, day=day, w=w, keep=keep, teacher=predictions)


def bootmetrics(y, pred, weights, group, draws):
    k = draws.shape[1]
    indices = (group*400+y.astype('i8')*20+pred.astype('i8'))
    dates = np.bincount(indices, weights=weights, minlength=k*400).reshape(k,400)
    return internal((draws@dates).reshape(-1,20,20), None)


def score(panel, student, tag, source, fit_seed):
    rows = []
    for subset, keep in [('all', np.ones(len(panel['id']),bool)), ('exclude_seen', panel['keep'])]:
        y, w = panel['y'][keep], panel['w'][keep]
        days, g = np.unique(panel['day'][keep], return_inverse=True)
        k = len(days)
        draws = np.r_[np.ones((1,k)),np.random.default_rng(20261107).multinomial(k,np.full(k,1/k),1000)]
        for rule in ('raw','natural'):
            teacher = bootmetrics(y,panel['teacher'][rule][keep],w,g,draws)
            small = bootmetrics(y,student[rule][keep],w,g,draws)
            add = 500 if rule=='natural' else 0
            ratio = (3130618+add)/(443528+add)
            for metric in ('natural','uniform','accuracy'):
                gap = 100*(teacher[metric] - small[metric])
                lo, hi = np.quantile(gap[1:],[.025,.975])
                rows.append(dict(population=tag, subset=subset, teacher_seed=source, student_seed=fit_seed,
                    policy=rule, metric=metric, n=len(y), weighted_n=w.sum(), days=k, teacher=100*teacher[metric][0],
                    student=100*small[metric][0], gap_pp=gap[0], lo=lo, hi=hi, ratio=ratio,
                    within_2pp=bool(gap[0]<=2), upper_within_2pp=bool(hi<=2)))
    if source == fit_seed:
        with (P/f'{tag}_goals.csv').open() as f: orig=list(csv.DictReader(f))
        for row in rows:
            if row['metric']=='accuracy':continue
            a = next(r for r in orig if int(r['seed'])==source and r['subset']==row['subset'] and
                     r['rule']==('teacher' if row['policy']=='raw' else 'teacher__natural') and r['metric']==row['metric'])
            np.testing.assert_allclose([row[k] for k in ['student','teacher','gap_pp','lo','hi']],
                                       [float(a[k]) for k in ['student','teacher','gap_pp','gap_day_low','gap_day_high']],
                                       atol=1e-8,rtol=0)
    return rows


def run(source):
    folder = OUT/f't{source}'
    folder.mkdir(exist_ok=True)
    train_x, train_y, month = calibration_data()
    panels = {tag: panel_data(tag,source) for tag in PANELS}
    ordered = [source, *(s for s in SEEDS if s!=source)]
    for fit_seed in ordered:
        ck = (P if source==fit_seed else folder) / f'{ARM}_{fit_seed}.pt'
        while not ck.with_suffix('.json').exists():
            time.sleep(15)
        receipt = st.rc.read(ck.with_suffix('.json'))
        assert receipt['sha'] == st.rc.sha(ck)
        net = st.load_base(source,source,'KD')
        assert st.weights_hash(net) == receipt['parent']
        net.load_state_dict(torch.load(ck,weights_only=True,map_location='cpu'))
        assert sum(p.numel() for p in net.parameters())==443528
        calfile = folder/f'cal_{fit_seed}.joblib'
        if not calfile.exists():
            q = st.rc.infer(net,train_x)
            cal = make_general(q, train_y, month)
            tmp = calfile.with_suffix('.tmp')
            joblib.dump(cal,tmp,compress=3);tmp.replace(calfile)
        else:cal=joblib.load(calfile)
        rows = []
        for tag,panel in panels.items():
            target = folder / f'pred_{fit_seed}_{tag}.npz'
            if not target.exists():
                q = st.rc.infer(net,panel['x'])
                preds = {'raw':q.argmax(1).astype('u1'),'natural':general(q,cal,CONFIG).argmax(1).astype('u1')}
                if source==fit_seed:
                    with np.load(P/f'{tag}_s{source}.npz') as z:
                        np.testing.assert_array_equal(z['id'],panel['id'])
                        np.testing.assert_array_equal(z[ARM],preds['raw'])
                        np.testing.assert_array_equal(z[ARM+'__natural'],preds['natural'])
                atomic_npz(target, id=panel['id'], ck=receipt['sha'],cal=st.rc.sha(calfile),**preds)
            with np.load(target) as z:
                np.testing.assert_array_equal(z['id'], panel['id'])
                assert str(z['ck']) == receipt['sha'] and str(z['cal']) == st.rc.sha(calfile)
                preds = {k:z[k] for k in ('raw','natural')}
            rows += score(panel, preds, tag, source, fit_seed)
            print('scored',source,fit_seed,tag,flush=True)
        save_csv(folder/f'scores_{fit_seed}.csv',rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source',type=int,choices=(301,302))
    st.setup()
    run(parser.parse_args().source)
