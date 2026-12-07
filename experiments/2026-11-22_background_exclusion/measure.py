"""Score the named 50 services on the fixed natural-frequency evaluations."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.special import expit

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
OLD = EXP / '2026-11-21_macro95'
WIDE = EXP / '2026-11-22_widehead_macro95'
RANKED = EXP / '2026-11-22_matched_weak20/cache'
BACKGROUND = {'default-background', 'google-background', 'facebook-background'}


def score_matrix(y, pred, n):
    return np.bincount(n*y.astype('int64')+pred,minlength=n*n).reshape(n,n)


def macro(cm, labels):
    tp = np.diag(cm)[labels]
    denominator = cm.sum(0)[labels] + cm.sum(1)[labels]
    assert np.all(denominator > 0)
    return float(np.mean(2 * tp / denominator))


def evaluate(arm):
    folder = {'old':OLD,'w815':WIDE,'w816':WIDE/'seeds/w816','w817':WIDE/'seeds/w817'}[arm]
    sys.path.insert(0, str(folder))
    from train import CACHE, SOURCE, Inputs, corrections, decide, read
    from reference import mem_delta
    config=json.loads((folder/'selected.json').read_text())
    labels=config['labels']
    fg=np.array([v not in BACKGROUND for v in labels])
    assert fg.sum()==50
    choice=config['choice']
    ref=config['base']
    summary={}
    for part in ('test','blind'):
        archive=CACHE/part
        y=read(archive,'y')
        pred=read(folder,part+'_pred')
        fgrows=np.flatnonzero(fg[y])
        forced=pred[fgrows].copy()
        replace=np.flatnonzero(~fg[forced])
        ix=fgrows[replace]
        if arm=='old':
            ranked=read(RANKED/part,'top')[ix]
            assert np.array_equal(ranked[:,0],pred[ix])
            assert fg[ranked].any(axis=1).all()
            forced[replace]=ranked[np.arange(len(ix)),fg[ranked].argmax(1)]
        else:
            store=archive if part=='blind' else SOURCE/'test'
            originals=ix if part=='blind' else read(archive,'ix')[ix]
            assert np.array_equal(read(store,'y')[originals],y[ix])
            data=Inputs(read(store,'X'),read(store,'s'),read(archive,'z')[ix],originals)
            delta=choice['class_weight']*corrections(data)+choice['reference_weight']*mem_delta(data)
            assert np.array_equal(pred[ix],decide(data,delta,(1.,choice['utility']),ref))
            base_odds=data.odds+delta
            freq=(np.array(ref['predicted'])+ref['support'])/sum(ref['support'])
            util=(expit(base_odds)-np.array(ref['f1'])[data.top]/2)/(freq[data.top]**choice['utility']) if choice['utility'] else base_odds
            assert fg[data.top].any(1).all()
            util[~fg[data.top]]=-np.inf
            forced[replace]=data.top[np.arange(len(ix)),util.argmax(1)]
        assert fg[forced].all()
        cm=score_matrix(y,pred,len(labels))
        keep=score_matrix(y[fgrows],pred[fgrows],len(labels))
        closed=score_matrix(y[fgrows],forced,len(labels))
        known=json.loads((folder/(part+'.json')).read_text())['after']['macro_f1']
        whole=macro(cm,np.ones(len(labels),dtype=bool))
        assert np.isclose(whole,known,atol=1e-12,rtol=0)
        result=dict(rows=len(y),service_rows=len(fgrows),background_rows=int((~fg[y]).sum()),
                    full53=whole,only_average_named50=macro(cm,fg),foreground_rows_with_background_answers=macro(keep,fg),
                    foreground_rows_foreground_answers=macro(closed,fg),
                    closed_accuracy=float(np.mean(forced==y[fgrows])),
                    background_called_named=int(cm[~fg][:,fg].sum()),named_called_background=len(replace),
                    named_recovered_after_mask=int(np.sum(forced[replace]==y[ix])),
                    services={label: dict(n=int(keep[j].sum()),current_53_f1=2*int(cm[j,j])/int(cm[j].sum()+cm[:,j].sum()),
                                          closed_50_f1=2*int(closed[j,j])/int(closed[j].sum()+closed[:,j].sum()))
                              for j,label in enumerate(labels) if fg[j]})
        summary[part]=result
        print(arm,part,{k:v for k,v in result.items() if k!='services'},flush=True)
    (HERE/(arm+'.json')).write_text(json.dumps(summary,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('arm',choices=('old','w815','w816','w817'))
    evaluate(parser.parse_args().arm)
