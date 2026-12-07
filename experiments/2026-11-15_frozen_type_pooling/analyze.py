"""Paired five-seed analysis and prespecified conditional confirmation gate."""
import argparse, csv, json
import numpy as np
from scipy.stats import t
from run import O, ARMS, ALL_ARMS, sha, dump, metrics, now

def paired(d):
    d=np.asarray(d); half=t.ppf(.975,len(d)-1)*d.std(ddof=1)/np.sqrt(len(d))
    return dict(mean_pp=float(d.mean()), paired_t95_pp=[float(d.mean()-half),float(d.mean()+half)],
                per_seed_pp=d.tolist(), positive_seeds=int((d>0).sum()))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('phase',choices=['development','holdout']);phase=ap.parse_args().phase
    p=json.loads((O/'protocol.json').read_text());windows={};allrows=[]
    for source,target in p[phase]:
        rows=[]
        for seed in p['seeds']:
            file=O/phase/f'{source}_{target}_{seed}'
            r=json.loads(file.with_suffix('.json').read_text())
            assert r['protocol_sha256']==sha(O/'protocol.json')
            assert r['prediction_sha256']==sha(file.with_suffix('.npz'))
            z=np.load(file.with_suffix('.npz'))
            assert z['arms'].tolist()==ALL_ARMS
            for j,a in enumerate(ALL_ARMS):
                metric=metrics(z['y'],z['pred'][j])
                assert metric==r['scores'][a]['all']
                assert np.array_equal(z['day_confusion'][j].sum(0),metric['confusion'])
            rows.append(r);allrows.append(r)
        w={'source':source,'target':target,'n':rows[0]['scores']['original']['all']['n'],'arms':{},'differences':{},'groups':{}}
        for a in ALL_ARMS:
            vals=[r['scores'][a]['all']['macro_f1'] for r in rows]
            w['arms'][a]=dict(mean_f1=float(np.mean(vals)),sd_f1=float(np.std(vals,ddof=1)),per_seed=vals,
                              mean_accuracy=float(np.mean([r['scores'][a]['all']['accuracy'] for r in rows])))
        for g in rows[0]['scores']['typed']:
            w['groups'][g]={a:float(np.mean([r['scores'][a][g]['macro_f1'] for r in rows])) for a in ALL_ARMS}
            for a in ['original','global','shuffled','segments']:
                w['differences'][f'{g}_typed_minus_{a}']=paired([r['scores']['typed'][g]['macro_f1']-r['scores'][a][g]['macro_f1'] for r in rows])
        windows[f'{source}_{target}']=w
    controls=['original','global','shuffled','segments'];checks={}
    for key,w in windows.items():
        checks[key+'_gain_original_ge_1pp']=w['differences']['all_typed_minus_original']['mean_pp']>=1
        for a in controls[1:]: checks[key+'_beats_'+a]=w['differences'][f'all_typed_minus_{a}']['mean_pp']>0
    # Average the two differences WITHIN each seed first; do not treat 10 values as independent.
    aggregate={a:paired(np.mean([w['differences'][f'all_typed_minus_{a}']['per_seed_pp'] for w in windows.values()],axis=0)) for a in controls}
    for a in controls:checks['paired_window_average_lower_positive_'+a]=aggregate[a]['paired_t95_pp'][0]>0
    result=dict(phase=phase,protocol_sha256=sha(O/'protocol.json'),analyzed_utc=now(),windows=windows,
                average_window_differences=aggregate,decision_checks=checks,passes_screen=all(checks.values()))
    if phase=='development': result['advance_to_holdout']=all(checks.values())
    else:result['promising_paper_candidate']=all(checks.values())
    dump(O/f'{phase}_summary.json',result)
    with (O/f'{phase}_scores.csv').open('w',newline='') as f:
        out=csv.writer(f);out.writerow(['source','target','seed','arm','macro_f1','accuracy'])
        for r in allrows:
            for a in ALL_ARMS:out.writerow([r['source'],r['target'],r['seed'],a,r['scores'][a]['all']['macro_f1'],r['scores'][a]['all']['accuracy']])
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
