"""Compact selection-only result tables. Final test has a separate export."""
import csv
from core import *

def write_csv(path,rows):
    if not rows:return
    with Path(path).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def collect_full(meta):
    summary=[];services=[];months=[]
    for selection in sorted((HERE/'full_selection').glob('*/selection.json')):
        out=selection.parent;run=HERE/'runs'/out.name
        if not run.exists():run=HERE/'ensembles'/out.name
        if not (run/'complete.json').exists():continue
        cfg=json.loads((run/'protocol.json').read_text());sel=json.loads(selection.read_text())
        folder=out;bias_file=out/'selected_bias.json';score=sel['selected']['macro_f1'];method='class_bias'
        if (out/'length_selection.json').exists():
            length=json.loads((out/'length_selection.json').read_text())['selected']
            if length['macro_f1']>score+1e-12:
                score=length['macro_f1'];folder=out/'length_results';bias_file=out/'length_bias.json';method='length_bias'
        m=json.loads((folder/'metrics.json').read_text());r=m['overall'];assert abs(r['macro_f1']-score)<1e-12
        summary.append(dict(run=run.name,arm=cfg['arm'],architecture=cfg.get('architecture','cnn'),initial=cfg.get('initial','ensemble'),
            source=cfg.get('source','ensemble'),train_rows=cfg.get('train_rows',''),cap=cfg.get('cap',''),
            updates=cfg.get('steps',''),seed=cfg.get('seed',''),parameters=cfg.get('parameters',''),method=method,
            macro_f1_pct=100*r['macro_f1'],accuracy_pct=100*r['accuracy'],rows=r['rows'],
            checkpoint_path=str(run/('best.txt' if (run/'best.txt').exists() else 'best.pt')),bias_path=str(bias_file),evaluation='full natural selection; not test'))
        for subset,metric_ in [('all',r),*m['by_month'].items()]:
            for c,name in enumerate(meta['classes']):services.append(dict(run=run.name,arm=cfg['arm'],method=method,subset=subset,
                service=name,support=metric_['support'][c],precision_pct=100*metric_['precision'][c],
                recall_pct=100*metric_['recall'][c],f1_pct=100*metric_['f1'][c]))
            if subset!='all':months.append(dict(run=run.name,arm=cfg['arm'],month=subset,rows=metric_['rows'],
                supported_classes=sum(np.array(metric_['support'])>0),macro_f1_53_pct=100*metric_['macro_f1'],
                supported_macro_f1_pct=100*metric_['supported_macro_f1'],accuracy_pct=100*metric_['accuracy']))
    summary.sort(key=lambda r:r['macro_f1_pct'],reverse=True)
    write_csv(HERE/'full_selection_overview.csv',summary);write_csv(HERE/'full_selection_services.csv',services);write_csv(HERE/'full_selection_months.csv',months)
    for r in summary[:8]:print('FULL_SELECTION',r['run'],round(r['macro_f1_pct'],4),r['method'])

def main():
    d=load_arrays();meta=json.loads((DATA/'manifest.json').read_text());ix=np.load(DATA/'selection_probe.npy')
    y=np.array(d['y'][ix]);month=np.array(d['month'][ix]);summary=[];services=[];months=[]
    for p in sorted((HERE/'runs').glob('*')):
        if not (p/'best_metrics.json').exists() or not (p/'complete.json').exists():continue
        r=json.loads((p/'best_metrics.json').read_text());cfg=json.loads((p/'protocol.json').read_text())
        final=json.loads((p/'history.json').read_text())[-1]
        complete=json.loads((p/'complete.json').read_text()) if (p/'complete.json').exists() else {}
        logits=np.load(p/'selection_logits.npy');bias=np.array(r['calibration']['bias'])
        variants=[('raw',np.zeros(C)),('prior',bias)]
        if (p/'class_bias.json').exists():
            cb=json.loads((p/'class_bias.json').read_text())['selected'];variants.append(('class_bias',np.array(cb['bias'])))
        for kind,b in variants:
            pred=(logits+b).argmax(1);m=metric(y,pred)
            summary.append(dict(run=p.name,arm=cfg['arm'],variant=kind,complete=bool(complete),selected_step=r['step'],
                macro_f1_pct=100*m['macro_f1'],accuracy_pct=100*m['accuracy'],macro_recall_pct=100*m['macro_recall'],
                source=cfg.get('source','xs'),train_rows=cfg['train_rows'],parameters=cfg.get('parameters'),
                final_step=final['step'],final_raw_macro_f1_pct=100*final['raw']['macro_f1'],final_prior_macro_f1_pct=100*final['corrected']['macro_f1'],
                elapsed_seconds=complete.get('elapsed_seconds',r.get('elapsed')),evaluation='natural selection probe; not test'))
            for c,name in enumerate(meta['classes']):
                services.append(dict(run=p.name,arm=cfg['arm'],variant=kind,service=name,support=m['support'][c],
                    precision_pct=100*m['precision'][c],recall_pct=100*m['recall'][c],f1_pct=100*m['f1'][c]))
            for mo in np.unique(month):
                keep=month==mo;mm=metric(y[keep],pred[keep]);months.append(dict(run=p.name,arm=cfg['arm'],variant=kind,month=int(mo),
                    rows=mm['rows'],supported_classes=sum(np.array(mm['support'])>0),macro_f1_pct=100*mm['macro_f1'],
                    supported_macro_f1_pct=100*mm['supported_macro_f1'],accuracy_pct=100*mm['accuracy']))
    write_csv(HERE/'selection_overview.csv',summary);write_csv(HERE/'selection_services.csv',services);write_csv(HERE/'selection_months.csv',months)
    for r in sorted([r for r in summary if r['variant']=='prior'],key=lambda r:r['macro_f1_pct'],reverse=True):
        print(r['run'],round(r['macro_f1_pct'],3),'complete',r['complete'])
    collect_full(meta)

if __name__=='__main__':main()
