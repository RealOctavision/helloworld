"""Collect actually completed development probes; never test/selection fitting."""
from pathlib import Path
import json,csv
H=Path(__file__).resolve().parent
def main():
    names=json.loads((H/'assets/classes_manifest.json').read_text())['classes'];rows=[];services=[]
    for path in sorted((H/'runs').glob('*/complete.json')):
        done=json.loads(path.read_text());r=done.get('selected',{})
        if 'macro_f1' not in r:continue
        protocol=json.loads((path.parent/'protocol.json').read_text())
        rows.append(dict(run=path.parent.name,arm=protocol.get('arm',''),scope=protocol.get('scope',''),training_pool=protocol.get('pool','train'),training_rows=protocol.get('train_rows',''),additional_steps=protocol.get('steps',''),cnn=r.get('cnn',''),tree_weight=r.get('tree_weight',''),macro_f1_pct=100*r['macro_f1'],accuracy_pct=100*r['accuracy'] if 'accuracy' in r else '',cohort='development selection probe; not final test'))
        params=protocol.get('params',{})
        rows[-1].update(tree_depth=protocol.get('depth',params.get('depth','')),tree_rounds=protocol.get('rounds',params.get('iterations','')),seed=protocol.get('seed',params.get('seed',params.get('random_seed',''))),sampling=protocol.get('sampling',''),batch=protocol.get('batch',''),learning_rate=protocol.get('lr',params.get('eta',params.get('learning_rate',''))))
        for c,f1 in enumerate(r.get('f1',[])):services.append(dict(run=path.parent.name,service=names[c],f1_pct=100*f1,cohort='development selection probe'))
    for name,data in [('screen_overview.csv',rows),('screen_services.csv',services)]:
        with (H/name).open('w') as f:
            writer=csv.DictWriter(f,fieldnames=list(data[0]));writer.writeheader();writer.writerows(data)
    print('SCREEN_SUMMARY',len(rows),'completed candidates')
if __name__=='__main__':main()
