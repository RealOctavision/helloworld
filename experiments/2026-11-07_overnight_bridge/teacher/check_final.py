"""Independent final check: all official weights/IDs and every F1 from scikit-learn."""
from pathlib import Path
import csv,hashlib,json,re
import numpy as np
from sklearn.metrics import f1_score,accuracy_score

BASE=Path(__file__).resolve().parent
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_text())


def main():
    with (BASE/'analysis/matrix_point.csv').open() as f:
        expected={(a['split'],a['seed'],a['cell'],a['model']):a for a in csv.DictReader(f) if a['scope']=='full'}
    assert len(expected)==225
    high=0.;checked=0;files=0;num_models=0
    for sub in ('','replicate','march'):
        area=BASE/sub;models=read(area/'matrix_lock.json')['cells']
        for key,weights in models.items():
            cell,seed=key.split('_s')
            for name,fingerprint in weights.items():
                assert sha(area/'matrix'/key/(name+'.pt'))==fingerprint
                num_models+=1
            for split in ('202504','202505','MayS'):
                archive=area/'readout'/f'{split}_{key}.npz'
                receipt=read(archive.with_suffix('.json'))
                assert sha(archive)==receipt['archive_sha256'] and weights==receipt['model_hashes']
                with np.load(archive) as a:
                    y=a['y'];w=a['weight'];labels=np.arange(20);assert len(np.unique(y))==20
                    wbal=w/np.bincount(y,weights=w,minlength=20)[y]
                    for head in weights:
                        p=a[head].astype(int)
                        l=[f1_score(y,p,labels=labels,average='macro',sample_weight=q,zero_division=0) for q in (w,wbal)]
                        l.append(accuracy_score(y,p,sample_weight=w))
                        record=expected[split,seed,cell,head]
                        err=max(abs(v-float(record[k])) for v,k in zip(l,('natural','uniform','accuracy')))
                        assert err<1e-10,(split,key,head,err)
                        high=max(err,high);checked+=1
                files+=1
    assert checked==225 and num_models==75 and files==75
    docs=BASE/'RESULTS.md'
    refs=re.findall(r'\]\(([^)]+)\)',docs.read_text())
    for ref in refs:assert (BASE/ref).is_file(),ref
    result=dict(weights_checked=num_models,distinct_trained_cells=25,prediction_archives_checked=files,
                seed_model_population_rows_independently_rescored=checked,metric_values_checked=checked*3,
                max_absolute_difference_vs_sklearn=high,report_link_count=len(refs),report_sha256=sha(docs),
                point_sha256=sha(BASE/'analysis/matrix_point.csv'),script=sha(Path(__file__)))
    (BASE/'verified_final.json').write_text(json.dumps(result,indent=2)+'\n');print(result)


if __name__=='__main__':main()
