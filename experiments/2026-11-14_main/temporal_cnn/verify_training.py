"""Verify and freeze four February-selected checkpoints before test upload."""
import hashlib
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import accuracy_score,confusion_matrix,precision_recall_fscore_support,log_loss

HERE=Path(__file__).resolve().parent

def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def main():
    p=json.loads((HERE/'protocol.json').read_text());root=HERE/'training'
    data=json.loads((root/'results.json').read_text());selection=json.loads((root/'selection.json').read_text())
    assert data['status']=='complete' and data['test_scored'] is False
    assert selection['status']=='frozen_before_test_upload' and selection['protocol_sha256']==sha(HERE/'protocol.json')
    assert json.loads((root/'environment.json').read_text())==p['environment']
    assert json.loads((root/'preflight.json').read_text())['lr_reference_max_difference']==0
    with np.load(HERE/'bundle/validation.npz') as z:val=dict(z)
    results=data['results'];assert {(r['seed'],r['arm']) for r in results}=={(s,a) for s in p['seeds'] for a in p['arms']}
    for r in results:
        name=f"{r['arm']}_s{r['seed']}";folder=root/name
        assert sha(folder/'best.pt')==r['best_sha256']==selection['models'][name]['best_sha256']
        assert r['selected_updates']==selection['models'][name]['selected_updates']
        assert r['initial_state_sha256']==p['initial_hashes'][str(r['seed'])]
        assert r['parameters']==695593 and r['completed_updates']==15650 and r['examples_seen']==2000000 and r['bn_statistics_unchanged']
        assert r['train_artifact_sha256']==p['train_artifacts'][f"train_s{r['seed']}.npz"]
        assert r['validation_artifact_sha256']==p['train_artifacts']['validation.npz']
        h=json.loads((folder/'history.json').read_text());assert [x['updates'] for x in h]==list(range(313,15651,313))
        best=max(h,key=lambda x:(x['validation_macro_f1'],-x['validation_ce'],-x['updates']))
        assert best['updates']==r['selected_updates']
        with np.load(folder/'validation_predictions.npz') as z:pr=dict(z)
        assert np.array_equal(val['id'],pr['id']) and np.array_equal(val['y'],pr['y'])
        logits=pr['logits'].astype('float64');pred=logits.argmax(1)
        precision,recall,f1,support=precision_recall_fscore_support(val['y'],pred,labels=np.arange(20),zero_division=0)
        scores=dict(accuracy=accuracy_score(val['y'],pred),macro_precision=precision.mean(),macro_recall=recall.mean(),macro_f1=f1.mean(),
            precision=precision,recall=recall,f1=f1,support=support,confusion=confusion_matrix(val['y'],pred,labels=np.arange(20)))
        for key,value in scores.items():assert np.allclose(value,r['validation'][key],rtol=0,atol=1e-12),key
        prob=np.exp(logits-logits.max(1,keepdims=True));prob/=prob.sum(1,keepdims=True)
        assert abs(log_loss(val['y'],prob,labels=np.arange(20))-r['validation']['ce'])<1e-6
    for seed in p['seeds']:
        a,b=[r for r in results if r['seed']==seed]
        for key in ['initial_state_sha256','train_artifact_sha256','validation_artifact_sha256','batch_order_sha256','batch_sizes_sha256','lr_values_sha256']:
            assert a[key]==b[key],key
    receipt=dict(status='verified_before_test_upload',selection_sha256=sha(root/'selection.json'),results_sha256=sha(root/'results.json'),
        protocol_sha256=sha(HERE/'protocol.json'),models=selection['models'],four_validation_predictions_verified=True,paired_conditions_verified=True)
    (HERE/'training_verification.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(dict(status=receipt['status'],selection_sha256=receipt['selection_sha256'],validation=[dict(seed=r['seed'],arm=r['arm'],f1=r['validation']['macro_f1']) for r in results])))

if __name__=='__main__':main()
