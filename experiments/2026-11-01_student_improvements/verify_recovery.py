"""Check original archive SHA, ZIP CRC/path safety, per-file hashes and fit contracts."""
from pathlib import Path
import json,hashlib,zipfile,sys
import numpy as np
import torch
from student_variants import make_model
HERE=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    index=json.loads((HERE/'recovery_index.json').read_text());dest=HERE/'recovered';dest.mkdir(exist_ok=True);checks=[]
    protocol=json.loads((HERE/'protocol.json').read_text());torch.set_num_threads(1)
    for co in protocol['cohorts']:
        a=HERE/'recovered_archives'/f'{co}.zip';assert sha(a)==index[a.name]['sha256'];assert a.stat().st_size==index[a.name]['bytes']
        with zipfile.ZipFile(a)as z:
            assert z.testzip()is None
            assert len(z.namelist())==len(set(z.namelist()))
            assert all(not Path(n).is_absolute()and '..'not in Path(n).parts and ((i.external_attr>>16)&0o170000)!=0o120000 for n,i in zip(z.namelist(),z.infolist()))
            hashes=json.loads(z.read('file_hashes.json'));assert set(z.namelist())==set(hashes)|{'file_hashes.json'}
            for name,h in hashes.items():
                assert hashlib.sha256(z.read(name)).hexdigest()==h
                dst=dest/name;dst.parent.mkdir(parents=True,exist_ok=True)
                if dst.exists():assert sha(dst)==h
                else:dst.write_bytes(z.read(name))
        runs=sorted((dest/co).glob('*/metrics.json'));assert len(runs)==55
        seen=set()
        for f in runs:
            r=json.loads(f.read_text());key=(r['variant'],r['kd'],r['seed']);assert key not in seen;seen.add(key)
            assert r['protocol_sha256']==sha(HERE/'protocol.json')and r['cohort']==co
            assert r['input_sha256']==sha(HERE/'inputs'/f'{co}_s{r["seed"]}.npz')
            h=json.loads((f.parent/'history.json').read_text());assert len(h)==r['epochs']and [e['epoch']for e in h]==list(range(1,r['epochs']+1))
            best=max(h,key=lambda e:(e['validation']['macro_f1'],-e['validation']['gt_cross_entropy'],-e['epoch']))
            assert best['epoch']==r['selected_epoch'];assert best['validation']==r['validation']
            for name,k in [('best.pt','best_sha256'),('last.pt','last_sha256')]:
                assert sha(f.parent/name)==r[k];cp=torch.load(f.parent/name,map_location='cpu',weights_only=True)
                assert cp['meta']['seed']==r['seed']and cp['meta']['variant']==r['variant']and cp['meta']['kd']==r['kd']
                assert cp['epoch']==(r['selected_epoch']if name=='best.pt'else r['epochs'])
                m=make_model(len(r['classes']),r['variant'],r['seed']);m.load_state_dict(cp['model'],strict=True)
            for fn,inp in [('validation_predictions.npz',HERE/'inputs'/f'{co}_validation.npz'),('training_predictions.npz',HERE/'inputs'/f'{co}_s{r["seed"]}.npz')]:
                d=np.load(f.parent/fn);source=np.load(inp);assert np.array_equal(d['id'],source['id'])and np.array_equal(d['y'],source['y'])and np.isfinite(d['logits']).all()
            checks.append(dict(cohort=co,run=f.parent.name,epochs=r['epochs'],selected_epoch=r['selected_epoch'],best_sha256=r['best_sha256'],verified=True))
        assert {(v,k,s)for v,k,s in seen if not k}=={(v,False,s)for v in protocol['variants']for s in protocol['seeds']}
        selection=json.loads((dest/co/'kd_selection.json').read_text());cs=list(selection['validation_means'])
        mean={v:float(np.mean([json.loads(f.read_text())['validation']['macro_f1']for f in runs if json.loads(f.read_text())['variant']==v and not json.loads(f.read_text())['kd']]))for v in cs}
        assert mean==selection['validation_means'];chosen=max(cs,key=lambda v:(mean[v],-cs.index(v)));assert chosen==selection['selected']
        assert {(v,k,s)for v,k,s in seen if k}=={(chosen,True,s)for s in protocol['seeds']}
    assert len(checks)==165
    a=HERE/'recovered_archives/final_operations.zip';assert sha(a)==index[a.name]['sha256'];assert a.stat().st_size==index[a.name]['bytes']
    with zipfile.ZipFile(a)as z:
        assert z.testzip()is None
        status=json.loads(z.read('results/status.json'));assert status['state']=='completed'and status['completed_fits']==165
        for name in ['protocol.json','student_variants.py','campaign.py','input_hashes.json']:
            assert hashlib.sha256(z.read(name)).hexdigest()==sha(HERE/name),name
    result=dict(completed=True,verified_fits=len(checks),checks=checks,archives={k:v for k,v in index.items()if k in [c+'.zip'for c in protocol['cohorts']]+['final_operations.zip']})
    (HERE/'recovery_verification.json').write_text(json.dumps(result,indent=2));print(json.dumps(dict(verified_fits=len(checks),verified_epochs=sum(r['epochs']for r in checks))))
if __name__=='__main__':main()
