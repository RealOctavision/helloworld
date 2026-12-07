"""Re-infer seed 801 in all three periods on MPS; isolate float16 quantization."""
from pathlib import Path
import hashlib,json,sys,time
import numpy as np
import torch
V=Path(__file__).resolve().parent; H=V.parent; C=H.parent/'2026-11-14_cnn_temporal_confirmation'
sys.path[:0]=[str(H),str(C)]
import adapt as A
from model import Teacher
from run import infer,transform
torch.set_num_threads(2)
assert torch.backends.mps.is_available(), 'This bounded full-population check requires local MPS.'
dev='mps'; protocol=json.loads((C/'protocol.json').read_text()); result={}
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
manifest=json.loads((C/'prepared/manifest.json').read_text())
assert sha(C/'prepared/manifest.json')==protocol['manifest_sha256']
for f in (C/'prepared').glob('*.npz'):
    assert sha(f)==manifest['artifacts'][f.name]
for month in protocol['train_months']:
    for seed in protocol['seeds']:
        for arm in ['raw','drop_long']:
            folder=C/f'fits/{month}_{seed}_{arm}'
            assert sha(folder/'best.pt')==json.loads((folder/'done.json').read_text())['best_sha256']
result['provenance']={'prepared_npz_hashes_verified':len(list((C/'prepared').glob('*.npz'))),'checkpoint_hashes_verified':30}
(V/'precision.json').write_text(json.dumps(result,indent=2)+'\n')
for month,target in [(202501,202504),(202407,202410),(202503,202504)]:
    started=time.perf_counter(); ev=dict(np.load(C/f'prepared/eval_{target}.npz'));val=dict(np.load(C/f'prepared/val_{month}.npz'))
    g=A.groups(ev['X'],ev['qp']); probs={kind:[] for kind in ['fp32','quantized','stored']}; rows={}
    for arm in ['raw','drop_long']:
        name=f'{month}_801_{arm}'; m=Teacher(C.parents[1]/protocol['pretrained_checkpoint'],801).to(dev)
        m.load_state_dict(torch.load(C/f'fits/{name}/best.pt',weights_only=True,map_location='cpu')['model'])
        le=infer(m,transform(ev['X'],ev['qp'],arm),dev).numpy();lv=infer(m,transform(val['X'],val['qp'],arm),dev).numpy()
        L=np.load(H/f'logits/{name}.npz'); rows[arm]={'stored_matches_fresh_rounded_eval':bool(np.array_equal(L['eval'],le.astype(np.float16))),
            'stored_matches_fresh_rounded_val':bool(np.array_equal(L['val'],lv.astype(np.float16))),
            'max_quantization_error':float(np.abs(le-le.astype(np.float16).astype(np.float32)).max()),
            'raw_argmax_changed_by_quantization':int((le.argmax(1)!=le.astype(np.float16).argmax(1)).sum()),'temperatures':{}}
        for kind,ze,zv in [('fp32',le,lv),('quantized',le.astype(np.float16),lv.astype(np.float16)),('stored',L['eval'],L['val'])]:
            T=A.fit_temperature(zv.astype(float),val['y']);rows[arm]['temperatures'][kind]=float(T)
            probs[kind].append(A.softmax(ze.astype(float)/T))
        del m,le,lv;torch.mps.empty_cache();print('inferred',name,flush=True)
    metrics={}; preds={}
    for kind,(pr,pa) in probs.items():
        prod=pr*pa;prod/=prod.sum(1,keepdims=True);q=A.em_group(prod,g);preds[kind]=q.argmax(1)
        metrics[kind]={'raw_f1':A.macro_f1(ev['y'],pr.argmax(1))[0],
                       'ensemble_f1':A.macro_f1(ev['y'],prod.argmax(1))[0],
                       'method_f1':A.macro_f1(ev['y'],preds[kind])[0]}
    result[f'{month}->{target}']={'seed':801,'models':rows,'metrics':metrics,
        'method_predictions_changed_by_quantization':int((preds['fp32']!=preds['quantized']).sum()),
        'seconds':time.perf_counter()-started}
    (V/'precision.json').write_text(json.dumps(result,indent=2)+'\n');print(result[f'{month}->{target}'],flush=True)
