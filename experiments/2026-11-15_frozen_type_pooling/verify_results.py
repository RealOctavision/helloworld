"""Independent saved-head/metric checks; no fitting or method selection."""
import json
import numpy as np
import torch
from sklearn.metrics import f1_score, accuracy_score
from run import O, OLD, TYPES, ARMS, ALL_ARMS, sha, ah, dump

torch.set_num_threads(2)
p=json.loads((O/'protocol.json').read_text())
for name,value in p['code_sha256'].items():assert sha(O/name)==value
assert sha(O/'preflight.json')==p['preflight_sha256']
assert sha(OLD/'model.py')==p['base_model_sha256']
completed=json.loads((O/'training_complete.json').read_text())
assert completed['protocol_sha256']==sha(O/'protocol.json')
records=[]
for source in p['sources']:
    validation=np.load(TYPES/f'prepared/val_{source}.npz')
    for seed in p['seeds']:
        folder=O/f'fits/{source}_{seed}'
        done=json.loads((folder/'done.json').read_text())
        previous=json.loads((OLD/f'fits/{source}_{seed}_raw/done.json').read_text())
        assert sha(OLD/f'fits/{source}_{seed}_raw/best.pt')==p['backbones'][f'{source}_{seed}']
        assert done['protocol_sha256']==sha(O/'protocol.json')
        assert sha(folder/'heads.pt')==done['heads_sha256']
        assert done['backbone_state_unchanged']
        for name in ['train_ids_sha256','val_ids_sha256']:assert done[name]==previous[name]
        assert done['train_ppi_sha256']==previous['train_input_sha256']
        heads=torch.load(folder/'heads.pt',map_location='cpu',weights_only=True)
        features=torch.load(folder/'source_features.pt',map_location='cpu',weights_only=True)
        for split in ['train','validation']:
            for arm in ARMS:assert torch.equal(features[split][arm][:,:448],features[split]['global'])
            assert torch.equal(features[split]['typed'][:,-4:],features[split]['shuffled'][:,-4:])
        for arm in ARMS:
            h=heads[arm];f=features['train'][arm]
            assert torch.equal(h['mean'],f.mean(0)) and torch.equal(h['scale'],f.std(0,correction=0).clamp(min=1e-6))
            normalized=(features['validation'][arm].numpy()-h['mean'].numpy())/h['scale'].numpy()
            logits=normalized@h['weight'].numpy().T+h['bias'].numpy()
            val_f1=100*f1_score(validation['y'],logits.argmax(1),labels=np.arange(20),average='macro',zero_division=0)
            d=done['records'][arm]
            assert abs(val_f1-d['best_f1'])<1e-10
            chosen=max(d['history'],key=lambda r:(r['val_f1'],-r['val_ce'],-r['epoch']))
            assert chosen['epoch']==d['epoch']==h['epoch'] and d['updates']==3200
            assert h['weight'].numel()+h['bias'].numel()==(8980 if arm=='global' else 11620)
            records.append(dict(source=source,seed=seed,arm=arm,best_epoch=h['epoch'],source_val_f1=val_f1,
                                appended_weight_norm=float(h['weight'][:,448:].norm()) if arm!='global' else 0.))
result={'protocol_sha256':sha(O/'protocol.json'),'source_heads':records,'target_sets_checked':[],
        'source_features_identical_global_branch':True,'same_original_source_samples_and_PPI':True,
        'train_only_standardization_recomputed':True,'all_40_saved_head_scores_independently_reproduced':True,
        'all_40_source_validation_selections_verified':True,'backbones_and_protocol_hashes_unchanged':True}
for phase in ['development','holdout']:
    if not (O/f'{phase}_summary.json').exists():continue
    for source,target in p[phase]:
        for seed in p['seeds']:
            file=O/phase/f'{source}_{target}_{seed}';d=json.loads(file.with_suffix('.json').read_text())
            assert d['evaluated_utc']>completed['completed_utc']
            assert sha(file.with_suffix('.npz'))==d['prediction_sha256']
            z=np.load(file.with_suffix('.npz'))
            for j,a in enumerate(ALL_ARMS):
                assert abs(100*f1_score(z['y'],z['pred'][j],labels=np.arange(20),average='macro',zero_division=0)-d['scores'][a]['all']['macro_f1'])<1e-10
                assert abs(100*accuracy_score(z['y'],z['pred'][j])-d['scores'][a]['all']['accuracy'])<1e-10
            result['target_sets_checked'].append(str(file.relative_to(O)))
result['holdout_evaluated']=(O/'holdout_summary.json').exists()
dump(O/'verification.json',result)
print(json.dumps({k:v for k,v in result.items() if k not in ['source_heads','target_sets_checked']},indent=2))
