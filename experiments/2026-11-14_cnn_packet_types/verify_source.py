"""Focused semantic and wiring checks; opens source data only, never future targets."""
import json
import numpy as np
import torch
from model import Teacher,type_features
from run import O,R,PREVIOUS,digest,dump

torch.set_num_threads(2)
p=json.loads((O/'protocol.json').read_text());results=[]
for month in p['train_months']:
    for seed in p['seeds']:
        tr=dict(np.load(O/f'prepared/train_{month}_s{seed}.npz'))
        old=dict(np.load(PREVIOUS/f'prepared/train_{month}_s{seed}.npz'))
        for key in tr:assert np.array_equal(tr[key],old[key])
        true=type_features(tr['X'],tr['qp'],'typed',seed,month*10+1)
        shuffled=type_features(tr['X'],tr['qp'],'shuffled',seed,month*10+1)
        valid=tr['X'][:,1]!=0
        assert not true.transpose(0,2,1)[~valid].any()
        assert not shuffled.transpose(0,2,1)[~valid].any()
        assert np.array_equal(true.sum(2),shuffled.sum(2))
        results.append({'month':month,'seed':seed,'n':len(tr['id']),'valid_datagrams':int(valid.sum()),'changed_type_positions_fraction':float(np.any(true!=shuffled,axis=1)[valid].mean()),'unchanged_ppi_id_labels':True,'per_flow_type_multiset_preserved':True})

# Eval-mode type sensitivity, to avoid conflating dropout with type information.
z=dict(np.load(O/'prepared/val_202407.npz'));m=Teacher(R/p['pretrained_checkpoint'],801)
checkpoint=O/'fits/202407_801_typed/best.pt'
done=json.loads(checkpoint.with_name('done.json').read_text());assert digest(checkpoint)==done['best_sha256']
m.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True)['model']);m.eval()
x=torch.tensor(z['X'][:128],dtype=torch.float32)
a=torch.tensor(type_features(z['X'][:128],z['qp'][:128],'typed',801,2024072))
b=torch.tensor(type_features(z['X'][:128],z['qp'][:128],'shuffled',801,2024072))
with torch.no_grad():
    logits=m(x,a);repeat=m(x,a);shuffled=m(x,b);zero=m(x,torch.zeros_like(a))
assert torch.equal(logits,repeat)
record={'true_vs_shuffled_max_logit_difference':float(abs(logits-shuffled).max()),'true_vs_zero_max_logit_difference':float(abs(logits-zero).max()),'true_vs_shuffled_prediction_changes':int((logits.argmax(1)!=shuffled.argmax(1)).sum()),'n':len(x),'deterministic_repeat_exact':True,'training_month_validation_only':True,'checkpoint_sha256':digest(checkpoint),'warning':'Input sensitivity proves that the trained branch is used; it does not establish improved accuracy or generalization.'}
assert record['true_vs_zero_max_logit_difference']>0
dump(O/'verification.json',{'source_checks':results,'eval_mode_wiring_check':record,'preflight_caveat':'Original preflight type_signal_after_update was measured in train mode and includes dropout variation; it is not used as evidence for a type effect. This deterministic eval-mode check replaces that interpretation.'})
print(json.dumps(record,indent=2))
