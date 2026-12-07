"""Write the design once, before any new target prediction."""
import json
from run import O, OLD, TYPES, sha, dump, now
assert not (O/'protocol.json').exists()
assert (O/'preflight.json').exists()
old=json.loads((TYPES/'protocol.json').read_text())
man=json.loads((TYPES/'prepared/manifest.json').read_text())
names=[f'train_{m}_s{s}.npz' for m in [202407,202501] for s in old['seeds']]
names += ['val_202407.npz','val_202501.npz','eval_202504.npz','eval_202411.npz']
p={
 'frozen_utc':now(), 'sources':[202407,202501], 'seeds':old['seeds'],
 'development':[[202501,202504],[202407,202411]],
 'holdout':[[202407,202409],[202501,202505]],
 'exposure':'April and November previously inspected for prior methods, now development. September 2024 and May 2025 excluded from choosing this pooling method, its recipe and screening rule. Other project studies and monthly prevalence summaries have used these periods: not globally untouched, prospective, external, or independent institutions.',
 'model':'Ten existing raw M2 checkpoints; all packet embeddings, CNN, BN buffers and affine parameters, GeM p frozen in eval mode. Original 448-d global feature retained. Pool PRE-CNN 32-d packet embeddings into four 32-d means and four presence indicators, concatenate to 580 dims.',
 'groups':['Initial(bit1)','Handshake(bit4)','0-RTT(bit2)','Other(no bits1/2/4)'],
 'semantics':'QUIC_PACKETS is a coalesced datagram bitmask. Preserve multi-membership. Other is not certified application/1-RTT, and Handshake is not a certificate label. Zero-RTT absence is not absence of resumption. Padding excluded; empty group = zero vector and presence zero; count-normalized means.',
 'controls':{'original':'Untouched original CNN and original 448-to-20 head; no fitting.',
             'global':'Same frozen CNN, retrain only 448-to-20 linear head; controls for head adaptation.',
             'typed':'Global feature + four true-type pools; retrain 580-to-20 linear head.',
             'shuffled':'Same capacity and schedule as typed; complete types shuffled within valid prefix of each flow, independent deterministic permutation for each split and seed; counts/presence preserved.',
             'segments':'Same capacity and schedule as typed; pool positions [0:8],[8:16],[16:23],[23:30], masked by valid prefix.'},
 'parameters':{'original_total':695593,'global_trainable':8980,'augmented_total':698233,'augmented_trainable':11620,'added_vs_original':2640},
 'train_data':'Reuse exact source-only deduplicated 4000 training flows (200/service), fixed source-month 2000 validation flows (100/service) and labels from original checkpoint. No target learning. 6000 labels per fit, not a 4000-total-label claim.',
 'standardization':'Each dimension train-only mean and population SD, floor1e-6. Old head transformed to normalized global coordinates; appended columns zero. Every arm starts with the original function. No normalization fit on validation or target.',
 'epochs':100,'batch_size':128,'lr':.001,'weight_decay':.0001,'warmup_epochs':5,
 'optimizer':'AdamW; five-epoch warmup, cosine to zero; identical batch orders and 3200 updates for all four learned heads. CPU FP32 on cached frozen features. No target-driven hyperparameter search.',
 'selection':'Best source-month validation Macro-F1, then lower CE, then earlier epoch. Include original function at epoch zero. All 40 heads frozen before development inference; no changes after development scores.',
 'primary':'Full natural 20-service population Macro-F1; five paired seeds. Report t95 intervals for per-seed differences. Across windows average differences within seed first, n=5 not10. Same seeds/sample dependencies and only two windows limit inference.',
 'secondary':'Accuracy, per-service confusion, observed0RTT and source-minority-type strata, common raw-PPI unseen (exclude source train AND val exact matches). No multiplicity-adjusted service significance claims.',
 'advance_rule':'In EACH development window: typed-original >=1 pp AND typed strictly beats global-refit, shuffled and fixed-segment means. For EACH of the four comparators: lower paired-seed t95 bound of equally weighted two-window mean difference >0. Only if all pass, open BOTH reserved periods with already frozen heads. If fail, stop and preserve holdout; do not adjust recipe.',
 'confirmation_rule':'Same numerical screen on BOTH reserved windows, with no retraining/selection. Passing is a promising candidate for broader testing, not proof of novelty or publication readiness.',
 'pretrained_checkpoint':old['pretrained_checkpoint'],'pretrained_sha256':old['pretrained_sha256'],
 'backbones':{k:v['best_sha256'] for k,v in old['baseline_checkpoints'].items()},
 'data_sha256':{n:man['artifacts'][n] for n in names},
 'base_model_sha256':sha(OLD/'model.py'),'preflight_sha256':sha(O/'preflight.json'),
 'code_sha256':{n:sha(O/n) for n in ['run.py','analyze.py','preflight.py','prepare_holdout.py','freeze.py']}
}
dump(O/'protocol.json',p)
print('FROZEN',p['frozen_utc'],sha(O/'protocol.json'))
