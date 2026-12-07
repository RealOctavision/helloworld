import json,time
from model import TYPE_NAMES
from run import O,PREVIOUS,digest,dump

assert not (O/'protocol.json').exists()
old=json.loads((PREVIOUS/'protocol.json').read_text());pre=json.loads((O/'preflight.json').read_text())
p={k:old[k] for k in ['pretrained_checkpoint','pretrained_sha256','seeds','train_per_class','validation_per_class','epochs','batch_size','lr','weight_decay','warmup_epochs','optimizer','bn','checkpoint_selection','device']}
p.update(frozen_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
 model='Existing M2 pooled448 pretrained CNN; unchanged PPI embedding plus zero-initialized 7-to-32 per-datagram linear type embedding (224 added parameters).',
 train_months=[202407,202501],evaluations=[[202501,202504],[202407,202411],[202407,202412]],
 arms=['raw','typed','shuffled'],train_arms=['typed','shuffled'],type_channels=TYPE_NAMES,
 type_semantics='Recorded datagram bitmask: bits 1 Initial, 2 0-RTT, 4 Handshake, 8 Retry, 16 Version Negotiation, 128 fixed bit. Seventh channel valid datagram with qp==0. Multi-label; fixed bit does not certify 1-RTT; no certificate or STREAM labels inferred. Padding zero.',
 transformations='All arms retain identical raw first-30 PPI, ordering, timing, padding and flow IDs. typed uses actual types. shuffled applies a fixed label-independent permutation of complete type vectors over valid positions within each flow, separately for train/validation/test and seed; preserves every flow type multiset. No reshuffle per epoch.',
 shuffle_estimand='True vs shuffled tests information in correct packet-to-type alignment beyond per-flow type counts. Shuffled retains service-correlated type counts and can outperform raw; it is not an information-free placebo.',
 validation='Exactly reused source-month curation and 100/class holdout. 200/class train (=4000), plus 2000 validation labels. No target input or labels used for learning or checkpoint selection.',
 baseline_reuse='Ten raw M2 checkpoints from prior experiment, with exactly the same train/validation IDs, initial base weights, batch order, optimizer and 1600 updates. No new raw fit. Zero-type forward and one update validated against original implementation; April raw predictions must reproduce exactly. Raw 695593 vs typed/shuffled 695817 parameters; shuffle is the matched-capacity control.',
 discovery='January to April is previously inspected, reported as replication only.',
 confirmation='July to November and December 2024, not used to select this method or its hyperparameters. Both months are evaluated and reported; neither is used to select the other.',
 exposure_limit='All 12 months type prevalence already inspected. Other historical project experiments used November and December. These are held out from this method comparison/selection and source training, NOT completely untouched data, an external institution, or prospective validation.',
 test_policy='All 20 new fits and ten baseline hashes frozen before any target inference. No model/recipe changes or second candidate search after target scores. Full natural 20-class populations. Secondary common unseen excludes raw PPI matching either source train or source validation.',
 metrics='Primary natural-population 20-class Macro-F1. Paired five-seed mean differences and t95 intervals; separate calendar-day bootstrap conditional on trained models. Report every service, observed-0RTT strata and per-service source-minority type recall; do not label no-0RTT as full certificate handshake.',
 decision_rule='Advance as a promising paper-method candidate only if typed improves raw mean Macro-F1 by >=2 percentage points in EACH November and December target, paired seed t95 lower >0 versus BOTH raw and shuffled in EACH month, and April typed-raw mean >=0. This is a screening rule, not proof of novelty or publication readiness. Otherwise report size/sign and reject or downgrade accordingly.',
 baseline_protocol_sha256=digest(PREVIOUS/'protocol.json'),manifest_sha256=digest(O/'prepared/manifest.json'),preflight_sha256=digest(O/'preflight.json'),
 code_sha256={f:digest(O/f) for f in ['base_model.py','model.py','prepare.py','run.py','preflight.py']},baseline_checkpoints={})
assert digest(O/'base_model.py')==digest(PREVIOUS/'model.py')
for month in p['train_months']:
 for seed in p['seeds']:
  folder=PREVIOUS/f'fits/{month}_{seed}_raw'
  p['baseline_checkpoints'][f'{month}_{seed}']={'best_sha256':digest(folder/'best.pt'),'done_sha256':digest(folder/'done.json')}
dump(O/'protocol.json',p);print('FROZEN',digest(O/'protocol.json'),p['frozen_utc'])
