"""Freeze the follow-up comparisons before training; reuse identical source IDs."""
from pathlib import Path
import json,hashlib,shutil,datetime,zipfile
import numpy as np
import torch
from followup_models import make_model, VARIANTS
HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[1]
PREV=ROOT/'experiments/2026-11-01_student_improvements'
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,a):Path(p).write_text(json.dumps(a,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def state_digest(model):
    h=hashlib.sha256()
    for name,t in sorted(model.state_dict().items()):
        h.update(name.encode());h.update(str((t.dtype,tuple(t.shape))).encode());h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
def main():
    from prefix_stats import prefix_statistics
    prev=json.loads((PREV/'protocol.json').read_text()); seeds=prev['seeds']; cohorts=prev['cohorts']
    primary=list(VARIANTS)
    # One-factor primary Google diagnosis; bounded transfer checks in two other cohorts.
    core=['baseline','embedding','hybrid','embedding_jitter','hybrid_jitter','hybrid_jitter_long150','wide2']
    runs={co:primary if co=='google_only20' else core for co in cohorts}
    refs={};sources={}
    for co in cohorts:
        refs[co]={}
        for label in [f's{s}' for s in seeds]+['validation']:
            src=PREV/'inputs'/f'{co}_{label}.npz';d=dict(np.load(src));d['prefix_stats37']=prefix_statistics(d['X'])
            dst=HERE/'inputs'/src.name;np.savez_compressed(dst,**d);sources[str(src.relative_to(ROOT))]=digest(src)
        for s in seeds:
            refs[co][str(s)]={v:state_digest(make_model(len(cohorts[co]['classes']),v,s)) for v in runs[co]}
    configs={v:dict(epochs=150 if v.endswith('long150') else 50,
                   batch_size=64 if v.startswith('batch64') else 256 if v.startswith('batch256') else 128,
                   match_updates=v.endswith('_updates')) for v in primary}
    config=dict(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
      purpose='User-authorized post-hoc diagnosis and controlled follow-ups; separate from original midterm campaign.',
      cohorts=cohorts,seeds=seeds,budget=200,runs_by_cohort=runs,variants=configs,
      planned_fits=sum(len(v)*len(seeds) for v in runs.values()),maximum_gpu_training_seconds=5400,
      training=dict(device='cuda_only',precision='FP32',tf32=False,optimizer='AdamW',lr=.003,weight_decay=.0001,
        warmup_epochs=5,checkpoint='February natural Macro-F1, lower ground-truth CE, earlier completed epoch/pass',
        schedule='linear warmup then cosine; matched-update runs fix both total and warmup updates to batch128 reference',
        shuffle='seed*100000+zero_based_pass',initial_seed='seed+10000',training_seed='seed+30000'),
      initial_refs=refs,previous_protocol_sha256=digest(PREV/'protocol.json'),source_input_hashes=sources,
      validation_overlap_correction=prev['validation_overlap_correction'],
      kd=dict(teacher='same-seed frozen existing M2',T=1,temperature=1,alpha=.5,pooled_weight=.1,attention_weight=.1,
        logit='0.5 GT cross entropy + 0.5 KL(teacher || student)',
        pooled='logit loss +0.1 mean(1-cosine(student64 projected448,teacher448))',
        hierarchical='pooled loss +0.1 mean(sum over time of squared differences between L2-normalized first/last layer attentions)',
        no_augmentation='KD uses hybrid architecture on unchanged packets; teacher and student targets are aligned',
        adapter='training-only projection; exclude its parameters from deployed inference cost, retain its state for reproducibility'),
      evaluation=dict(months=['202501','202504','202505'],population='identical previous nonoverlap source-ID sets; no new test sampling for primary metrics',
        expected_monthly=sum(len(v)*len(seeds)*3 for v in runs.values()),selection='No test-month selection',
        robustness='Fixed balanced at most200/class per Jan and Apr, same IDs across variants; clean, all-packet round32, random +/-16, single-valid-packet +/-16, all-size +16, size zero. Report clean and perturbed scores plus flips; no model selection on these outcomes.',
        mask_first8='Report all-flow and L>8 common subset; <=8 contains no retained PPI and cannot be interpreted as meaningful post-prefix classification.',
        sampling='Stored first30 only, not arbitrary sampling of full flow; ordered sampling recomputes IPT from cumulative stored intervals; cannot recover pre-clipping time.'),
      one_nn=dict(cohort='google_only20',support='same fixed200/class train,5seeds',queries='same complete nonoverlap Jan/Apr/May',
        methods=['frozen public pretrained pooled448 cosine','matched M2 pooled448 cosine','old M3 pooled64 cosine','old embedding student pooled64 cosine','paper raw first10 PPI L1'],
        interpretation='Only public frozen model measures pre-adaptation transfer; supervised M2/student compare already adapted representation geometry; no gradient fitting.'),
      scope_notes=[f'Google-only20: all{len(primary)} conditions x5seeds. Other13/mixed20: seven core conditions each x5seeds.',
        'Window20 is train random contiguous20 within stored30 and deterministic prefix20 at inference; prefix20 is the matched-observation no-augmentation control; overlapping windows remain one source flow.',
        'First8 masking is a positional proxy, not verified QUIC handshake removal.',
        'Width increases capacity and inference cost; same LR/epochs does not imply each architecture globally optimized.',
        'Fixed-epoch batch comparisons change update count. Matched-update controls change observed training examples.',
        'All evaluation months and hypotheses have been inspected; this is exploratory, not an untouched independent confirmation.',
        'Whole-flow ordered PPI after packet30 is absent; full sequence versus whole statistics cannot be run from current files.',
        'Legacy M2 teacher validation includes four prior exact PPI overlaps in nonGoogle; new train/validation remain cleaned. KD here is Google only.',
        'Prefix statistics use only canonical first30 and documented exporter-inspired bins; no new information beyond existing input.',
        'No IP/SNI/domain/QUIC metadata used as model inputs. Labels are targets only.'],
      research_questions={
        '1':'Same first30-derived37 summaries vs existing full-flow37 summaries; disclose observational scope and inability to recover full PPI.',
        '2':'Service-wise actual PPI diagnosis, prefix collisions, true-case/model disagreements and temporal variation.',
        '3':'Batch64/128/256 at fixed50epochs and exact128-reference update budget.',
        '4':'Frozen feature cosine1NN plus original raw10 L1 reference; compare adapted features separately.',
        '5':'CNN widths x2/x4 with measured parameter and CPU inference cost.',
        '6':'Hybrid CE vs logitKD vs pooled featureKD vs hierarchical attention+pooledKD.',
        '7':'Train/eval positional first8 masking with short-flow subgroup support.',
        '8':'Random contiguous20 window augmentation within stored first30.',
        '9':'First15 vs uniform15 vs random15 augmentation (uniform inference).',
        '10':'Continuous+categorical size, size jitter, size dropout, no-size control; separate clean gains and perturbation robustness.',
        'prior_followup':'Hybrid size+jitter with150epoch budget and RF19 combinations.'})
    dump(HERE/'protocol.json',config)
    print(json.dumps(dict(planned_fits=config['planned_fits'],monthly=config['evaluation']['expected_monthly'],inputs=len(sources))))
if __name__=='__main__':main()
