# E3 evaluator

`evaluate_e3.py` reads only completed formal fits in the exact ten-job frozen protocol. Preflight folders are not candidates. No model training, post-hoc correction, monthly checkpoint selection, or fit exclusion occurs.

Required recovered layout: `CHECKPOINT_DIR/protocol_snapshot.json` is the actual formal campaign snapshot; each completed job contains `metrics.json`, `best.pt`, `initial.pt`, `history.json`, `validation_predictions.npz`, and every artifact named by the metrics hash manifest. Original prepared `e3_inputs`, monthly inputs/day sidecars, and matched old teacher caches remain available locally.

First incremental evaluation:

```bash
research/2026-09-22_plan_support/.venv/bin/python experiments/2026-11-05_autonomous_research/evaluate_e3.py \
  --checkpoint-dir experiments/2026-11-05_autonomous_research/recovered_e3 \
  --results-out experiments/2026-11-05_autonomous_research/e3_evaluation/formal \
  --only-job e3_ce_g1_s301
```

Later completed fits: use the same command with `--resume` and the desired `--only-job`, or omit `--only-job` to process every available completed formal fit. An existing output requires `--resume` and identical protocol, code, inputs, teacher cache files, environment and bootstrap configuration. Completed outputs are hash-checked and reused. Partial per-job output refuses implicit overwrite: inspect it or choose a fresh output directory. Missing jobs remain explicitly pending; malformed or incomplete `metrics.json` causes failure rather than omission. Requested `--only-job` must already be completed/recovered.

The evaluator audits original61941 ordered training rows and class weights, matched teacher training hashes, paired initial state,60500updates/500passes/30970500examples, LR schedule,100validation checks, and validation-only checkpoint selection. CPU full3933validation logits are compared with GPU saved logits. Backend argmax/large-logit differences are reported without dropping a job. Raw January/April/May full logits,ID,y,day and hashes are stored. Natural/uniform F1,NLL,class metrics and FP-source matrices are recomputed; sklearn F1 and independent float64 cross-entropy verify definitions.

Only when all ten fit evaluations are complete does it create `summary.json`, aggregate/paired contrast CSVs,2000draw local-day paired bootstrap and `reports/2026-11-05_autonomous_research/e3_weighting_comparison.md`. Contrasts are CEγ.5−CEγ1,KDγ.5−KDγ1,KD−CE within eachγ,and LS.1−CEγ1. Bootstrap holds two fit seeds fixed; intervals do not represent full seed/future-environment uncertainty or corrected multiple comparisons. NLL differences are nats; other raw differences are fractions, not percentages.

Historical CE/KD are excluded from matched contrasts. Original matched teacher logits are a fixed reference only. Monthly inputs are previously observed research readouts, not a new blind final test. No empty result report is generated during preparation.
