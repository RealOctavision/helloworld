# 53-class target90, Colab campaign — 2026-11-15

Primary outcome: ordinary unweighted fixed53 Macro-F1, retaining all 50 services and 3 backgrounds. First30 packet size/direction, with/without IPT. No payload, IP, SNI, domain, or test-label fitting. Same label-blind SIZE/DIR group hash split as the previous campaign.

Stage 1 is a paired continuation experiment, not a fresh-training comparison. Each arm starts from its own frozen 30k CNN+MLP checkpoint. Both heads initially produce exactly the same outputs; the additional ordered branch has a zero-initialized last layer. Compare:

- Existing MLP, same30k cohort, 12,000 additional updates.
- Ordered residual branch, same30k cohort, 12,000 additional updates.
- Existing MLP, nested100k cohort, 12,000 additional updates.
- Ordered residual branch, nested100k cohort, 12,000 additional updates.

All use CUDA L4, batch128, class-uniform sampling, seed1815, AdamW5e-5, weight decay.01, gradient clip5, BN train, 500-step warmup and cosine decay. Both IPT arms. NumPy sampling is paired for the same cohort. Added branch dropout means torch stochastic masks are not guaranteed identical across architectures. Original 48k pretraining is shared within each arm; total nominal updates60k. Class caps are maxima, not guaranteed counts for rare services. No claim of a fixed label-annotation budget because calibration labels are also used.

Checkpoint ranking uses the identical XS natural selection probe, prior fitted on calibration probe. Top candidates get the established full calibration class/length bias fitting, chosen on full selection. Test arrays are not uploaded during training. No test score is a selection criterion.

The previous XS test has already been reported and is a regression reference, not a pristine new benchmark. A newly reserved M confirmation sample will be defined before new candidate test scoring; same-corpus confirmation is not external-site validation. Selection and final model/decision hashes must be recorded before final scoring. No metric guarantee or claim of 90% before measured evidence.

The ordered branch reads all30 CNN output positions through 448→64 pointwise projection, flattening, LN, 1920→256 GELU/dropout, 256→53 logits, added to the existing global-pool MLP logits. This tests an input-order hypothesis; it is not a claim of algorithmic novelty.

## Additional authorized tracks (2026-11-15, before test scoring)

User explicitly requested both first30-only and whole-flow observation. Whole-flow fusion uses only directional byte/packet counters, size/IPT histograms, and duration (20 raw non-time fields,17 time fields). These differ from the previous first30-derived20/37 statistics. A69-dimensional transform feeds a residual MLP jointly with the CNN representation. Both arms have identical parameter counts; no-IPT masks all17 timing fields as well as PPI IPT. IP/SNI/ASN/country/ports/QUIC or TLS identifiers are excluded.

Compare zeroed full-flow inputs vs actual inputs using the same residual architecture, 30k cohort, warmstart,12k additional updates, backbone LR5e-5, new branch LR5e-4, seed1815. This distinguishes extra full-flow information from adding a branch. It requires observing a complete exported flow, so it cannot be reported as first30 early classification.

First30 fresh candidates will also be trained from the public QUIC22 initialization: MLP vs the previously promising coarse-position readout, both IPT arms, same100k cohort,48k updates,batch128,LR5e-4,BN train,seed815. This tests an architecture trained jointly from the start, rather than only extending an already converged model with a low learning rate. Cross-comparing to previous local30k runs changes data and device; the continuation factorial is the clean data-quantity control.

A small logit-remapping probe fits diagonal/full affine score corrections on80% of calibration, selects its CE checkpoint and fits biases on the other20%, then ranks on selection. It does not update the CNN or access test labels. This is a separate decision-rule experiment, not a new input representation.

After weak initial full-flow fusion gains, a diagnostic statistics-only MLP is trained on the same30k cohort in both IPT arms:20k updates,batch256,LR1e-3,69 inputs,512/256 hidden units,seed2815. It tests whether full-flow statistics have usable signal independently. Validation-only fixed logit blend weights[0,.1,.25,.5,1] with the matched CNN30k control screen complementary information; they are not test results or a claim that training budgets match the fusion model. These tiny dense runs may overlap a convolutional worker; recorded elapsed times are not isolated speed benchmarks.

Residual boosting: frozen CNN30k + train0-only XGBoost GPU residual, first30 vs whole-flow × both IPT arms. Both input arms use identical30k rows, inverse-frequency weights,300 boosting rounds, depth5,eta.05,maxbin128,min_child20,lambda10,subsample/colsample.8,seed3815. Checkpoints at100/200/300 ranked on the unchanged probe, then full-calibration decision fitting. Inputs: signed/raw first30 sizes, logIPTs (zero without time), first30 counts/direction changes, frozen CNN53 logits, and69 full-flow features (zeroed in first30 control). No new identifiers or payload. Both models get extra optimization compared with CNN alone; first30/full-flow pair isolates added whole-flow information under matched budgets. These are generic boosted residual classifiers, not claimed algorithmic novelty. Official GPU usage: https://xgboost.readthedocs.io/en/stable/gpu/index.html . All new candidate evaluation remains validation-only until freeze.

Final added family before test freeze: independent statistics-only XGBoost, same nested30k cohort,400rounds,depth7,min_child10,lambda5,eta.05,seed4815 in both time arms. This avoids basing the new learner only on the CNN's in-sample residual errors. Inputs are the69 transformed whole-flow features only; timing masked for noIPT. Checkpoints at100/200/300/400 selected on the probe. Frozen tree logits combined with CNN30k and freshCNN100k at weights.25/.5, then the same full-calibration/full-selection procedure. More optimization than CNN alone; not an equal-compute architecture-only effect. This is the last planned candidate family for this round; complete existing comparisons and freeze before any test scoring.

Decision refinement within the existing CNN+statistics-MLP family: class-specific expert weights in[0,.5], two coordinate passes maximizing calibration-only53 Macro-F1. Per-row logits centered to remove arbitrary expert offsets; weights shrink toward.25 at[.25,.5,1], selected on selection. Same trained checkpoints and train rows;53 extra calibration parameters. Motivated by heterogeneous validation gains/losses, never hand-assign weights from service test results. Final test remains sealed.

Final selection rule, decided before test upload/scoring (2026-11-15, tests still sealed): among candidates within0.05 percentage points of the maximum full-selection Macro-F1, prefer simpler deployment architecture: CNNMLP,position,ordered residual,flowbranch,scalar neural-statistics blend,classwise blend,residualtree,statstreeblend. Within the same simplicity level select the higher validation score. This prevents ~0.01–0.02pp validation changes from being presented as substantial new algorithm gains. Record the entire candidate table and rule in the freeze manifest; never change choices after test.

Final test scope is the4 selected observation/timing tracks plus4 prior single/ensemble references. Completed exploratory/matched controls retain their full validation results; they are not all repeated on test. This scope is fixed before test transfer.

Pretest amendment2026-11-15: after a second verified assignment loss, the entire optional classwiseNNgate family (6 candidates) is excluded because its checkpoint artifacts were not recovered. Earlier logs showed only0.01–0.02pp improvements, below recovered statistics-tree candidates. All36 other candidates have weights and full validation. This decision precedes every new test transfer/scoring and does not change the four primary tracks or tie rule.

Pretest execution amendment: all training remainedColabL4. Due repeatedassignmentloss andupload23MB/11min, fixed-model inference moved tolocalAppleMPS neural+CPUXGBoost. Each4primary had8191/8192 agreementvsCUDA onselection, nofit. Preservedoriginalmanifest/code underpretest_colab_only andresignedmanifestbeforeANYtest. ChangesonlylocalsnapshotexportandnonCUDAboosterdevice; model/bias/cohortchoicesunchanged. Torch2.14.0,numpy2.5.3,XGBoost3.4.1; process-scopedDYLD_LIBRARY_PATH sharesTorchlibomp toavoidmacOSOpenMPloadsegfault. Twoinferenceworkers, no newtraining.
