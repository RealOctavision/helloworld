# Paper outline (draft, 2026-11-30) — numbers from 결과.md; seeds/claims marked where still thin

**Working title:** One Day in February: Episodic, Provider-Side Drift in Encrypted Traffic Classification

## Abstract (draft)

Encrypted-traffic classifiers are known to degrade over time, but how this happens is rarely measured. We trained a
state-of-the-art QUIC service classifier (53 services, CESNET-QUICEXT-25) and evaluated it day by day over 360 days.
Accuracy is not lost through slow aging. The model held its in-period Macro-F1 (88.7) for seven months. On 17 February 2025 its daily accuracy fell
overnight from 93% to 83%, and Macro-F1 over the following months settled about 16 points lower. A Google-only change in server handshake packet sizes caused this; the
labelling rules did not change.

We decompose the loss into prior shift, new domains, new client stacks, mix shifts, and change within fixed
(service, SNI, TLS-extension set) cells. About 65% of the loss is within-cell change and 25% is client-stack mix.
On a second dataset (TLS-Year22) the within-cell share is 93%. This explains why label-shift corrections fail:
EM loses 4 points and bias recalibration gains at most 0.4.

A label-free confidence monitor flags the event on the same day, with no other alarm in 360 days. Fine-tuning on 300
post-event labels recovers 4.6 points, which pre-event labels cannot match: 10k pre-event labels recover 1.3.
Training-time-only SNI-domain supervision gives no gain before the event, +2.1 after it, and +0.9 to +1.5 on top of
fine-tuning, consistently over a random-sub-label control. It does not help on a second, gradual shift, and a model trained on Jun-Aug 2024 gets no gain even after the event, so the gain is conditional.

## Sections

1. **Introduction.**
   - Drift in ETC; ECH/SNI-free inference; the operator's question: when should a model be retrained, and with what?
2. **Data and protocol.**
   - CESNET-QUICEXT-25 M/XS, 360 days.
   - XS-pattern exclusion makes XS a leakage-free daily evaluation set.
   - Population reweighting.
   - Exact replication of the training selection for 5 windows.
   - TLS-Year22 as a second dataset.
3. **Drift is episodic** (Fig. 1 monthly by window, Fig. 2 daily).
   - The same-day step across all pre-event windows.
   - The Mar 15–18 Google-traffic gap, a collection artifact.
   - The autumn-2024 gradual shift as a second type.
4. **Anatomy of the drop** (Fig. 3, Table).
   - Decomposition method, two step orders, day-block bootstrap.
   - QUIC 3 seeds, TLS 3 seeds, autumn shift.
5. **What changed.**
   - Client stack: ECH-GREASE / ALPS / PSK / early-data declines, gradual.
   - Server side: Google handshake sizes, discriminator AUC by feature group, step on Feb 17.
   - Label rules stable.
6. **Mitigation** (Fig. 4, Table).
   - EM and recalibration fail.
   - Fine-tuning label budget; label timing beats quantity.
   - Domain supervision before, after, and on top of fine-tuning; random control.
   - Re-aging after fine-tuning.
7. **Detection.**
   - Label-free confidence monitor (3σ, 28-day baseline): one alarm in 360 days, on Feb 17.
8. **Discussion and limitations.**
   - Single vantage point.
   - Event cause unverified.
   - Domain supervision is conditional: it does not help the autumn shift; TLS gains come from new domains and in-period gain.
   - Reranker not included.
   - MPS platform.

## Still needed before submission

- Explain why the domain gain depends on the training window (Jun-Aug: none; Jun-Dec and Sep-Nov: +2), or reframe it as a conditional, secondary result.
- Detection: precision/recall over more events; compare with other label-free monitors.
- Event cause: TLS certificate-chain / transport-parameter evidence, if any public trace exists.
- Reranker-included numbers for the headline table.
- A third dataset, or a second vantage point, if one is available.
