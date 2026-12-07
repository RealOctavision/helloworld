from pathlib import Path
import hashlib,json
root=Path('/content/quic_autoloop_20261001')
files=['teacher_outlier_exposure/summary.json', 'deadline_teacher_adaptation/summary.json', 'scaled_size_mixture/seed42/mix25/data_manifest.json', 'scaled_size_mixture/seed42/mix25/train_seed42.npz', 'scaled_size_mixture/seed42/mix25/validation.npz', 'scaled_size_mixture/seed42/mix25/runs/seed42_n5000/OE_teacher_uniform01/best.pt', 'rejector_data/january_rejector_train.npz', 'deadline_latency_budget/summary.json', 'cross_period_quic22/cohort_raw.npz', 'deadline_staged_quic22/500_predictions.npz']
for name in files:
 p=root/name
 print('PREFLIGHT500',name,p.stat().st_size if p.exists() else 'MISSING',flush=True)
