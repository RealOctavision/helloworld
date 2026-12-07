from pathlib import Path
root=Path('/content/quic_autoloop_20261001')
for seed in [43,44]:
 work=root/f'scaled_size_mixture/seed{seed}/mix25'
 for name in [f'train_seed{seed}.npz','validation.npz','data_manifest.json',f'runs/seed{seed}_n5000/OE_teacher_uniform01/best.pt']:
  p=work/name;print('SEED500_PREFLIGHT',seed,name,p.stat().st_size if p.exists() else 'MISSING',flush=True)
