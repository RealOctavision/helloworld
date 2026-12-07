from pathlib import Path
import json,subprocess
h=Path('/content/weak8');print('RUNTIME_PRESENT',h.exists())
for p in Path('/proc').iterdir():
 if not p.name.isdigit():continue
 try:
  argv=(p/'cmdline').read_bytes().split(b'\0')
  if any(a.decode(errors='ignore').endswith(('remote_expanded.py','remote_final.py','experiment.py','remote_visible.py','remote_context.py','context_train.py')) for a in argv):print('EXPERIMENT_PROCESS',p.name,[a.decode(errors='ignore') for a in argv if a])
 except (OSError,PermissionError):pass
print('FROZEN', (h/'frozen.json').exists(),'REVIEW_MARKER',(h/'candidate_review_ready.json').exists())
for name in ['stats_no_ipt_d7_r400_augmented','stats_with_ipt_d7_r400_augmented']:
 p=h/'runs'/name;print('ARTIFACT',name,'model',(p/'model.ubj').exists(),'complete',(p/'complete.json').exists())
print(subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.used,utilization.gpu','--format=csv,noheader'],text=True))
