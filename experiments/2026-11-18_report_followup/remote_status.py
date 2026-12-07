from pathlib import Path
import shutil,subprocess
h=Path('/content/revision53')
print('DISK_GIB',round(shutil.disk_usage(h).free/2**30,1))
for name in ['fresh_prepare.log','repeats.log','capacity.log','fresh_evaluate.log','capacity_fresh.log','matched_analysis.log','packing.log']:
 p=h/name
 print(name,p.read_text(errors='replace')[-800:] if p.exists() else 'not started')
print(subprocess.check_output(['nvidia-smi','--query-gpu=name,utilization.gpu,memory.used','--format=csv,noheader'],text=True))
print(subprocess.check_output(['ps','-eo','pid,etime,pcpu,pmem,comm'],text=True)[-3500:])
