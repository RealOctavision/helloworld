"""Record only reproducibility-relevant runtime details; no account or env dump."""
from pathlib import Path
from importlib.metadata import version,PackageNotFoundError
from datetime import datetime,timezone
import platform,sys,json,subprocess
remote=Path('/content/revision53').is_dir()
H=Path('/content/revision53') if remote else Path.cwd()/'experiments/2026-11-18_report_followup'
versions={}
for name in ['numpy','torch','xgboost','scipy','tables','cesnet-models','scikit-learn']:
    try:versions[name]=version(name)
    except PackageNotFoundError:versions[name]=None
record=dict(recorded_utc=datetime.now(timezone.utc).isoformat(),python=sys.version,platform=platform.platform(),machine=platform.machine(),packages=versions)
if remote:record['gpu']=subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,memory.total','--format=csv,noheader'],text=True).strip()
p=H/('environment.json' if remote else 'local_environment.json');p.write_text(json.dumps(record,indent=2)+'\n')
print('RUNTIME_RECORDED',record)
