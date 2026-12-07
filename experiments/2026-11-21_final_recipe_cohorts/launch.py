"""Launch each independent Colab run in its own Python process."""
from pathlib import Path
import hashlib
import subprocess
import sys
import zipfile

archive=Path('/content/four_recipe.zip')
assert hashlib.sha256(archive.read_bytes()).hexdigest()=='7dfcaefed8e2621aaf4b9675dd6b88e776f106a570f4ae7f9f9a9ab066a2587c'
work=Path('/content/four_recipe')
work.mkdir(exist_ok=True)
with zipfile.ZipFile(archive) as z:z.extractall(work)
import time
import json
assigned=globals().get('assigned',['google_included20','google_only20','non_google13','all53'])
manifest=json.loads((work/'protocol.json').read_text())
for part in manifest['parts']:
    if part['split'] in ['train','calibration','base_valid']:
        for attempt in range(600):
            if (work.parent/part['name']).is_file():break
            time.sleep(1)
        else:raise TimeoutError(part['name'])
driver=work/'drive.py'
driver.write_text("""from pathlib import Path
import subprocess, sys
for cohort in ASSIGNED:
    if not Path(cohort+'_results.zip').exists():
        subprocess.run([sys.executable,'-u','runner.py',cohort],check=True)
print('ALL_FINISHED',flush=True)
""".replace('ASSIGNED',repr(assigned)))
with (work/'train.log').open('a',buffering=1) as log:
    p=subprocess.Popen([sys.executable,'-u',str(driver)],cwd=work,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
print('Colab training PID',p.pid,flush=True)
