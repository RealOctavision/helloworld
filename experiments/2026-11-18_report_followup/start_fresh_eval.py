from pathlib import Path
import hashlib,json,subprocess,sys
H=Path('/content/revision53')
m=json.loads(Path('/content/frozen_parts.json').read_text());out=H/'frozen_minimal.tar.gz'
with out.open('wb') as f:
    for name in m['parts']:f.write((Path('/content')/name).read_bytes())
with out.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==m['sha256']
p=subprocess.Popen([sys.executable,'-u',str(H/'evaluate_fresh.py')],stdout=(H/'fresh_evaluate.log').open('a'),stderr=subprocess.STDOUT,start_new_session=True)
print('FRESH_EVALUATION_QUEUED',p.pid)
