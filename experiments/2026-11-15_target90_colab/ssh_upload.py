"""Transfer to the owned runtime through official Colab CLI; verify content."""
from pathlib import Path
import sys,subprocess,hashlib,json,time
r=Path(__file__).resolve().parent;source=Path(sys.argv[1]);destination=sys.argv[2]
assert destination.startswith('/content/') and '..' not in Path(destination).parts
expected=hashlib.file_digest(source.open('rb'),'sha256').hexdigest();size=source.stat().st_size
key=(r/'ephemeral_ssh_path.txt').read_text().strip()
code=f"import sys,shutil,hashlib,json;from pathlib import Path;p=Path({destination!r});p.parent.mkdir(parents=True,exist_ok=True);f=p.open('wb');shutil.copyfileobj(sys.stdin.buffer,f);f.close();actual=hashlib.file_digest(p.open('rb'),'sha256').hexdigest();assert actual=={expected!r} and p.stat().st_size=={size};print('SSH_UPLOAD_VERIFIED',json.dumps(dict(bytes=p.stat().st_size,sha256=actual)))"
t=time.monotonic()
with source.open('rb') as f:
    subprocess.run([sys.executable,str(r/'colab_call.py'),'ssh','-s','capstone-target90-20261115','-i',key,'--','python','-c',code],stdin=f,check=True)
print('SSH_UPLOAD_SECONDS',round(time.monotonic()-t,1),flush=True)
