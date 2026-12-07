"""Retrieve each immutable checkpoint snapshot through Colab CLI HTTP transfer."""
from pathlib import Path
import subprocess,sys,json,hashlib,tarfile,time
r=Path(__file__).resolve().parent;c=[sys.executable,str(r/'colab_call.py')];last=0
while True:
 p=subprocess.run(c+['download','-s','capstone-target90-20261115','/content/target90/recovery_latest.json',str(r/'recovery_latest_download.json')],capture_output=True,text=True,timeout=60)
 if p.returncode:
  time.sleep(15);continue
 v=json.loads((r/'recovery_latest_download.json').read_text())
 if v['sequence']>last:
  dest=r/f"recovery_backup_{v['sequence']:03d}.tar.gz"
  p=subprocess.run(c+['download','-s','capstone-target90-20261115',v['path'],str(dest)],capture_output=True,text=True,timeout=180)
  if p.returncode:print('SNAPSHOT_DOWNLOAD_RETRY',v['sequence'],flush=True);time.sleep(10);continue
  assert hashlib.file_digest(dest.open('rb'),'sha256').hexdigest()==v['sha256']
  with tarfile.open(dest) as t:t.extractall(r,filter='data')
  (r/f"recovery_receipt_{v['sequence']:03d}.json").write_text(json.dumps(v,indent=2)+'\n');last=v['sequence'];print('RECOVERED_LOCAL',last,v['stage'],v['bytes'],flush=True)
  if v['stage']=='complete':break
 time.sleep(15)
