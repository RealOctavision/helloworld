"""Offload cumulative frozen-test outputs after each completed model."""
from pathlib import Path
import subprocess,sys,json,hashlib,tarfile,time
r=Path(__file__).resolve().parent;c=[sys.executable,str(r/'colab_call.py')];last=0
while True:
    p=subprocess.run(c+['download','-s','capstone-target90-20261115','/content/target90/final_progress.json',str(r/'final_progress_download.json')],capture_output=True,text=True,timeout=60)
    if p.returncode:time.sleep(15);continue
    v=json.loads((r/'final_progress_download.json').read_text())
    if v['sequence']>last:
        dest=r/f"final_progress_{v['sequence']:03d}.tar.gz"
        p=subprocess.run(c+['download','-s','capstone-target90-20261115',v['path'],str(dest)],capture_output=True,text=True,timeout=180)
        if p.returncode:print('FINAL_DOWNLOAD_RETRY',v['sequence'],flush=True);time.sleep(10);continue
        assert hashlib.file_digest(dest.open('rb'),'sha256').hexdigest()==v['sha256']
        with tarfile.open(dest) as t:t.extractall(r,filter='data')
        (r/f"final_receipt_{v['sequence']:03d}.json").write_text(json.dumps(v,indent=2)+'\n');last=v['sequence'];print('FINAL_RECOVERED_LOCAL',last,v['bytes'],flush=True)
        if v['stage']=='evaluations_complete':break
    time.sleep(15)
