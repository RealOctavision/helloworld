"""Fit on the allocated GPU using public initialization fetched directly from CESNET."""
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parent
RECIPE=ROOT.parent/'2026-11-21_widehead_final'
sys.path.insert(0,str(RECIPE))
os.environ['PACKS']='/content'
os.environ['MERGED51_INPUT']=str(RECIPE/'data')

def main():
    import importlib.metadata as md
    for pkg,version in [('cesnet-models','0.4.1'),('xgboost','3.4.1')]:
        try:current=md.version(pkg)
        except md.PackageNotFoundError:current=None
        if current!=version:subprocess.run([sys.executable,'-m','pip','install','-q','--no-deps',pkg+'=='+version],check=True)
    import runner
    import urllib.request
    url='https://liberouter.org/datazoo/download?bucket=cesnet-models&file=30pktTCNET_256_CESNET_QUIC22_Week46_Domains.pth'
    public=RECIPE/'public_checkpoint.pth'
    if not public.exists():urllib.request.urlretrieve(url,public)
    assert hashlib.file_digest(public.open('rb'),'sha256').hexdigest()==runner.P['base']['public_sha256']
    def unpack(split):
        for entry in runner.P['parts']:
            if entry['split']!=split:continue
            path=Path('/content')/entry['name']
            deadline=time.monotonic()+2400
            while not path.is_file() or path.stat().st_size<5000:
                if time.monotonic()>deadline:raise TimeoutError(entry['name'])
                time.sleep(3)
        runner.unpack(split)
    def cmd(*args):subprocess.run([sys.executable,'-u',*args],cwd=ROOT,check=True)
    unpack('train')
    cmd('tree51.py','--device','cuda','--threads','2')
    unpack('calibration');unpack('base_valid')
    for seed in ('816','817'):
        cmd('train51.py','--device','cuda','--seed',seed)
    print('TRAINING_COMPLETE',flush=True)

if __name__=='__main__':main()
