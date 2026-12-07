"""Keep cohort artifacts locally as each Colab evaluation finishes."""
from pathlib import Path
import hashlib
import re
import sys
import time
import zipfile

import requests
from colab_cli.auth import AuthProvider
from colab_cli.common import state
from colab_cli.contents import ContentsClient

h=Path(__file__).resolve().parent
remote='/content/four_recipe/'
state.auth_provider=AuthProvider.OAUTH2
previous=''
names=set(sys.argv[2:]) or {'google_included20','google_only20','non_google13','all53'}
logfile=h/('colab_'+sys.argv[1]+'.log')
while True:
    try:
        client=ContentsClient(state.get_session(sys.argv[1]))
        client.download(remote+'train.log',str(logfile))
        log=logfile.read_text()
        if log!=previous:
            print(log[len(previous):],end='',flush=True)
            previous=log
        for name,digest in re.findall(r'^ARCHIVE (\w+) ([0-9a-f]{64})$',log,re.M):
            if name not in names:continue
            out=h/'results'/name
            if (out/'receipt.txt').exists():continue
            out.mkdir(parents=True,exist_ok=True)
            dest=out/'artifacts.zip'
            client.download(remote+name+'_results.zip',str(dest))
            assert hashlib.sha256(dest.read_bytes()).hexdigest()==digest
            with zipfile.ZipFile(dest) as z:
                assert all(Path(s).name==s for s in z.namelist())
                z.extractall(out)
            (out/'receipt.txt').write_text(digest+'\n')
            print('RECOVERED',name,flush=True)
        if 'ALL_FINISHED' in log and all((h/'results'/n/'receipt.txt').exists() for n in names):break
        if 'Traceback (most recent call last)' in log:
            raise RuntimeError('Colab process exited; inspect colab.log')
    except (FileNotFoundError,requests.RequestException) as exc:
        print('Retrying Colab read',type(exc).__name__,flush=True)
    time.sleep(30)
