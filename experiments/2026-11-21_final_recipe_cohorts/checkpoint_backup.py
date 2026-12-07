"""Recover completed training stages while the next stage is still on Colab."""
from pathlib import Path
import json
import sys
import time
import requests
from colab_cli.auth import AuthProvider
from colab_cli.common import state
from colab_cli.contents import ContentsClient

state.auth_provider=AuthProvider.OAUTH2
session_name,cohort=sys.argv[1:]
out=Path(__file__).resolve().parent/'results'/cohort
out.mkdir(parents=True,exist_ok=True)
remote='/content/four_recipe/'+cohort+'/'
for stage,steps in [('base',48000),('joint',16000),('tree',400)]:
    while True:
        try:
            client=ContentsClient(state.get_session(session_name))
            tmp=out/(stage+'.checkpoint.json')
            client.download(remote+stage+'.json',str(tmp))
            spec=json.loads(tmp.read_text())
            assert spec.get('steps',spec.get('rounds'))==steps
            if stage!='tree':
                weight=out/(stage+'.checkpoint.pt')
                client.download(remote+stage+'.pt',str(weight))
                assert weight.stat().st_size>1000000
                weight.replace(out/(stage+'.pt'))
            tmp.replace(out/(stage+'.json'))
            print('SAVED_STAGE',cohort,stage,flush=True)
            break
        except (FileNotFoundError,requests.RequestException):
            time.sleep(30)
