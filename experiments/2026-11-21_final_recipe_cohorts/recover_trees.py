"""Download complete GPU-trained trees and verify the original UBJ hashes."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import gzip
import hashlib
import json
import sys
import time

import requests
from colab_cli.auth import AuthProvider
from colab_cli.common import state
from colab_cli.contents import ContentsClient

h=Path(__file__).resolve().parent
state.auth_provider=AuthProvider.OAUTH2
pending=set(sys.argv[2:]) or {'google_included20','google_only20','non_google13','all53'}
while pending:
    for name in list(pending):
        folder=h/'results'/name
        if not (folder/'tree.json').exists():continue
        remote='/content/four_recipe/'+name+'/'
        try:
            session=state.get_session(sys.argv[1])
            client=ContentsClient(session)
            digest=json.loads((folder/'tree.json').read_text())['sha256']
            tree=folder/'tree.ubj'
            if not tree.exists():
                client.download(remote+'tree_parts.json',str(folder/'tree_parts.json'))
                parts=json.loads((folder/'tree_parts.json').read_text())
                def recover(part):
                    filename=part['name']
                    assert Path(filename).name==filename
                    file=folder/filename
                    if not file.exists() or hashlib.sha256(file.read_bytes()).hexdigest()!=part['sha256']:
                        ContentsClient(session).download(remote+filename,str(file))
                    data=file.read_bytes()
                    assert hashlib.sha256(data).hexdigest()==part['sha256']
                    return gzip.decompress(data)
                tmp=tree.with_suffix('.tmp')
                with ThreadPoolExecutor(3) as pool, tmp.open('wb') as out:
                    for raw in pool.map(recover,parts):out.write(raw)
                with tmp.open('rb') as stream:assert hashlib.file_digest(stream,'sha256').hexdigest()==digest
                tmp.replace(tree)
                for part in parts:(folder/part['name']).unlink()
            with tree.open('rb') as stream:assert hashlib.file_digest(stream,'sha256').hexdigest()==digest
            print('TREE_RECOVERED',name,tree.stat().st_size,digest,flush=True)
            pending.remove(name)
        except (FileNotFoundError,requests.RequestException):
            pass
    if pending:time.sleep(30)
