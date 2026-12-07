"""Transfer the checksum-listed public input shards to this experiment's Colab VM."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import sys
import time
import requests
from colab_cli.auth import AuthProvider
from colab_cli.common import state
from colab_cli.contents import ContentsClient

folder = Path(sys.argv[1])
manifest = json.loads((folder / 'protocol.json').read_text())
state.auth_provider = AuthProvider.OAUTH2
session = state.get_session(sys.argv[2] if len(sys.argv) > 2 else 'capstone-midterm-12m-1121')


def upload(part):
    name = part['name']
    assert Path(name).name == name and name.startswith('pack_') and name.endswith('.npz')
    for attempt in range(4):
        try:
            ContentsClient(session).upload(str(folder / name), '/content/' + name)
            return name
        except requests.RequestException:
            if attempt == 3:
                raise RuntimeError('Failed to upload ' + name) from None
            time.sleep(2 ** attempt)


with ThreadPoolExecutor(4) as pool:
    for name in pool.map(upload, manifest['parts']):
        print('Uploaded', name, flush=True)
