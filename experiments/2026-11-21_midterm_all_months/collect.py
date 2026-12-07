"""Follow the short Colab job and recover its signed-off result archive."""
import hashlib
from pathlib import Path
import argparse
import time
import zipfile

import requests
from colab_cli.auth import AuthProvider
from colab_cli.common import state
from colab_cli.contents import ContentsClient

parser = argparse.ArgumentParser()
parser.add_argument('--dest', type=Path, default=Path(__file__).resolve().parent)
parser.add_argument('--session', default='capstone-midterm-12m-1121')
parser.add_argument('--log', default='/content/midterm12/train.log')
parser.add_argument('--archive', default='/content/midterm12_results.zip')
args = parser.parse_args()
here = args.dest
state.auth_provider = AuthProvider.OAUTH2
session_name = args.session
log = here / 'colab.log'
last = ''
start = time.monotonic()
while time.monotonic() - start < 3600:
    try:
        client = ContentsClient(state.get_session(session_name))
        client.download(args.log, str(log))
        current = log.read_text()
        if current != last:
            print(current[len(last):], end='', flush=True)
            last = current
        if 'Traceback (most recent call last)' in current:
            raise RuntimeError('Training failed; see colab.log')
        if 'RESULT_SHA256 ' in current:
            checksum = current.rsplit('RESULT_SHA256 ', 1)[1].strip()
            archive = here / 'results.zip'
            client.download(args.archive, str(archive))
            assert hashlib.sha256(archive.read_bytes()).hexdigest() == checksum
            with zipfile.ZipFile(archive) as z:
                assert all(Path(n).name == n for n in z.namelist())
                z.extractall(here / 'results')
            break
    except (FileNotFoundError, requests.RequestException):
        pass
    time.sleep(18)
else:
    raise TimeoutError('No final results received within one hour')
