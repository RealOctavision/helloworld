"""Bring back verified inputs and paired predictions from the dedicated L4."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib,json,time
from cloud_files import H, SESSION, state, ContentsClient
import requests

remote=H/"remote";remote.mkdir(exist_ok=True)
def fetch(name,sha=None):
    p=remote/name
    if sha and p.exists() and hashlib.sha256(p.read_bytes()).hexdigest()==sha:return
    client=ContentsClient(state.get_session(SESSION))
    tmp=p.with_suffix(p.suffix+".part")
    client.download("/content/"+name,str(tmp))
    if sha:assert hashlib.sha256(tmp.read_bytes()).hexdigest()==sha,name
    tmp.replace(p)
def retry(item):
    for attempt in range(5):
        try:return fetch(*item)
        except requests.RequestException:
            if attempt==4:raise RuntimeError(item[0]) from None
            time.sleep(2+attempt)
def wait_for(name):
    while True:
        try:fetch(name);return json.loads((remote/name).read_text())
        except (requests.RequestException,FileNotFoundError):time.sleep(45)
if __name__=="__main__":
    for manifest,marker in [("restore_exports.json","inputs_downloaded.json"),("tree_exports.json","tree_downloaded.json")]:
        records=wait_for(manifest)
        if manifest.startswith("restore") and (H/"train/ready.json").exists():
            print("Local training rows already verified",flush=True);continue
        with ThreadPoolExecutor(4) as pool:list(pool.map(retry,records.items()))
        (remote/marker).write_text(json.dumps(dict(verified=len(records))))
        print("verified",manifest,len(records),flush=True)
