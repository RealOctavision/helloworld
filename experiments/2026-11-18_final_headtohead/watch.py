"""Stream milestone logs from the dedicated L4 while work is running."""
from pathlib import Path
import time
from cloud_files import H,SESSION,state,ContentsClient
import requests
remote=H/"remote";remote.mkdir(exist_ok=True);seen={}
for _ in range(600):
    client=ContentsClient(state.get_session(SESSION))
    for key in ["source","restore","treefit","tree_eval"]:
        try:
            p=remote/(key+".log");tmp=p.with_suffix(".watch")
            client.download("/content/"+p.name,str(tmp));tmp.replace(p)
            lines=p.read_text(errors="replace").splitlines()
            if lines and seen.get(key)!=lines[-1]:
                print(key,lines[-1][:350],flush=True);seen[key]=lines[-1]
        except (requests.RequestException,FileNotFoundError):pass
    if (remote/"tree_downloaded.json").exists():break
    time.sleep(50)
