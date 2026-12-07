"""Prepare transport-sized pieces of each trained tree after its checksum is written."""
from pathlib import Path
import gzip
import hashlib
import json
import time

h=Path('/content/four_recipe')
pending={'google_included20','google_only20','non_google13','all53'}
while pending:
    for name in list(pending):
        folder=h/name
        if not (folder/'tree.json').exists(): continue
        done=folder/'tree_parts.json'
        if not done.exists():
            parts=[]
            with (folder/'tree.ubj').open('rb') as stream:
                while block:=stream.read(12*1024**2):
                    dest=folder/f'tree_{len(parts):03}.gz'
                    data=gzip.compress(block,compresslevel=1,mtime=0)
                    dest.write_bytes(data)
                    parts.append(dict(name=dest.name,sha256=hashlib.sha256(data).hexdigest()))
            tmp=done.with_suffix('.tmp')
            tmp.write_text(json.dumps(parts))
            tmp.replace(done)
        pending.remove(name)
    if pending: time.sleep(20)
