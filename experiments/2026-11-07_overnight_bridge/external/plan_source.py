"""Bind source archives from public v1 archive catalogues, before downloading captures."""
import hashlib
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = Path('/private/tmp/capstone-mingled-v1')
SETS = {'Qom': ['96jwzrp7fd'], 'Baghdad': ['zsffy3j9y6'], 'Tehran': ['9frgkybxhn','4b9xpz4gd3']}

def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def bind(file, content):
    if file.exists() and json.loads(file.read_text()) != content:
        raise RuntimeError(f'Conflicting frozen file {file}')
    if not file.exists():
        file.write_text(json.dumps(content, indent=2, ensure_ascii=False)+'\n')

if __name__ == '__main__':
    selected, catalogues = [], {}
    for site, ids in SETS.items():
        eligible = []
        for key in ids:
            path = WORK/f'{key}.json'
            records = json.loads(path.read_text())
            catalogues[key] = {'sha256':sha(path), 'rows':len(records)}
            for row in records:
                if not re.search(r'\d.*\.(zip|rar)$', row.get('filename',''), re.I):
                    continue
                meta = row.get('content_details', {})
                size = meta.get('size',0)
                uid = row['id']
                if not (0 < size <= 100_000_000 and re.fullmatch(r'[a-f0-9]{64}', meta.get('sha256_hash',''))):
                    continue
                url = f'https://data.mendeley.com/public-files/datasets/{key}/files/{uid}/file_downloaded'
                assert meta['download_url'] == url
                rank = hashlib.sha256(f'capstone-mingled-v1|{key}|{uid}'.encode()).hexdigest()
                eligible.append(dict(site=site, dataset=key, uid=uid, name=row['filename'], bytes=size,
                                     sha256=meta['sha256_hash'], rank=rank, url=url))
        chosen = []
        for entry in sorted(eligible, key=lambda x:x['rank']):
            if len(chosen) < 8 and sum(v['bytes'] for v in chosen)+entry['bytes'] <= 320_000_000:
                chosen.append(entry)
        selected.extend(chosen)
        print(site, 'eligible',len(eligible),'selected',len(chosen),'bytes',sum(v['bytes'] for v in chosen))
    bind(HERE/'source_lock.json', dict(protocol=sha(HERE/'PROTOCOL.md'), planner=sha(Path(__file__)),
                                       catalogues=catalogues, sources=selected))
