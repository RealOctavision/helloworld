"""Execute original analysis code, redirecting only output files to this folder."""
from pathlib import Path
import contextlib, hashlib, json, runpy, sys, time
import numpy as np

V = Path(__file__).resolve().parent
H = V.parent
sys.path.insert(0, str(H))
original_write = Path.write_text
records = []

def redirected_write(path, data, *args, **kwargs):
    if path.parent == H and path.suffix == '.json':
        path = V / ('replayed_' + path.name)
    return original_write(path, data, *args, **kwargs)

def difference(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        return max((difference(a[k], b[k]) for k in a), default=0)
    if isinstance(a, list):
        assert len(a) == len(b)
        return max((difference(x, y) for x, y in zip(a, b)), default=0)
    if isinstance(a, (int, float)):
        return abs(a-b)
    assert a == b
    return 0

manifest = {}
for path in sorted(H.glob('*.py')) + sorted(H.glob('*.json')) + sorted((H/'logits').glob('*.npz')):
    manifest[str(path.relative_to(H))] = hashlib.sha256(path.read_bytes()).hexdigest()
original_write(V/'input_hashes.json', json.dumps(manifest, indent=2)+'\n')
Path.write_text = redirected_write
try:
    for file, args in [('adapt.py', []), ('explore.py', ['202501','202504']),
                       ('explore.py', ['202407','202410']), ('explore.py', ['202503','202504']),
                       ('checks.py', [])]:
        sys.argv = [str(H/file), *args]
        start = time.perf_counter()
        log = V/('replay_' + file[:-3] + ('_'+'_'.join(args) if args else '') + '.log')
        with log.open('w') as out, contextlib.redirect_stdout(out):
            runpy.run_path(str(H/file), run_name='__main__')
        rec = dict(script=file, args=args, seconds=time.perf_counter()-start)
        if file != 'adapt.py':
            name = 'checks.json' if file == 'checks.py' else 'explore_'+'_'.join(args)+'.json'
            rec['max_absolute_difference'] = difference(json.loads((H/name).read_text()), json.loads((V/('replayed_'+name)).read_text()))
        records.append(rec)
        original_write(V/'replay_status.json', json.dumps(records, indent=2)+'\n')
        print(rec, flush=True)
finally:
    Path.write_text = original_write
