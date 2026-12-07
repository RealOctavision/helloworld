"""Extract newly recovered formal E3 fits after archive and per-file checks."""
from pathlib import Path
import hashlib
import json
import zipfile

HERE = Path(__file__).resolve().parent
target = HERE/'recovered_e3'
protocol = json.loads((target/'protocol_snapshot.json').read_text())
allowed = {job['id'] for job in protocol['jobs']}
records = []
for archive in sorted((HERE/'recovered_e3_archives').glob('*.zip')):
    if archive.stem not in allowed or (target/archive.stem).exists():
        continue
    metadata = json.loads(archive.with_suffix('.zip.json').read_text())
    assert archive.stat().st_size == metadata['bytes']
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == metadata['sha256']
    with zipfile.ZipFile(archive) as bundle:
        assert bundle.testzip() is None
        assert all(not Path(n).is_absolute() and '..' not in Path(n).parts
                   and Path(n).parts[0] == archive.stem for n in bundle.namelist())
        bundle.extractall(target)
    directory = target/archive.stem
    hashes = json.loads((directory/'file_hashes.json').read_text())
    for name, expected in hashes.items():
        assert Path(name).name == name
        assert hashlib.sha256((directory/name).read_bytes()).hexdigest() == expected
    record = dict(job=archive.stem, verified_files=len(hashes), archive_sha256=metadata['sha256'])
    with (HERE/'e3_recovery_verification.jsonl').open('a') as stream:
        stream.write(json.dumps(record)+'\n')
    records.append(record)
print(json.dumps(records, indent=2))
