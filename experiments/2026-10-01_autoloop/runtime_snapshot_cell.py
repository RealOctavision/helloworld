import base64, gzip, hashlib, json, pathlib

backup_root = pathlib.Path('/content/quic_autoloop_20261001')
assert (backup_root / 'expanded').is_dir(), 'Research runtime is missing'
runtime_records = {str(p.relative_to(backup_root)): p.read_text()
                   for p in sorted(backup_root.rglob('*'))
                   if p.is_file() and p.suffix in ['.json', '.csv']}
runtime_snapshot = gzip.compress(json.dumps(runtime_records, ensure_ascii=False).encode(), compresslevel=9)
assert json.loads(gzip.decompress(runtime_snapshot)) == runtime_records
print('RUNTIME_METADATA_BACKUP_BEGIN')
print(json.dumps(dict(files=len(runtime_records), bytes=len(runtime_snapshot),
                     sha256=hashlib.sha256(runtime_snapshot).hexdigest())))
print(base64.b64encode(runtime_snapshot).decode())
print('RUNTIME_METADATA_BACKUP_END')
