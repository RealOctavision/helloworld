backup_seed = 42
saved = json.loads((loop_root / 'teacher/teacher_summary.json').read_text())
config = saved['selected']['config']
run_dir = loop_root / 'teacher/runs' / f'seed{backup_seed}_n{config["budget"]}' / config['name']
record = json.loads((run_dir / 'metrics.json').read_text())
checkpoint_bytes = (run_dir / 'best.pt').read_bytes()
assert hashlib.sha256(checkpoint_bytes).hexdigest() == record['checkpoint_sha256']
checkpoint_compressed = gzip.compress(checkpoint_bytes, compresslevel=5)
print('CHECKPOINT_BACKUP_BEGIN')
print(json.dumps(dict(seed=backup_seed, name=config['name'], budget=config['budget'],
      sha256=record['checkpoint_sha256'], bytes=len(checkpoint_bytes))))
print(base64.b64encode(checkpoint_compressed).decode())
print('CHECKPOINT_BACKUP_END')
