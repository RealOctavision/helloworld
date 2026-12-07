import base64, gzip, hashlib, json, pathlib
root = pathlib.Path('/content/quic_autoloop_20261001')
read = lambda p: json.loads(p.read_text())
student = read(root / 'expanded/student_followup_summary.json')
scale = read(root / 'expanded/scale_confirmation_summary.json')
size = read(root / 'size_augmentation/summary.json')
assert all(x['status'] == 'stage_complete' for x in [student, scale, size])
paths = [pathlib.Path(r['run_dir']) / 'best.pt' for r in student['rows']
         if r['config']['name'] in ['Followup_b128_ce_a0p5', 'Followup_b128_public5000_a0p5', 'Followup_b128_public1000_a0p5']]
assert len(paths) == 10
paths += [pathlib.Path(r['run_dir']) / 'best.pt' for r in scale['rows']
          if r['config']['budget'] == 5000 and r['config']['seed'] in [43,44]]
paths += [root / 'size_augmentation' / r['role'] / 'runs/seed42_n200' / r['config']['name'] / 'best.pt' for r in size['rows']]
assert len(paths) == len(set(paths)) == 15
artifacts = []
for path in paths:
    raw = path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    assert sha == read(path.parent / 'metrics.json')['checkpoint_sha256']
    artifacts.append(dict(path=str(path.relative_to(root)), sha256=sha, bytes=len(raw),
                          data=base64.b64encode(gzip.compress(raw, compresslevel=5)).decode()))
serialized = json.dumps(artifacts)
assert len(serialized) < 45_000_000, 'Split backup before exceeding notebook output limit'
print('CURRENT_CHECKPOINTS_BEGIN')
print(serialized)
print('CURRENT_CHECKPOINTS_END')
