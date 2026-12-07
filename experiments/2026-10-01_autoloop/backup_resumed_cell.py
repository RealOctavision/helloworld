import pathlib, json, hashlib, tarfile, base64, io
root = pathlib.Path('/content/quic_autoloop_20261001')
part = 'teachers_43'
assert part in ['teachers_43', 'teachers_44', 'students_and_reserve', 'students_43', 'students_44', 'capacity_42']
if part.startswith('teachers_'):
    seed = int(part.rsplit('_', 1)[1])
    study = root/f'scaled_size_mixture/seed{seed}'
    studies = [study]
    extras = [root/'code/run_scaled_size_mixture.py', root/f'scaled_size_seed{seed}.log']
    expected_weights = 2
elif part in ['students_43', 'students_44', 'capacity_42']:
    capacity = part == 'capacity_42'
    seed = int(part.rsplit('_', 1)[1])
    study = root/(f'student_capacity/seed{seed}' if capacity else f'robust_teacher_distillation/seed{seed}')
    studies = [study]
    extras = [root/'code'/name for name in (['student_width4.py', 'run_student_capacity.py'] if capacity else ['run_robust_teacher_distillation.py'])]
    extras += [root/('student_capacity.log' if capacity else f'robust_student_seed{seed}.log')]
    expected_weights = 3
else:
    study = root/'robust_teacher_distillation/seed42'
    studies = [study, root/'february_reserved_evaluation', root/'february_holdout']
    extras = [root/f'code/{name}.py' for name in ['run_robust_teacher_distillation', 'run_february_reserved_evaluation']]
    extras += [root/'robust_teacher_distillation.log', root/'february_reserved_evaluation.log']
    assert json.loads((root/'february_reserved_evaluation/summary.json').read_text())['status'] == 'stage_complete'
    expected_weights = 3
summary = json.loads((study/'summary.json').read_text())
assert summary['status'] == 'stage_complete'
for row in summary['rows']:
    run = pathlib.Path(row['run_dir'])
    assert hashlib.sha256((run/'best.pt').read_bytes()).hexdigest() == row['checkpoint_sha256']
    studies.append(run)
files = sorted(set(extras + [p for directory in studies for p in directory.rglob('*')
    if p.is_file() and (p.suffix in ['.pt', '.json', '.csv'] or
        (p.name.endswith('_predictions.npz') and (part != 'capacity_42' or 'generalization' not in p.relative_to(root).parts)))]))
assert sum(p.suffix == '.pt' for p in files) == expected_weights
manifest = {str(p.relative_to(root)): dict(bytes=p.stat().st_size,
    sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in files}
buffer = io.BytesIO()
with tarfile.open(fileobj=buffer, mode='w:gz') as archive:
    for p in files:
        archive.add(p, arcname=str(p.relative_to(root)), recursive=False)
blob = buffer.getvalue()
(root/f'resumed_{part}_backup.tar.gz').write_bytes(blob)
print('RESUMED_ARCHIVE_BEGIN')
print(json.dumps(dict(part=part, bytes=len(blob), sha256=hashlib.sha256(blob).hexdigest(), files=manifest)))
print(base64.b64encode(blob).decode())
print('RESUMED_ARCHIVE_END')
