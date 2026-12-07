import pathlib, hashlib, json
root = pathlib.Path('/content/quic_autoloop_20261001')
source = root / 'code/run_size_augmentation.py'
old_sha, new_sha = 'c51dacfb909b7e2dbf9caa69f2ab1cf9aaf8f7e6842d9cfb18cf0dd25836b934', '77fc7bf9bf1886b653e74e9ff12a40503d7ab59ac0797ba7d33bdc6355987ed8'
original = source.read_text()
actual = hashlib.sha256(original.encode()).hexdigest()
assert actual in [old_sha, new_sha], 'Unexpected SIZE driver source'
assert not (root / 'size_augmentation/plan.json').exists(), 'SIZE experiment already planned; preserve its identity'
assert json.loads((root / 'expanded/pretrain_followup_summary.json').read_text())['status'] == 'failed'
if actual == old_sha:
    archive = root / ('run_size_augmentation_before_guard_fix_' + old_sha[:12] + '.py')
    if archive.exists():
        assert archive.read_text() == original
    else:
        archive.write_text(original)
    assert original.count("['scale_confirmation_summary', 'pretrain_followup_summary', 'student_followup_summary']") == 1
    corrected = original.replace("['scale_confirmation_summary', 'pretrain_followup_summary', 'student_followup_summary']", "['scale_confirmation_summary', 'student_followup_summary']")
    assert hashlib.sha256(corrected.encode()).hexdigest() == new_sha
    source.write_text(corrected)
assert hashlib.sha256(source.read_bytes()).hexdigest() == new_sha
print('SIZE_GUARD_REPAIRED', new_sha, 'original pretraining failure preserved')
