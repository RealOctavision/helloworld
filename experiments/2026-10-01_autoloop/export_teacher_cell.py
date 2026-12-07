from google.colab import files
teacher_export = pathlib.Path('/content/quic_teacher_stage_20261001.zip')
teacher_work = loop_root / 'teacher'
with zipfile.ZipFile(teacher_export, 'w', zipfile.ZIP_DEFLATED, compresslevel=5) as archive:
    for path in sorted(teacher_work.rglob('*')):
        if path.is_file() and (path.suffix in ['.json', '.csv'] or 'runs' in path.parts):
            archive.write(path, 'teacher/' + str(path.relative_to(teacher_work)))
print('TEACHER_BACKUP_BYTES', teacher_export.stat().st_size,
      'SHA256', hashlib.file_digest(teacher_export.open('rb'), 'sha256').hexdigest(), flush=True)
files.download(str(teacher_export))
