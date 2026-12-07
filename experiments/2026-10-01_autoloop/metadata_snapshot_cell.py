import gzip, base64
teacher_records = {str(path.relative_to(loop_root / 'teacher')): path.read_text()
                   for path in (loop_root / 'teacher').rglob('*')
                   if path.is_file() and path.suffix in ['.json', '.csv']}
snapshot = gzip.compress(json.dumps(teacher_records, ensure_ascii=False).encode(), compresslevel=9)
print('METADATA_BACKUP_BEGIN')
print(hashlib.sha256(snapshot).hexdigest())
print(base64.b64encode(snapshot).decode())
print('METADATA_BACKUP_END')
