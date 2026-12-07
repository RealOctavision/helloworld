import pathlib, hashlib, json, base64
archive=pathlib.Path('/content/quic_autoloop_final_20261001.tar.gz')
assert archive.stat().st_size==194581616
if 'final_backup_part_index' not in globals():
    final_backup_part_index=0
chunk_size=12*1024*1024
with archive.open('rb') as stream:
    stream.seek(final_backup_part_index*chunk_size)
    part=stream.read(chunk_size)
assert part, 'All archive parts already exported'
print('FINAL_BACKUP_PART_BEGIN')
print(json.dumps(dict(part=final_backup_part_index,offset=final_backup_part_index*chunk_size,bytes=len(part),sha256=hashlib.sha256(part).hexdigest(),total_bytes=194581616,total_sha256='d7488cdfcc9ad478c0ab8cbdeb0ecf81f139221e9fcf95d5a447802bb1b06a39')))
print(base64.b64encode(part).decode())
print('FINAL_BACKUP_PART_END')
final_backup_part_index+=1
