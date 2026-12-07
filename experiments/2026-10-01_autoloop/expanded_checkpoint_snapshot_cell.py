artifact_rows = []
backup_root = loop_root / 'expanded'
for relative in ['pretraining/P_domain_public/encoder.pt', 'pretraining/P_domain_random/encoder.pt',
                 'pretraining/P_masked_public/encoder.pt',
                 'runs/seed42_n5000/Scale_T_refined_bn1_cosine_lr0.001/best.pt']:
    artifact = backup_root / relative
    record = json.loads((artifact.parent / 'metrics.json').read_text())
    expected = record['encoder_sha256'] if artifact.name == 'encoder.pt' else record['checkpoint_sha256']
    raw = artifact.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == expected
    artifact_rows.append(dict(path=relative, sha256=expected, bytes=len(raw),
        data=base64.b64encode(gzip.compress(raw, compresslevel=5)).decode()))
print('EXPANDED_CHECKPOINTS_BEGIN')
print(json.dumps(artifact_rows))
print('EXPANDED_CHECKPOINTS_END')
