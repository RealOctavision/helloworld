import gzip,csv,base64
with zipfile.ZipFile(ArchiveRange()) as z:
    for name in ['cesnet-quic22/README.md','cesnet-quic22/W-2022-47/stats-week.json']:
        body=z.read(name);(out/Path(name).name).write_bytes(body)
    member='cesnet-quic22/W-2022-47/1_Mon/flows-20221121.csv.gz'
    with z.open(member) as packed,gzip.open(packed,'rt',newline='') as text:
        rows=csv.DictReader(text);header=rows.fieldnames;sample=[]
        for _ in range(3):
            row=next(rows);sample.append({k:v for k,v in row.items() if k in ['ID','PPI','APP','CATEGORY','TIME_FIRST','TIME_LAST']})
receipt=dict(header=header,sample=sample,member=member)
(out/'schema_probe.json').write_text(json.dumps(receipt,indent=2))
print('QUIC22_SCHEMA_BEGIN')
print(json.dumps(dict(probe=receipt,readme=(out/'README.md').read_text(),statistics=json.loads((out/'stats-week.json').read_text()))))
print('QUIC22_SCHEMA_END')
