from pathlib import Path
import hashlib,importlib.util,json,requests,zipfile
root=Path('/content/quic_autoloop_20261001/ucdavis19');raw=root/'raw';source=root/'source'
raw.mkdir(parents=True,exist_ok=True);source.mkdir(exist_ok=True)
urls={
 'author_preprocess.py':'https://raw.githubusercontent.com/shrezaei/Semi-supervised-Learning-QUIC-/master/dataProcessInMemoryQUIC.py',
 'cesnet_dataset_utils.py':'https://raw.githubusercontent.com/CESNET/tc-transfer/main/tc_transfer/dataset_utils.py',
}
receipts={}
for name,url in urls.items():
    target=source/name
    if not target.exists():
        response=requests.get(url,timeout=30);response.raise_for_status();target.write_bytes(response.content)
    receipts[name]=dict(url=url,bytes=target.stat().st_size,sha256=hashlib.file_digest(target.open('rb'),'sha256').hexdigest())
print('UCDAVIS_DEPENDENCY',bool(importlib.util.find_spec('gdown')),flush=True)
assert importlib.util.find_spec('gdown'),'gdown not installed'
import gdown
files={'Readme.txt':'1KwgJtdXh5d_xJJyLt1iN7GSNUQ4ANJ8j','pretraining.zip':'1o3clzI1iptkSyiDJC94TTo44Qe_bn5ge','Retraining(human-triggered).zip':'1RuvcfMNE9vzaEZXI-2t1WP7lmd03SSJ8','Retraining(script-triggered).zip':'16UMnu7JMZGtabFL0DuP_5ufH_BJKI8E2'}
for name,file_id in files.items():
    target=raw/name
    if not target.exists():
        partial=target.with_suffix(target.suffix+'.partial')
        print('UCDAVIS_DOWNLOAD_START',name,flush=True)
        result=gdown.download(id=file_id,output=str(partial),quiet=True,use_cookies=False)
        assert result and partial.exists(),name
        if target.suffix=='.zip':
            with zipfile.ZipFile(partial) as z:assert z.testzip() is None
        partial.replace(target)
    row=dict(file_id=file_id,bytes=target.stat().st_size,sha256=hashlib.file_digest(target.open('rb'),'sha256').hexdigest())
    if target.suffix=='.zip':
        with zipfile.ZipFile(target) as z:
            members=[x for x in z.infolist() if not x.is_dir()]
            row.update(member_count=len(members),uncompressed_bytes=sum(x.file_size for x in members),first_names=[x.filename for x in members[:5]])
            first=next(x for x in members if x.filename.endswith('.txt'))
            with z.open(first) as stream:row['first_three_lines']=[stream.readline().decode().strip() for _ in range(3)]
    else:row['text']=target.read_text()
    receipts[name]=row
    (root/'download_receipts.json').write_text(json.dumps(receipts,indent=2))
    print('UCDAVIS_FILE_COMPLETE',json.dumps(dict(name=name,**row)),flush=True)
print('UCDAVIS_DOWNLOAD_COMPLETE',len(files),flush=True)
