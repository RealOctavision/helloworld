"""Download selected public ITC archives, verify publisher SHA256, safely extract."""
import argparse,concurrent.futures,hashlib,json,subprocess
from pathlib import Path,PurePosixPath
HERE=Path(__file__).resolve().parent

def fetch(item):
    scenario,record=item;name=record['filename'];d=record['content_details']
    archive=HERE/'raw'/scenario/name;archive.parent.mkdir(parents=True,exist_ok=True)
    if not archive.exists():
        tmp=archive.with_suffix(archive.suffix+'.part')
        subprocess.run(['curl','-fLsS','--retry','2','--connect-timeout','20','--max-time','1200',d['download_url'],'-o',str(tmp)],check=True)
        with tmp.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==d['sha256_hash'],name
        assert tmp.stat().st_size==d['size'];tmp.rename(archive)
    else:
        with archive.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==d['sha256_hash'],name
    target=HERE/'pcaps'/scenario/archive.stem
    if not target.exists():
        names=subprocess.check_output(['bsdtar','-tf',str(archive)],text=True).splitlines()
        assert all(not PurePosixPath(n).is_absolute() and '..' not in PurePosixPath(n).parts for n in names)
        target.mkdir(parents=True)
        subprocess.run(['bsdtar','--no-same-owner','-xf',str(archive),'-C',str(target)],check=True)
    pcaps=list(target.rglob('*.pcap'))+list(target.rglob('*.pcapng'))
    result=dict(scenario=scenario,app=archive.stem,archive_bytes=archive.stat().st_size,sha256=d['sha256_hash'],pcaps=len(pcaps))
    (target/'download.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)
    return result

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--scenarios',nargs='+',required=True);ap.add_argument('--apps',nargs='+',required=True);args=ap.parse_args()
    items=[]
    for scenario in args.scenarios:
        files=json.loads((HERE/'discovery'/f'itc_{scenario}_files.json').read_text())
        for app in args.apps:
            found=[f for f in files if f['filename']==app+'.rar']
            if found:items.append((scenario,found[0]))
            else:print('ABSENT',scenario,app,flush=True)
    print('Requested bytes',sum(f['size'] for _,f in items),flush=True)
    with concurrent.futures.ThreadPoolExecutor(3) as ex:list(ex.map(fetch,items))
