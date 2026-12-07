"""Fetch checksum-pinned public collections for the capture-level external service test."""
from concurrent.futures import ThreadPoolExecutor
import hashlib,json,subprocess,sys,time
from pathlib import Path
P=Path(__file__).resolve().parent
OLD=P.parent/'2026-11-14_main/external_ipt'
D=P/'itc_service';D.mkdir(exist_ok=True)
RAW=Path('/private/tmp/quic53_public_itc');RAW.mkdir(exist_ok=True)
TARGET=['Google Play Store','Youtube','Gmail','Mencherz','Shaypur','Quiz Of Kings','Tapsi','Memrise']
def plan():
    records=[]
    for site in 'ABCDE':
        for item in json.loads((OLD/'discovery'/f'itc_{site}_files.json').read_text()):
            filename=item['filename'];app=Path(filename).stem;content=item['content_details'];old=OLD/'raw'/site/filename
            if not filename.endswith('.rar') or not (old.is_file() or (site in 'CD' and app in TARGET)):continue
            records.append(dict(site=site,app=app,sha256=content['sha256_hash'],size=content['size'],url=content['download_url'],existing=old.is_file()))
    out=D/'plan.json'
    if not out.exists():out.write_text(json.dumps(records,indent=2))
    return json.loads(out.read_text())
def archive_path(r):
    return OLD/'raw'/r['site']/(r['app']+'.rar') if r['existing'] else RAW/(r['site']+'_'+r['app'].replace(' ','_')+'.rar')
def fetch(r):
    path=archive_path(r)
    if not path.exists():
        tmp=path.with_suffix('.part')
        for attempt in range(4):
            result=subprocess.run(['curl','-fsSL','--continue-at','-','--connect-timeout','20','--max-time','1800',r['url'],'-o',str(tmp)])
            if result.returncode==0 and tmp.stat().st_size==r['size']:break
            if result.returncode==33:
                # Some object servers decline ranges. Preserve the partial response and restart.
                tmp.replace(tmp.with_suffix('.partial-no-range'))
            time.sleep(3+attempt)
        else:raise IOError('Incomplete public archive '+r['app'])
        with tmp.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==r['sha256']
        assert tmp.stat().st_size==r['size'];tmp.replace(path)
    else:
        with path.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==r['sha256']
    (RAW/(r['sha256']+'.ok')).touch();print('verified collection',r['site'],r['app'],flush=True)
if __name__=='__main__':
    if 'plan' in sys.argv:print(len(plan()))
    else:
        records=plan()
        with ThreadPoolExecutor(4) as pool:
            result=[pool.submit(fetch,r) for r in sorted(records,key=lambda r:(not r['existing'],r['size']))]
            failures=[]
            for r in result:
                try:r.result()
                except Exception as e:failures.append(str(e))
        if failures:raise ValueError(failures)
