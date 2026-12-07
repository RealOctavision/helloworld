"""Compile diagnostic parser copies and replay saved Initial payloads offline."""
import hashlib,json,subprocess
from pathlib import Path
HERE=Path(__file__).resolve().parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
m=json.loads((HERE/'manifest.json').read_text())
image=subprocess.check_output(['docker','image','inspect','quic-capstone-ipfixprobe:5.8.0','--format','{{.Id}}'],text=True).strip()
build=HERE/'build';build.mkdir(exist_ok=True)
base=['docker','run','--rm','--network','none','--cap-drop','ALL','--security-opt','no-new-privileges','--read-only','--cpus','2','--memory','1g','--pids-limit','128','--tmpfs','/tmp:rw,size=256m','--mount',f'type=bind,src={HERE},dst=/probe,readonly']
command=base+['--mount',f'type=bind,src={build},dst=/output','--entrypoint','sh',image,'/probe/build.sh']
p=subprocess.run(command,capture_output=True,text=True,timeout=120)
(build/'compile.log').write_text(p.stdout+p.stderr)
if p.returncode:raise RuntimeError(p.stderr[-4000:])
image_hashes={Path(line.split()[1]).name:line.split()[0] for line in (build/'image_source_sha256.txt').read_text().splitlines()}
for path,digest in m['source_sha256'].items():assert image_hashes[Path(path).name]==digest,(path,'image source mismatch')
results=[]
for name in m['variants']:
 for row in m['inputs']:
    cmd=base+['--entrypoint',f'/probe/build/{name}',image,str(row['tuple'][1])]+['/probe/'+p['path'] for p in row['packets']]
    p=subprocess.run(cmd,capture_output=True,text=True,timeout=15)
    out=HERE/'results'/name/row['case'];out.mkdir(parents=True,exist_ok=True)
    (out/'trace.log').write_text(p.stderr);(out/'result.jsonl').write_text(p.stdout)
    assert p.returncode==0,(name,row['case'],p.stderr[-1000:])
    parsed=[json.loads(line) for line in p.stdout.splitlines()]
    assert len(parsed)==2
    results.append(dict(variant=name,case=row['case'],command=cmd,exit_code=p.returncode,packets=parsed,trace_sha256=sha(out/'trace.log'),result_sha256=sha(out/'result.jsonl')))
    print(name,row['case'],[(x['detected'],x['parsed_ch']) for x in parsed],flush=True)
report=dict(status='complete',diagnostic_only=True,production_fix=False,image_id=image,manifest_sha256=sha(HERE/'manifest.json'),
    run_script_sha256=sha(Path(__file__)),build_script_sha256=sha(HERE/'build.sh'),build_command=command,
    executable_sha256={name:sha(build/name) for name in m['variants']},compiler=(build/'compiler.txt').read_text().splitlines()[0],results=results)
(HERE/'results.json').write_text(json.dumps(report,indent=2)+'\n')
