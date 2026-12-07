# Run inside the authorized Colab notebook after the bounded E3 queue starts.
from pathlib import Path
from datetime import datetime, timezone
import hashlib, json, shutil
from IPython.display import HTML, JSON, display
from google.colab import output

def quic_research_status():
    root = Path('/content/quic_autonomous_20261105')
    rows = []
    for directory in ['e3_preflight', 'e3_results']:
        for source in sorted((root/directory).glob('*.zip')):
            record = source.with_suffix('.zip.json')
            if not record.is_file() or source.name in index:
                continue
            metadata = json.loads(record.read_text())
            raw = source.read_bytes()
            assert len(raw) == metadata['bytes']
            assert hashlib.sha256(raw).hexdigest() == metadata['sha256']
            destination = root/source.name
            if destination.exists():
                assert hashlib.sha256(destination.read_bytes()).hexdigest() == metadata['sha256']
            else:
                shutil.copyfile(source, destination)
            index[source.name] = dict(name=source.name, bytes=len(raw), sha256=metadata['sha256'])
    for path in sorted((root/'e3_results').glob('*/status.json')):
        status = json.loads(path.read_text())
        row = dict(job=path.parent.name, state=status['state'], updates=status.get('updates'),
                   seconds=status.get('elapsed_seconds'))
        metrics = path.parent/'metrics.json'
        if metrics.is_file():
            m = json.loads(metrics.read_text())
            row.update(selected=m['selected_updates'], seconds=m['elapsed_seconds'],
                       validation_uniform=m['validation']['uniform_macro_f1'],
                       validation_natural=m['validation']['macro_f1'])
        elif 'validation' in status:
            row.update(validation_uniform=status['validation']['uniform_macro_f1'])
        rows.append(row)
    result = dict(utc=datetime.now(timezone.utc).isoformat(), process_return=e3_process.poll(),
                  jobs=rows, recovery_index=index,
                  recent_log=(root/'e3_stdout.log').read_text()[-1800:])
    (root/'latest_monitor.json').write_text(json.dumps(result, indent=2))
    return JSON(result)

output.register_callback('quic_autonomous.status', quic_research_status)
display(HTML('''<button id="research-refresh">연구 진행 상태 새로고침</button>
<pre id="research-status" style="white-space:pre-wrap">READY</pre><script>
document.querySelector('#research-refresh').onclick=async()=>{
 const status=document.querySelector('#research-status');status.textContent='READING';
 try{const result=await google.colab.kernel.invokeFunction('quic_autonomous.status',[],{});
 status.textContent=JSON.stringify(result.data['application/json'],null,2);}
 catch(e){status.textContent='ERROR '+String(e);}
};</script>'''))
