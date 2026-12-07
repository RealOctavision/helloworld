from pathlib import Path
import zipfile,json,hashlib
work=Path('/content/quic_autonomous_20261105')
assert json.loads((work/'e2_long_results/campaign_status.json').read_text())['state']=='completed'
long_archive=work/'e2_long_recovery.zip'
with zipfile.ZipFile(long_archive,'w',zipfile.ZIP_STORED) as z:
    for p in sorted((work/'e2_long_results').glob('*.zip')): z.write(p,str(p.relative_to(work)))
    for p in sorted((work/'e2_long_results').glob('*.json')): z.write(p,str(p.relative_to(work)))
    for n in ['protocol_e2_long.json','e2_long_stdout.log']: z.write(work/n,n)
index[long_archive.name]=dict(name=long_archive.name,bytes=long_archive.stat().st_size,sha256=hashlib.sha256(long_archive.read_bytes()).hexdigest())
print('LONG_RECOVERY_INDEX',json.dumps(index[long_archive.name]),flush=True)
for p in sorted((work/'e2_long_results').glob('*/metrics.json')):
    m=json.loads(p.read_text())
    print('LONG_METRICS',p.parent.name,m['selected_updates'],m['validation']['uniform_macro_f1'],m['validation']['macro_f1'],m['training']['uniform_macro_f1'],flush=True)
# Visible upload widget, limited to the approved bundle's numbered chunks.
# API: https://github.com/googlecolab/colabtools/blob/main/google/colab/output/_js.py
import base64,hashlib,json
from pathlib import Path
from IPython.display import HTML,JSON,display
from google.colab import output

def save_scaling_part(payload):
    p=json.loads(payload);i=p['index'];group=p['group']
    assert group in ['e3']
    assert isinstance(i,int) and 0<=i<64
    b=base64.b64decode(p['data'],validate=True)
    assert len(b)==p['bytes'] and 0<len(b)<=2097152
    h=hashlib.sha256(b).hexdigest();assert h==p['sha256']
    dst=Path(f'/content/quic_autonomous_{group}_{i}.bin')
    if dst.exists():assert hashlib.sha256(dst.read_bytes()).hexdigest()==h
    else:dst.write_bytes(b)
    return JSON(dict(group=group,index=i,bytes=len(b),sha256=h,verified=True))
output.register_callback('quic_autonomous.save_part',save_scaling_part)
display(HTML('''
<textarea id="payload" aria-label="전송 조각 JSON" rows="3" style="width:95%"></textarea>
<button id="upload">조각 저장</button><pre id="upload-status">E3_UPLOAD_READY</pre>
<script>
document.querySelector('#upload').onclick=async()=>{
 const status=document.querySelector('#upload-status');status.textContent='UPLOADING';
 try{const result=await google.colab.kernel.invokeFunction('quic_autonomous.save_part',[document.querySelector('#payload').value],{});
 status.textContent=JSON.stringify(result.data['application/json']);}
 catch(e){status.textContent='ERROR '+String(e);}
};
</script>'''))
