# Visible upload widget, limited to the approved bundle's numbered chunks.
# API: https://github.com/googlecolab/colabtools/blob/main/google/colab/output/_js.py
import base64,hashlib,json
from pathlib import Path
from IPython.display import HTML,JSON,display
from google.colab import output

def save_scaling_part(payload):
    p=json.loads(payload);i=p['index'];group=p['group']
    assert group in ['probe','input','overlay']
    assert isinstance(i,int) and 0<=i<64
    b=base64.b64decode(p['data'],validate=True)
    assert len(b)==p['bytes'] and 0<len(b)<=2097152
    h=hashlib.sha256(b).hexdigest();assert h==p['sha256']
    dst=Path(f'/content/scaling_retry_{group}_{i}.bin')
    if dst.exists():assert hashlib.sha256(dst.read_bytes()).hexdigest()==h
    else:dst.write_bytes(b)
    return JSON(dict(group=group,index=i,bytes=len(b),sha256=h,verified=True))
output.register_callback('scaling_retry.save_part',save_scaling_part)
display(HTML('''
<textarea id="payload" aria-label="전송 조각 JSON" rows="3" style="width:95%"></textarea>
<button id="upload">조각 저장</button><pre id="upload-status">SCALING_RETRY_UPLOAD_READY</pre>
<script>
document.querySelector('#upload').onclick=async()=>{
 const status=document.querySelector('#upload-status');status.textContent='UPLOADING';
 try{const result=await google.colab.kernel.invokeFunction('scaling_retry.save_part',[document.querySelector('#payload').value],{});
 status.textContent=JSON.stringify(result.data['application/json']);}
 catch(e){status.textContent='ERROR '+String(e);}
};
</script>'''))
