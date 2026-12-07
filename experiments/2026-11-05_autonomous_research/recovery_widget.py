# CONTINUATION_RESULTS_RECOVERY_ONLY: execute after foreground supervisor finishes.
from pathlib import Path
import os,base64,hashlib,json,zipfile
from IPython.display import HTML,JSON,display
from google.colab import output
w=Path('/content/quic_autonomous_20261105')
s=json.loads((w/'e2_results/campaign_status.json').read_text())
assert s['state'] in ['completed','failed','budget_stopped','budget_limited_queue'], 'Runner not terminal; do not collect mutable output'
arc=w
index={}
for p in sorted(arc.glob('e2_round1_recovery.zip')):
 index[p.name]=dict(name=p.name,bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest())
print('RECOVERY_INDEX',json.dumps(index,sort_keys=True),flush=True)
def recover_chunk(payload):
 q=json.loads(payload);name=q['file'];i=q['index'];meta=index[name];p=arc/name
 assert isinstance(i,int) and 0<=i<(meta['bytes']+2097151)//2097152
 with p.open('rb')as f:f.seek(i*2097152);b=f.read(2097152)
 return JSON(dict(file=name,index=i,bytes=len(b),sha256=hashlib.sha256(b).hexdigest(),whole_sha256=meta['sha256'],total_bytes=meta['bytes'],data=base64.b64encode(b).decode()))
output.register_callback('quic_autonomous.recover',recover_chunk)
display(HTML('''<input id="recover-request" aria-label="회수 요청 JSON" style="width:90%"><button id="recover-button">결과 조각 읽기</button><pre id="recover-meta">READY</pre><textarea id="recover-data" aria-hidden="true" aria-label="회수 결과 base64" rows=3 style="width:95%"></textarea><script>
document.querySelector('#recover-button').onclick=async()=>{let status=document.querySelector('#recover-meta');status.textContent='READING';try{let r=await google.colab.kernel.invokeFunction('quic_autonomous.recover',[document.querySelector('#recover-request').value],{});let q=r.data['application/json'];document.querySelector('#recover-data').value=q.data;delete q.data;status.textContent=JSON.stringify(q);}catch(e){status.textContent='ERROR '+String(e);}};
</script>'''))
