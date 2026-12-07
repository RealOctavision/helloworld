# Visible notebook upload only. This cell does not start a training process.
import base64, hashlib, json, zipfile
from pathlib import Path
from IPython.display import HTML, JSON, display
from google.colab import output

E9_SHA = 'f8094ad0f2ffa43baf56a1b94a3cb261e0ba26ef3a2bbe9d85b941001a47915f'
E9_BYTES = 7481656
E9_PARTS = 4
e9_root = Path('/content/quic_autonomous_20261105/e9')

def save_e9_part(payload):
    p = json.loads(payload)
    part = p['index']
    assert isinstance(part, int) and 0 <= part < E9_PARTS
    data = base64.b64decode(p['data'], validate=True)
    assert 0 < len(data) <= 2097152 and len(data) == p['bytes']
    digest = hashlib.sha256(data).hexdigest()
    assert digest == p['sha256']
    destination = Path(f'/content/quic_e9_part_{part}.bin')
    if destination.exists():
        assert hashlib.sha256(destination.read_bytes()).hexdigest() == digest
    else:
        destination.write_bytes(data)
    result = dict(index=part, bytes=len(data), sha256=digest, verified=True)
    parts = [Path(f'/content/quic_e9_part_{i}.bin') for i in range(E9_PARTS)]
    if all(path.is_file() for path in parts):
        whole = b''.join(path.read_bytes() for path in parts)
        assert len(whole) == E9_BYTES and hashlib.sha256(whole).hexdigest() == E9_SHA
        bundle = Path('/content/quic_autonomous_20261105/e9_bundle.zip')
        if bundle.exists():
            assert hashlib.sha256(bundle.read_bytes()).hexdigest() == E9_SHA
        else:
            bundle.write_bytes(whole)
        with zipfile.ZipFile(bundle) as z:
            assert z.testzip() is None
            assert all(not Path(n).is_absolute() and '..' not in Path(n).parts for n in z.namelist())
            hashes = json.loads(z.read('bundle_hashes.json'))
            assert set(z.namelist()) == set(hashes) | {'bundle_hashes.json'}
            for name, expected in hashes.items():
                assert hashlib.sha256(z.read(name)).hexdigest() == expected
                if (e9_root/name).exists():
                    assert hashlib.sha256((e9_root/name).read_bytes()).hexdigest() == expected
            z.extractall(e9_root)
        result.update(bundle_ready=True, bundle_sha256=E9_SHA, bundle_bytes=E9_BYTES,
                      verified_files=len(hashes), training_started=False)
    return JSON(result)

output.register_callback('quic_autonomous.save_e9_part', save_e9_part)
display(HTML('''<textarea aria-label="E9 전송 조각 JSON" id="e9-payload" rows="3" style="width:95%"></textarea>
<button id="e9-upload">E9 조각 저장</button><pre id="e9-upload-status">E9_UPLOAD_READY</pre>
<script>document.querySelector('#e9-upload').onclick=async()=>{
const status=document.querySelector('#e9-upload-status');status.textContent='UPLOADING';
try{const r=await google.colab.kernel.invokeFunction('quic_autonomous.save_e9_part',[document.querySelector('#e9-payload').value],{});
status.textContent=JSON.stringify(r.data['application/json']);}
catch(e){status.textContent='ERROR '+String(e);}
};</script>'''))
