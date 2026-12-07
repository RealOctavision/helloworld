from pathlib import Path
import hashlib
import sys
import zipfile

h=Path(__file__).resolve().parent
weak=h.parent/'2026-11-15_weak8_colab'
target=h.parent/'2026-11-15_target90_colab'
with zipfile.ZipFile(Path(sys.argv[1]),'w',zipfile.ZIP_DEFLATED) as z:
    def add(name,data):
        entry=zipfile.ZipInfo(name,date_time=(2026,11,21,0,0,0))
        entry.compress_type=zipfile.ZIP_DEFLATED
        z.writestr(entry,data)
    for dest in ['runner.py','protocol.json']:
        add(dest,(h/dest).read_bytes())
    for dest in ['core.py','features.py','fit_bias.py']:
        add(dest,(weak/dest).read_bytes())
    source=(weak/'context_model.py').read_text()
    assert source.count('nn.Linear(256,53)')==1
    add('context_model.py',source.replace('nn.Linear(256,53)',"nn.Linear(256,config['num_class'])"))
    add('public_checkpoint.pth',(target/'public_checkpoint.pth').read_bytes())
print(hashlib.sha256(Path(sys.argv[1]).read_bytes()).hexdigest())
