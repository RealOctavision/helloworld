import hashlib,json,shutil,tarfile
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
OLD=HERE.parents[1]/'2026-11-14_main/external_ipt'
def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def dump(path,x):Path(path).write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n')

with np.load(HERE/'all.npz') as z:d=dict(z)
classes=sorted(set(d['app']));assert len(classes)==5
y=np.array([classes.index(a) for a in d['app']]);source=d['source']=='pretrain';test=d['source']=='human'
validation=np.zeros(len(y),dtype=bool);val_days={}
for c,app in enumerate(classes):
    day=max(d['day'][source&(y==c)]);val_days[app]=str(day);validation |= source&(y==c)&(d['day']==day)
train=source&~validation
# Keep each exact reduced representation together across source train/validation;
# target test stays untouched and is separately checked for overlap.
seen_val=set(d['sd_hash'][validation]);train &= np.array([h not in seen_val for h in d['sd_hash']])
assert not set(d['day'][source])&set(d['day'][test])
assert not set(d['sd_hash'][source])&set(d['sd_hash'][test])
counts=np.bincount(y[train],minlength=5);n=400;assert counts.min()>=n,counts
b=HERE/'bundle';b.mkdir(exist_ok=True)
def save(path,idx):
    # A flow file is the observed capture unit. No repeated windows per file.
    np.savez_compressed(path,X=d['X'][idx],y=y[idx],id=d['id'][idx],capture=d['id'][idx],
        day=d['day'][idx],source=d['source'][idx])
save(b/'validation.npz',validation);save(HERE/'test_human.npz',test)
for seed in (701,702):
    rng=np.random.default_rng(seed);idx=np.concatenate([rng.choice(np.flatnonzero(train&(y==c)),n,replace=False) for c in range(5)])
    assert not np.intersect1d(d['id'][idx],d['id'][validation|test]).size
    save(b/f'train_s{seed}.npz',idx)
shutil.copy2(OLD/'bundle/public_checkpoint.pth',b/'public_checkpoint.pth')
shutil.copy2(OLD/'cnn_comparison.py',HERE/'cnn_comparison.py')
p=dict(date='2026-11-15',dataset='UC Davis QUIC',classes=classes,seeds=[701,702],arms=['no_ipt','with_ipt'],
    study='Independent dataset feature-utility replication; scripted-to-human behavior shift, NOT isolated network-location robustness',
    train_per_class=n,train_available=counts.tolist(),validation_counts=np.bincount(y[validation],minlength=5).tolist(),
    test_counts=np.bincount(y[test],minlength=5).tolist(),validation_days=val_days,
    split='Author pretraining files: last UTC capture day per app to validation, earlier app-days to train. Author human-triggered archive exclusively test. Author script-triggered archive audited but not used.',
    input='One first-up-to-30 sequence per original flow file; released packet length (not assumed UDP payload length), direction 1=>+1,0=>-1; IPT=diff(relative_time_seconds)*1000. No absolute timestamps or labels as input.',
    label_source='Original class folders; no packet content/decryption',
    updates=2000,warmup_updates=200,validation_interval=40,batch_size=64,lr=1e-4,weight_decay=1e-4,
    backbone='Same CESNET public 30pktTCNET_256 backbone; new 448-to-5 head, stable GeM and frozen pretrained BN running statistics',
    selection='Source validation macro-F1, then CE, then earlier update; human test not uploaded to training runtime',
    limitations=['2018 legacy QUIC dataset; exact protocol versions/raw PCAP absent in released text',
        'Behavior and capture-day differences; geography/ISP metadata unavailable',
        '83 target flows and only 15-20 per service; not current 20-service external deployment proof',
        'Service-specific capture dates can confound timing; validation uses unseen app-days but not globally disjoint dates across all classes',
        'First observed packets need not be transport connection start; released packet-length convention retained'],
    artifacts={f.name:sha(f) for f in b.iterdir()},test_sha256=sha(HERE/'test_human.npz'),
    source_hashes={str(f):sha(f) for f in [HERE.parent/'discovery/ucd_pretraining.zip',OLD/'discovery/ucd_human.zip',OLD/'discovery/ucd_script.zip']},
    code_hashes={f:sha(HERE/f) for f in ['run.py','cnn_comparison.py','prepare.py']})
dump(HERE/'protocol.json',p)
with tarfile.open(HERE/'training_bundle.tar.gz','w:gz') as t:
    for f in ['run.py','cnn_comparison.py','protocol.json']:t.add(HERE/f,arcname=f)
    t.add(b,arcname='bundle')
print(json.dumps({k:p[k] for k in ['train_per_class','train_available','validation_counts','test_counts','validation_days']},indent=2))
