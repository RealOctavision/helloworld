"""Build an explicit metadata-only Colab bundle; never include test rows."""
from pathlib import Path
import shutil, json, tarfile, hashlib, time
import numpy as np

HERE = Path(__file__).resolve().parent
OLD = HERE.parent/'2026-11-15_overnight53_local'
ROOT = HERE.parents[1]

def main():
    started=time.monotonic()
    for folder in ['data','large','warmstart']:(HERE/folder).mkdir(exist_ok=True)
    # Archive and reuse the exact prior implementation rather than modifying it.
    for name in ['core.py','train.py','evaluate.py','fit_bias.py','fit_length_bias.py','calibrate_full.py']:
        shutil.copy2(OLD/name,HERE/name)
    p=HERE/'core.py'
    s=p.read_text().replace("PUBLIC=ROOT/'experiments/2026-11-14_main/external_ipt/bundle/public_checkpoint.pth'", "PUBLIC=HERE/'public_checkpoint.pth'")
    s=s.replace("elif readout=='position':", "elif readout=='ordered_residual':\n            self.head=nn.Sequential(nn.LayerNorm(448),nn.Linear(448,256),nn.GELU(),nn.Dropout(.1),nn.Linear(256,C))\n            self.ordered=nn.Sequential(nn.Conv1d(448,64,1),nn.GELU(),nn.Flatten(),nn.LayerNorm(64*30),nn.Linear(64*30,256),nn.GELU(),nn.Dropout(.1),nn.Linear(256,C))\n            nn.init.zeros_(self.ordered[-1].weight);nn.init.zeros_(self.ordered[-1].bias)\n            self.backbone.cnn_ppi.register_forward_hook(self._capture)\n        elif readout=='position':",1)
    s=s.replace('    def forward(self,x):return self.head(self.features(x))', '    def forward(self,x):\n        z=self.features(x);out=self.head(z)\n        return out+self.ordered(self.sequence) if self.readout==\'ordered_residual\' else out',1)
    p.write_text(s)
    p=HERE/'train.py';s=p.read_text().replace("['linear','mlp','wide','position']","['linear','mlp','wide','position','ordered_residual']")
    s=s.replace("    a=p.parse_args();", "    p.add_argument('--warmstart')\n    a=p.parse_args();")
    s=s.replace("    m=m.to(a.device)", "    if a.warmstart:\n        ck=torch.load(a.warmstart,map_location='cpu',weights_only=True)\n        missing,unexpected=m.load_state_dict(ck['state'],strict=False)\n        assert not unexpected and all(k.startswith('ordered.') for k in missing)\n        assert (a.readout=='ordered_residual') == bool(missing)\n    m=m.to(a.device)")
    s=s.replace("sample_prior=sampler.tolist(),", "warmstart_sha256=sha(a.warmstart) if a.warmstart else None,sample_prior=sampler.tolist(),")
    # Keep branch dropout draws from perturbing backbone/MLP dropout streams.
    # Randomness is paired within each architecture, not asserted across architectures.
    p.write_text(s)
    shutil.copy2(ROOT/'experiments/2026-11-14_main/external_ipt/bundle/public_checkpoint.pth', HERE/'public_checkpoint.pth')
    for arm in ['no_ipt','with_ipt']:
        run=OLD/'runs'/f'public_trainbn_mlp_medium30k_{arm}_s815'
        shutil.copy2(run/'best.pt', HERE/'warmstart'/f'{arm}.pt')
        shutil.copy2(run/'protocol.json', HERE/'warmstart'/f'{arm}_protocol.json')
    od=OLD/'data';nd=HERE/'data'
    ci=np.load(od/'calibration_indices.npy');si=np.load(od/'selection_indices.npy');ix=np.r_[ci,si]
    assert np.all(np.load(od/'split.npy',mmap_mode='r')[ci]==1)
    assert np.all(np.load(od/'split.npy',mmap_mode='r')[si]==2)
    for k in ['X','y','id','month','split','group_hash']:
        a=np.load(od/f'{k}.npy',mmap_mode='r');np.save(nd/f'{k}.npy',a[ix])
    np.save(nd/'original_indices.npy',ix)
    for split,original,offset in [('calibration',ci,0),('selection',si,len(ci))]:
        np.save(nd/f'{split}_indices.npy',np.arange(offset,offset+len(original)))
        probe=np.load(od/f'{split}_probe.npy');positions=np.searchsorted(original,probe)
        assert np.array_equal(original[positions],probe)
        np.save(nd/f'{split}_probe.npy',positions+offset)
    meta=json.loads((od/'manifest.json').read_text())
    meta.update(rows=len(ix),source='CESNET-QUICEXT-25-XS',test_included=False,
        mapping='calibration followed by selection; original_indices.npy maps to immutable old XS cache')
    (nd/'manifest.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2)+'\n')
    for name in ['X','y','id','month','split','group_hash','train_cap30000','train_cap100000']:
        shutil.copy2(OLD/'large'/f'{name}.npy',HERE/'large'/f'{name}.npy')
    lm=json.loads((OLD/'large/manifest.json').read_text());lm['source']='CESNET-QUICEXT-25-M'
    (HERE/'large/manifest.json').write_text(json.dumps(lm,indent=2)+'\n')
    assert (np.load(HERE/'large/split.npy',mmap_mode='r')==0).all()
    # The nested 30k cohort must be identical to the original medium cohort by source ID.
    li=np.load(HERE/'large/train_cap30000.npy');mi=np.load(OLD/'medium/train_cap30000.npy')
    assert np.array_equal(np.load(HERE/'large/id.npy',mmap_mode='r')[li],np.load(OLD/'medium/id.npy',mmap_mode='r')[mi])
    files=[HERE/n for n in ['core.py','train.py','evaluate.py','fit_bias.py','fit_length_bias.py','calibrate_full.py','public_checkpoint.pth','run_campaign.py','PROTOCOL.md']]
    files += [p for folder in ['data','large','warmstart'] for p in (HERE/folder).iterdir() if p.is_file()]
    with tarfile.open(HERE/'training_bundle.tar.gz','w:gz',compresslevel=2) as tar:
        for p in files:tar.add(p,arcname=str(p.relative_to(HERE)))
    path=HERE/'training_bundle.tar.gz'
    receipt=dict(files=[str(p.relative_to(HERE)) for p in files],bytes=path.stat().st_size,
        sha256=hashlib.file_digest(path.open('rb'),'sha256').hexdigest(),test_included=False,
        train_rows=lm['rows'],calibration_rows=len(ci),selection_rows=len(si),elapsed=time.monotonic()-started)
    (HERE/'upload_manifest.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt),flush=True)

if __name__=='__main__':main()
