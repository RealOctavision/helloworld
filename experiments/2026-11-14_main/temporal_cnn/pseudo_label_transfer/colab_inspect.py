from pathlib import Path
import importlib.metadata,json
root=Path('/content');work=root/'capstone_group_distill_20261115'
print('WORK_EXISTS',work.exists(),flush=True)
if work.exists():
    print('FILES',sorted(str(p.relative_to(work)) for p in work.glob('*')),flush=True)
    for name in ['training/status.json','training/results.json']:
        p=work/name
        if p.exists():
            v=json.loads(p.read_text())
            print(name, v if name.endswith('status.json') else dict(status=v['status'],completed=len(v['results'])),flush=True)
    for p in sorted((work/'training').glob('*/history.json')):
        print(str(p.relative_to(work)),p.read_text(),flush=True)
print('TRAIN_ARCHIVE',[(p.name,p.stat().st_size) for p in root.glob('group_distill_training_results*')],flush=True)
try:print('CESNET',importlib.metadata.version('cesnet-models'),flush=True)
except importlib.metadata.PackageNotFoundError:print('CESNET_MISSING',flush=True)
