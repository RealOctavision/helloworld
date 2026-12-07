"""One-time, audited admission of the intact A100 backup into its MPS copy."""
import importlib.metadata
import json
from pathlib import Path
import sys
import torch
from migrate_mps import migrate

base=Path(__file__).resolve().parent
root=base/'local_MPS'
sys.path.insert(0,str(root))
import run_experiment as run
run.configure_device('mps',2)
identity=dict(data_manifest_sha256=run.digest(root/'data/data_manifest.json'),
              source_sha256={name:run.digest(root/name) for name in ['run_experiment.py','model.py']},
              versions={name:str(importlib.metadata.version(name)) for name in ['torch','cesnet-models','numpy','scikit-learn']},
              execution=dict(device='mps',cuda=torch.version.cuda,gpu='Apple M5 (Metal/MPS)',
                             deterministic_algorithms=True,tf32=False,arithmetic='FP32 MPS with CPU FP64 GeM'))
# Ensure current initialization still matches the original stage identity before
# changing any checkpoint bindings; restore completed teacher weights unchanged.
for size in ['base','wide']:
 model=run.build_teacher(size,256,42)
 binding=json.loads((root/f'results/pretrain_{size}/config.json').read_text())
 assert run.parameter_digest(model)==binding['initial_parameter_sha256'],f'{size} initialization changed'
 if size=='base':
  model.load_state_dict(torch.load(root/'results/pretrain_base/best.pt',map_location='cpu',weights_only=True))
  model.reset_classifier(20,42)
  binding=json.loads((root/'results/teacher_base/config.json').read_text())
  assert run.parameter_digest(model)==binding['initial_parameter_sha256'],'base transfer initialization changed'
torch.mps.manual_seed(42)
print(migrate(base/'recovered_A100',root,identity,torch.mps.get_rng_state()),flush=True)
