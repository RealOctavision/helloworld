"""Lock the unchanged two-by-two training recipe on the five newly drawn seeds."""
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil

import numpy as np

from fit import HERE, ROOT, INPUTS, ARMS, sha, write_json

MAIN=HERE.parent/"training"
NEW=HERE.parent/"factorized_control/new_seed_replication"
SEEDS=tuple(range(206,211))
if (HERE/"protocol.json").exists(): raise FileExistsError("already frozen")
original=json.loads((MAIN/"protocol.json").read_text())
lock=json.loads((NEW/"lock.json").read_text())
assert lock["seeds"]==list(SEEDS)
assert (HERE/"model.py").read_bytes()==(MAIN/"model.py").read_bytes()
main_fit=(MAIN/"fit.py").read_text()
new_fit=(HERE/"fit.py").read_text()
assert new_fit.split("def sha(path):")[1].split('if __name__')[0]==main_fit.split("def sha(path):")[1].split('if __name__')[0]
INPUTS.mkdir(exist_ok=True)
val_orig=ROOT/"experiments/2026-11-01_student_improvements/inputs/google_included20_validation.npz"
assert sha(val_orig)==original["inputs"][val_orig.name]
shutil.copyfile(val_orig,INPUTS/val_orig.name)
sources={}
for s in SEEDS:
    src=NEW/"inputs"/f"s{s}.npz"; cp=NEW/f"teachers/s{s}/best.pt"; run=NEW/f"students/s{s}"
    old=json.loads((run/"done.json").read_text())
    assert all(sha(p)==lock["artifacts"][str(p.relative_to(NEW))] for p in (src,cp,run/"done.json"))
    assert old["teacher_sha256"]==sha(cp)
    targets=run/"matched_train_logits.npz"
    with np.load(src) as d, np.load(targets) as t:
        ids,y,x=d["id"],d["y"],d["X"]
        assert np.array_equal(ids,t["id"]) and np.all(np.bincount(y,minlength=20)==200)
        logits=t["logits"]
        assert logits.shape==(4000,20) and np.isfinite(logits).all()
        out=INPUTS/f"google_included20_s{s}.npz"
        np.savez_compressed(out,id=ids,y=y,X=x,teacher_logits=logits)
    sources[str(s)]=dict(source=sha(src),checkpoint=sha(cp),logits=sha(targets),joined_train=sha(out))
p={k:original[k] for k in ("batch_size","epochs","warmup","updates","optimizer","kd","initialization","order","selection","model","parameters")}
p.update(utc=datetime.now(timezone.utc).isoformat(),seeds=list(SEEDS),arms=ARMS,input_source=sources,
    source_m2_lock=sha(NEW/"lock.json"),original_primary=sha(MAIN/"protocol.json"),
    code_sha256={k:sha(HERE/k) for k in ("model.py","fit.py","freeze.py")},
    inputs={f.name:sha(f) for f in INPUTS.glob("*.npz")},
    scope="Requested 2x2 replication, after 201–205 experiment. Same full fitness implementation and original primary school Apr/May rows. Evaluate all 20 runs only after checkpoint lock; no recipe search. Report 4 simple effects (B minus A within each CE/KD, KD minus CE within each A/B), factorial interaction and marginal effects, per-seed results, crossed seed/date intervals, separately from the original 201–205. Local CPU M2 and distinct training IDs change together; without claiming a pure seed/hardware effect.")
write_json(HERE/"protocol.json",p)
print("factorial design frozen",sha(HERE/"protocol.json"),flush=True)
