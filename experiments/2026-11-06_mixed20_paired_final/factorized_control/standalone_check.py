"""Replay from a temporary directory containing only torch classifier code, 15 compact states and sample inputs."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"evaluation"))
from readout import PREP, SEEDS, CLASSES, write_json, arr_sha

CODE = '''
import sys, pathlib, json, numpy as np, torch
where=pathlib.Path(sys.argv[1])
sys.path.insert(0,str(where))
from factor_model import load_compact
assert "cesnet_models" not in sys.modules and "models" not in sys.modules
x=torch.from_numpy(np.load(where/"input.npy")).float()
torch.set_num_threads(1)
refs=np.load(where/"expected.npz")
rows=[]
with torch.inference_mode():
    for key in refs.files:
        predicted=load_compact(where/(key+".pt"))(x).argmax(1).numpy()
        different=int(np.count_nonzero(predicted!=refs[key]))
        assert different==0
        rows.append(dict(name=key,n=len(x),n_mismatches=different))
assert "cesnet_models" not in sys.modules and "models" not in sys.modules
(where/"observed.json").write_text(json.dumps(rows))
'''


def run():
    with tempfile.TemporaryDirectory(prefix="only_compact_") as tmp:
        t=Path(tmp)
        with np.load(PREP/"evaluation_202504.npz") as d:
            ids=d["id"]; y=d["y"]
            rng=np.random.default_rng(20261106)
            ix=np.sort(np.concatenate([rng.choice(np.flatnonzero(y==c),4,replace=False) for c in range(20)]))
            x=d["X"][ix]
            np.save(t/"input.npy",x,allow_pickle=False)
        shutil.copy2(HERE/"factor_model.py",t/"factor_model.py")
        refs={}
        for seed in SEEDS:
            for arm in ("D0","D_CE","D_KD"):
                key=f"{arm}_s{seed}"
                shutil.copy2(HERE/"runs"/f"s{seed}"/f"{arm}.pt",t/(key+".pt"))
                refs[key]=np.load(HERE/"predictions"/f"{key}_202504.npy")[ix]
        np.savez(t/"expected.npz",**refs)
        subprocess.run([sys.executable,"-I","-c",CODE,str(t)],cwd=t,check=True)
        rows=json.loads((t/"observed.json").read_text())
    write_json(HERE/"standalone_deployment.json",dict(inference_dependencies=["torch","factor_model.py","one compact .pt file"],
        visual_class_mapping=CLASSES,input_layout="float32 [N,3,30], school canonical IPT milliseconds, direction, packet size",
        class_index_order=CLASSES,condition="new isolated-interpreter process in temporary directory, no school/model/cesnet imports",
        sample_ids_sha256=arr_sha(ids[ix]),rows=rows))
if __name__=="__main__":run()
