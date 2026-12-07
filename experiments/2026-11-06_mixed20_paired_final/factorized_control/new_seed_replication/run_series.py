"""Run the six local CPU teacher fits, the five locked student fits, then unlock readout."""
import concurrent.futures
import json
import subprocess
import sys
import time
from teacher import HERE,ROOT,digest,write_json

NEW=tuple(range(206,211))
def run_script(script,seed):
    log=HERE/f"{script}_s{seed}.log"
    with log.open("a") as f:
        subprocess.run([sys.executable,str(HERE/(script+".py")),str(seed)],stdout=f,stderr=subprocess.STDOUT,check=True)
def pair(seed):
    if not (HERE/"teachers"/f"s{seed}"/"locked.json").exists():run_script("teacher",seed)
    if seed!=201 and not (HERE/"students"/f"s{seed}"/"done.json").exists():run_script("student",seed)
    return seed
def main():
    design=json.loads((HERE/"series_design_lock.json").read_text())
    assert design["seeds"]==list(NEW)
    assert all(digest(ROOT/f)==v for f,v in design["sha256"].items())
    # Let the slow pilot gracefully exit when it next writes to its now-archived directory; 201 runs last.
    with concurrent.futures.ThreadPoolExecutor(2) as workers:
        for seed in workers.map(pair,(*NEW,201)):print("fitted",seed,flush=True)
    artifacts={};fits={}
    for seed in NEW:
        teacher=HERE/"teachers"/f"s{seed}"; student=HERE/"students"/f"s{seed}"; inputs=HERE/"inputs"/f"s{seed}.npz"
        t=json.loads((teacher/"locked.json").read_text());s=json.loads((student/"done.json").read_text())
        assert t["best_sha256"]==s["teacher_sha256"]==digest(teacher/"best.pt")
        assert s["outputs"]["D_KD"]["sha256"]==digest(student/"D_KD.pt")
        assert s["n_params"]<=139118
        fits[str(seed)]=dict(teacher_feb_f1=t["validation_f1"],teacher_epoch=t["selected_epoch"],student_feb_f1=s["outputs"]["D_KD"]["score"]["f1"],
                             student_epoch=s["outputs"]["D_KD"]["epoch"],student_parameters=s["n_params"])
        for path in [inputs,teacher/"best.pt",student/"D_KD.pt",teacher/"locked.json",student/"done.json"]:
            artifacts[str(path.relative_to(HERE))]=digest(path)
    write_json(HERE/"lock.json",dict(frozen_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),artifacts=artifacts,
        seeds=list(NEW),fits=fits,series_design_sha256=digest(HERE/"series_design_lock.json"),
        scope="All 5 matched new-seed teachers/students frozen after February selection. No 4/5/S score for new seeds used."))
if __name__=="__main__":main()
