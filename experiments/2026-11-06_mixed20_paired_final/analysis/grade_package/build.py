"""Build local offline aggregate score evidence; never include individual flow IDs or arrays."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import zipfile

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parents[1]
sys.path.insert(0,str(EXP/"evaluation"))
from readout import CLASSES, MONTHS, full_meta, arr_sha, file_sha

ROOT = EXP.parents[1]
OUT = ROOT/"reports/2026-11-06_혼합20_최종실험/성적_검산패키지.zip"
FACTOR = EXP/"factorized_control"
TEMPS = EXP/"teachers/temperature_sensitivity"
NEW = FACTOR/"new_seed_replication"


def read_inputs(folder, name, seed, month):
    path = folder/f"{name}_s{seed}_{month}.npy"
    return path,json.loads(path.with_suffix(".json").read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--new-seeds",action="store_true")
    parser.add_argument("--new-factorial",action="store_true")
    parser.add_argument("--new-teachers",action="store_true")
    parser.add_argument("--continued",action="store_true")
    parser.add_argument("--new-continued",action="store_true")
    parser.add_argument("--swap",action="store_true")
    parser.add_argument("--strong-init",action="store_true")
    args = parser.parse_args()
    choices = json.loads((TEMPS/"per_seed_lock.json").read_text())["choices"]
    later = EXP/"teachers/expanded_swap_replication"
    newer_choices = json.loads((later/"selection_lock.json").read_text())["choices"] if args.new_teachers else {}
    groups = {"원래 5시드":list(range(201,206))}
    if args.new_seeds:
        groups["후속 5시드"] = list(range(206,211))
    supports, entries = {}, []
    spec_files = ["PROTOCOL.md","training/protocol.json","factorized_control/RESULTS.md",
                  "factorized_control/init_control/design_lock.json","teachers/temperature_sensitivity/per_seed_lock.json",
                  "teachers/target_generation_control/protocol.json"]
    if args.swap:
        spec_files.append("factorized_control/continued_teacher_swap/design_lock.json")
    if args.strong_init:
        spec_files.append("factorized_control/strengthened_weight_inheritance/design_lock.json")
        initial_path=FACTOR/"strengthened_weight_inheritance/initial_lock.json"
        strong_initials=json.loads(initial_path.read_text())["outputs"]
    for month in MONTHS:
        meta = full_meta(month)
        y = meta["y"].astype(np.int64)
        n = len(CLASSES)
        supports[month] = np.bincount(y,minlength=n).tolist()
        ids_hash,y_hash = arr_sha(meta["id"]),arr_sha(meta["y"])
        for seeds in groups.values():
            for seed in seeds:
                def add(folder, arm, params=None, label=None):
                    path, rec = read_inputs(folder,arm,seed,month)
                    dig = file_sha(path)
                    if not all(val in rec.values() for val in (dig,ids_hash,y_hash)):
                        raise ValueError(f"Source hashes do not match for {path.name}")
                    count = params or rec.get("parameters") or rec["params"]
                    pred = np.load(path, allow_pickle=False)
                    if len(pred)!=len(y) or pred.min()<0 or pred.max()>=n:
                        raise ValueError("Invalid predictions")
                    cm = np.bincount(y*n+pred,minlength=n*n).reshape(n,n)
                    entries.append(dict(model=label or arm, month=month, seed=seed, parameters=count,
                                        source=str(path.relative_to(EXP)),source_sha=dig,
                                        confusion=cm.tolist()))
                if args.swap:
                    add(FACTOR/"continued_teacher_swap/readout/predictions","I_contTeacher_KD_50")
                if args.strong_init:
                    add(FACTOR/"strengthened_weight_inheritance/readout/predictions","I_strongWeights_KD_50",
                        strong_initials[str(seed)]["n_params"])
                if seed<=205:
                    for arm in ("M2","M5","A_CE","A_oldKD","B_CE","B_oldKD","B_strictKD","B_newKD"):
                        add(EXP/"evaluation/predictions",arm,695593 if arm=="M2" else 20180 if arm=="M5" else 49308)
                    add(EXP/"teachers/target_generation_control/predictions","B_strictInKD",49308)
                    for arm in choices:
                        temp=choices[arm][str(seed)]
                        folder=EXP/"evaluation/predictions" if temp==1 else TEMPS/"predictions"
                        add(folder,arm if temp==1 else f"{arm}_T{temp}",49308,arm+"_feb")
                    for arm in ("D_KD","D_CE"):
                        add(FACTOR/"predictions",arm)
                    for arm in ("I_KD_50","R_KD_50"):
                        add(FACTOR/"init_control/predictions",arm)
                    if args.continued:
                        add(FACTOR/"init_control/full_teacher_continuation/predictions","M2_KD_50")
                        add(FACTOR/"init_control/long_ce/predictions","I_CE_50")
                else:
                    for arm in ("M2","D_KD"):
                        add(NEW/"readout/predictions",arm)
                    add(NEW/"long_control/readout/predictions","I_KD_50")
                    if args.new_factorial:
                        for arm in ("A_CE","A_oldKD","B_CE","B_oldKD"):
                            add(EXP/"factorial_replication/predictions",arm,49308)
                    if args.new_teachers:
                        for arm in ("B_strictKD","B_strictInKD"):
                            add(EXP/"teachers/strict_swap_replication/predictions",arm,49308)
                        add(later/"predictions","B_newKD_T1",49308,"B_newKD")
                        for arm,temp in newer_choices[str(seed)].items():
                            add(later/"predictions",f"{arm}_T{temp}",49308,arm+"_feb")
                    if args.new_continued:
                        add(NEW/"full_teacher_continuation/readout/predictions","M2_KD_50",695593)
    payload = json.dumps(dict(classes=CLASSES,series=groups,supports=supports,entries=entries,
                         source_protocol_hashes={p:file_sha(EXP/p) for p in spec_files}),ensure_ascii=False,separators=(",",":"))
    checksum=hashlib.sha256(payload.encode()).hexdigest()
    temp=OUT.with_suffix(".tmp")
    with zipfile.ZipFile(temp,"w",compression=zipfile.ZIP_DEFLATED) as z:
        for name in ("README.md","verify.py"):
            z.write(HERE/name,"검산/"+name)
        z.writestr("검산/counts.json",payload)
        z.writestr("검산/SHA256.txt",checksum+"  counts.json\n")
    temp.replace(OUT)
    print(len(entries),OUT.stat().st_size,checksum)


if __name__ == "__main__":
    main()
