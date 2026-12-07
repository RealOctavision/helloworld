"""Quantify shared January examples across school and newly declared seeds."""
import csv
from itertools import combinations
import numpy as np
from teacher import HERE
from data import exact_keys,read_split,write_json
def run():
    sets={};vals={}
    validation=read_split("google_included20","validation")
    for seed in range(201,211):
        if seed<=205:d=read_split("google_included20",f"main_seed{seed}",200)
        else:
            with np.load(HERE/"inputs"/f"s{seed}.npz") as z:d=dict(z)
        ids=set(d["id"].tolist());pkeys=set(v.tobytes() for v in exact_keys(d["X"]))
        assert len(ids)==len(pkeys)==4000
        sets[seed]=(ids,pkeys);vals[seed]=dict(ids_matched_validation=len(ids&set(validation["id"].tolist())),
            ppi_matched_validation=len(pkeys&set(v.tobytes() for v in exact_keys(validation["X"]))))
    rows=[]
    for a,b in combinations(sets,2):
        ai,ak=sets[a];bi,bk=sets[b]
        h=len(ai&bi);assert len(ak&bk)==h
        paired="new-new" if a>=206 else "historical-new" if b>=206 else "historical-historical"
        rows.append(dict(series=paired,seed_a=a,seed_b=b,common_train_ids=h,pct_of_4000=100*h/4000))
    with (HERE/"january_seed_overlap.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    old=set.union(*(sets[s][0] for s in range(201,206)));new=set.union(*(sets[s][0] for s in range(206,211)))
    write_json(HERE/"january_seed_overlap.json",dict(new_union_distinct_ids=len(new),historical_union_distinct_ids=len(old),union_overlap=len(old&new),
        new_union_ids_absent_from_all_history_fits=len(new-old),per_seed_validation_overlap=vals,
        note="New training seeds drawn independently from the same finite cleaned pool. The February validation and score months are reused."))
if __name__=="__main__":run()
