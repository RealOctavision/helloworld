"""Paired student error switches and information actually supplied by each teacher.

python analysis/diagnostics.py targets | switches
All service and packet-count groups were specified before reading the new results.
"""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
CAMPAIGN = HERE.parent
ROOT = CAMPAIGN.parents[1]
sys.path.insert(0, str(CAMPAIGN / "evaluation"))
sys.path.insert(0, str(ROOT / "experiments/2026-11-01_flow_diagnosis"))
from readout import CLASSES, MONTHS, SEEDS, PREP, full_meta, get_prediction
from ppi_motif_checks import motifs

INPUTS = ROOT / "experiments/2026-11-01_student_improvements/inputs"
TEACHERS = CAMPAIGN / "teachers"
CONTRASTS = (
    ("position_CE", "A_CE", "B_CE"),
    ("position_oldKD", "A_oldKD", "B_oldKD"),
    ("oldKD_without_regions", "A_CE", "A_oldKD"),
    ("oldKD_with_regions", "B_CE", "B_oldKD"),
    ("matched_teacher_vs_old", "B_oldKD", "B_strictKD"),
    ("expanded_teacher_vs_old", "B_oldKD", "B_newKD"),
    ("matched_teacher_vs_CE", "B_CE", "B_strictKD"),
    ("expanded_teacher_vs_CE", "B_CE", "B_newKD"),
    ("segment_presence_CE", "A_CE", "C_lenCE"),
    ("segment_content_CE", "C_lenCE", "B_CE"),
)
MOTIFS = {"google-www": "google_common4", "spotify": "spotify_unity_prefix",
          "tiktok": "forward_sum1320_late3"}


def save_csv(path, rows):
    if not rows:
        raise ValueError(f"No rows for {path}")
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def softmax(logits):
    shifted = np.asarray(logits, dtype="f8")
    probs = np.exp(shifted - shifted.max(axis=1, keepdims=True))
    return probs / probs.sum(axis=1, keepdims=True)


def target_diagnostics():
    rows = []
    paired = []
    for seed in SEEDS:
        with np.load(INPUTS / f"google_included20_s{seed}.npz") as d:
            ids, y = d["id"], d["y"]
            targets = {"M2": softmax(d["teacher_logits"])}
        for role, path in (("strict", TEACHERS / f"strict_s{seed}.npz"),
                           ("expanded", TEACHERS / "targets" / f"s{seed}.npz")):
            with np.load(path) as d:
                assert np.array_equal(ids, d["id"]) and np.array_equal(y, d["y"])
                targets[role] = d["probs"].astype("f8")
        for role, p in targets.items():
            assert p.shape == (4000, len(CLASSES)) and (p >= 0).all()
            assert np.allclose(p.sum(axis=1), 1, atol=1e-6)
            entropy = -(p * np.log(np.maximum(p, 1e-200))).sum(axis=1)
            true_p = p[np.arange(len(y)), y]
            pred = p.argmax(axis=1)
            for label, group in [("all", np.ones(len(y), bool))] + [
                    (name, y == k) for k, name in enumerate(CLASSES)]:
                rows.append(dict(seed=seed, teacher=role, true_service=label,
                                 n=int(group.sum()), train_target_top1_pct=100*(pred[group] == y[group]).mean(),
                                 mean_true_probability=true_p[group].mean(),
                                 mean_max_probability=p[group].max(axis=1).mean(),
                                 mean_entropy_nats=entropy[group].mean(),
                                 mean_true_neglog=-np.log(np.maximum(true_p[group], 1e-200)).mean()))
        old = targets["M2"].argmax(axis=1)
        for role in ("strict", "expanded"):
            new = targets[role].argmax(axis=1)
            paired.append(dict(seed=seed, alternative=role, n=len(y), old_new_agree=int((old == new).sum()),
                               alternative_correct_only=int(((old != y) & (new == y)).sum()),
                               M2_correct_only=int(((old == y) & (new != y)).sum()),
                               both_correct=int(((old == y) & (new == y)).sum())))
    save_csv(HERE / "fitting_target_profiles.csv", rows)
    save_csv(HERE / "fitting_target_disagreement.csv", paired)


def diagnostic_groups(x, y):
    valid = x[:, 1] != 0
    lengths = valid.sum(axis=1)
    assert np.array_equal(valid, np.arange(30)[None, :] < lengths[:, None])
    groups = {"all": np.ones(len(y), dtype=bool), "len_1to10": lengths <= 10,
              "len_11to20": (lengths >= 11) & (lengths <= 20),
              "len_21to29": (lengths >= 21) & (lengths <= 29), "len_30": lengths == 30}
    assert np.all(np.sum(list(groups.values())[1:], axis=0) == 1)
    for idx, name in enumerate(CLASSES):
        groups[f"class_{name}"] = y == idx
    for name, rule in MOTIFS.items():
        mask = y == CLASSES.index(name)
        matched, _, _ = motifs(x[mask].transpose(0, 2, 1))
        out = np.zeros(len(y), bool)
        out[mask] = matched[rule]
        groups[f"motif_{name}"] = out
    return groups


def switches():
    rows = []
    for month in MONTHS:
        meta = full_meta(month)
        y = meta["y"]
        with np.load(PREP / f"evaluation_{month}.npz") as d:
            groups = diagnostic_groups(d["X"], y)
        for seed in SEEDS:
            needed = {name for _, a, b in CONTRASTS for name in (a, b)} | {"M2"}
            pred = {name: get_prediction(name, seed, month, meta)[0] for name in needed}
            teacher_correct = pred["M2"] == y
            for name, before, after in CONTRASTS:
                before_correct = pred[before] == y
                after_correct = pred[after] == y
                recovered = ~before_correct & after_correct
                lost = before_correct & ~after_correct
                for label, mask in groups.items():
                    n = int(mask.sum())
                    if not n:
                        continue
                    won = int(np.count_nonzero(recovered & mask))
                    failed = int(np.count_nonzero(lost & mask))
                    rows.append(dict(month=month, seed=seed, contrast=name, group=label, n=n,
                                     before_correct=int(np.count_nonzero(before_correct & mask)),
                                     after_correct=int(np.count_nonzero(after_correct & mask)),
                                     recovered=won, lost=failed, accuracy_diff_pp=100*(won-failed)/n,
                                     corrected_when_M2_right=int(np.count_nonzero(recovered & teacher_correct & mask)),
                                     corrected_when_M2_wrong=int(np.count_nonzero(recovered & ~teacher_correct & mask))))
    save_csv(HERE / "paired_flow_switches.csv", rows)


def arrival_times():
    """Observed packet span only. A short flow needs an external end/timeout policy."""
    rows = []
    for month in MONTHS:
        full_meta(month)  # checks the school evaluation file's original SHA
        with np.load(PREP / f"evaluation_{month}.npz") as d:
            x, y = d["X"], d["y"]
        valid = x[:, 1] != 0
        lengths = valid.sum(axis=1)
        assert np.all(valid == (np.arange(30)[None, :] < lengths[:, None]))
        assert (x[:, 0] >= 0).all() and np.all(x[:, 0, 0] == 0)
        elapsed_ms = np.where(valid, x[:, 0], 0).sum(1, dtype="int64")
        for idx, name in [(-1, "all")] + list(enumerate(CLASSES)):
            service = np.ones(len(y), dtype=bool) if idx == -1 else y == idx
            for title, length_filter in [("all", lengths > 0), ("30_packets", lengths == 30),
                                         ("under_30", lengths < 30)]:
                mask = service & length_filter
                if np.any(mask):
                    p50, p95 = np.quantile(elapsed_ms[mask], [.50, .95])
                    rows.append(dict(month=month, service=name, packet_group=title,
                                     n=int(mask.sum()), pct_of_service=100*mask.sum()/service.sum(),
                                     observed_span_p50_ms=p50, observed_span_p95_ms=p95,
                                     flows_touching_ipt_cap=int((x[mask, 0] == 65000).any(1).sum())))
    save_csv(HERE / "packet_arrival_span.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("targets", "switches", "arrival"))
    args = parser.parse_args()
    if args.task == "targets":
        target_diagnostics()
    elif args.task == "switches":
        switches()
    else:
        arrival_times()
