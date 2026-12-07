"""Build offline ZIP from immutable artifacts, then verify its extracted CLI."""
import copy
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
VINT = HERE.parent
STUDY = VINT.parent
ROOT = STUDY.parents[1]
PORT = STUDY / "student_support/portable"
REPLAY = VINT / "preserve_source_only"
LOCAL = VINT / "local_followup"
MIDDLE = VINT / "middle_followup"
ZDIR = ROOT / "reports/2026-11-07_야간실험"
LEGACY = ZDIR / "확장학생_오프라인_시연.zip"
DEST = ZDIR / "시기적응_학생비교_시연.zip"
sys.path.insert(0, str(PORT.parent))
import support as st


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


@torch.inference_mode()
def main():
    st.setup()
    legacy_sha = sha(LEGACY)
    assert legacy_sha == "2d35a4a5c9d5a3b5ba211ce4aec4c5f87acbf5849282c11b6e8763f52a8f84d0"
    selection = read(LOCAL / "target_selection.json")
    xp = LOCAL / "target_rows.npz"
    design = STUDY / "earlier_release_only/design.npz"
    assert sha(xp) == selection["x_id_rank_row_sha"]
    assert sha(design) == selection["registered_sources"][str(design.relative_to(ROOT))]
    with np.load(xp) as z, np.load(design) as dz:
        ids = z["id"]
        assert len(ids) == len(np.unique(ids)) == 100434
        np.testing.assert_array_equal(ids, dz["id"][z["row"]])
        y = dz["y20"][z["row"]]
        # Predefined entirely from labels/IDs, irrespective of model output.
        chosen = np.array([np.flatnonzero(y == c)[np.argmin(ids[y == c])] for c in range(20)])
        control = np.argsort(ids, kind="stable")[:1024]
        sample_rows = np.unique(np.r_[chosen, control])
        xs = z["X"][sample_rows]
    classes = read(PORT / "classes.json")
    assert sha(PORT / "classes.json") == read(PORT / "receipt.json")["classes"]
    fixture_positions = np.searchsorted(sample_rows, chosen)
    write(HERE / "examples.json", [{"service": name, "ppi": xs[ix].tolist()}
                                   for name, ix in zip(classes, fixture_positions)])
    zenodo = ROOT / "experiments/2026-10-01_autoloop/current_runtime_results/cross_period_quic22/zenodo_record.json"
    meta = read(zenodo)["metadata"]
    assert meta["license"]["id"] == "cc-by-4.0" and meta["doi"] == "10.5281/zenodo.10728760"

    files = {n: HERE/n for n in ("compare.py", "사용법.md", "examples.json")}
    files["classes.json"] = PORT / "classes.json"
    stats = {}
    fixture_expect = {}
    receipt_by_seed = {q["seed"]: q for q in read(PORT/"receipt.json")["verification"]}
    original_preds = MIDDLE / "w47_predictions.npz"
    assert sha(original_preds) == read(MIDDLE / "w47_predictions_lock.json")["file_sha"]
    replay_lock = read(REPLAY / "models_lock.json")
    for seed in (301, 302):
        base_src = PORT.parent / f"expanded_KD_{seed}.pt"
        base_export = PORT / f"student_{seed}.pt"
        state = REPLAY / f"replay_s{seed}.pt"
        assert sha(base_src) == receipt_by_seed[seed]["source_network_sha"]
        assert sha(base_export) == receipt_by_seed[seed]["model_sha"]
        assert sha(state) == replay_lock["artifacts"][state.name]
        preds = REPLAY / f"pred_W47_s{seed}.npz"
        assert sha(preds) == read(REPLAY / f"evaluation_s{seed}.json")["outputs"][preds.name]
        with np.load(original_preds) as oz, np.load(preds) as rz:
            np.testing.assert_array_equal(ids, oz["id"])
            np.testing.assert_array_equal(ids, rz["id"])
            ref = {"base": oz[f"raw_student_s{seed}"][sample_rows], "replay": rz["replay"][sample_rows]}

        base = st.load(seed, "expanded_KD")
        replay = copy.deepcopy(base)
        replay.load_state_dict(torch.load(state, map_location="cpu", weights_only=True))
        replay.eval()
        replay_export = HERE / f"replay_{seed}.pt"
        trace_x = torch.from_numpy(xs[:8].astype(np.float32))
        traced = torch.jit.trace(replay, (trace_x,), check_inputs=[(trace_x[:1],)])
        torch.jit.save(traced, str(replay_export))
        for name, source, exported in (("base", base, base_export), ("replay", replay, replay_export)):
            entry = f"{name}_{seed}"
            files[entry + ".pt"] = exported
            portable = torch.jit.load(str(exported), map_location="cpu").eval()
            max_prob_error = 0.
            max_replay_logit_error = 0.
            for start in range(0, len(xs), 128):
                batch = torch.tensor(xs[start:start + 128], dtype=torch.float32)
                source_logits = source(batch)
                results = portable(batch)
                p = results[0] if name == "base" else results.softmax(1)
                if name == "replay":
                    max_replay_logit_error = max(max_replay_logit_error, float((results - source_logits).abs().max()))
                max_prob_error = max(max_prob_error, float((source_logits.softmax(1) - p).abs().max()))
                np.testing.assert_array_equal(p.argmax(1).numpy(), ref[name][start:start + len(batch)])
            assert max_prob_error < 1e-6 and max_replay_logit_error < 1e-5
            stats[entry] = {"unique_rows": len(xs), "raw20_max_abs_probability_error": max_prob_error,
                            "archived_top1_mismatches": 0, "source_checkpoint_sha": sha(base_src if name == "base" else state)}
            if name == "replay":
                stats[entry]["raw20_max_abs_logit_error"] = max_replay_logit_error
            fixture_expect[entry] = [classes[c] for c in ref[name][fixture_positions]]

    manifest = {"scope": "mixed20, raw argmax only, frozen CPU models", "seeds": [301, 302],
                "examples": {"source_doi": meta["doi"], "license": "CC BY 4.0", "rows": 20,
                             "rule": "smallest integer ID per true class on the previously examined historical W47 panel"},
                "files": {name: sha(path) for name, path in files.items()}}
    write(HERE / "manifest.json", manifest)
    files["manifest.json"] = HERE / "manifest.json"
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        tmp = Path(tmp)
        archive = tmp / "comparison.zip"
        with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
            for name, path in sorted(files.items()):
                z.write(path, name)
        with zipfile.ZipFile(archive) as z:
            assert z.testzip() is None
            output = tmp / "release"
            z.extractall(output)
        assert all(sha(output / n) == s for n, s in manifest["files"].items())

        def cli(*args):
            return subprocess.check_output([sys.executable, "-I", str(output / "compare.py"), *args],
                                           cwd=output, text=True, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
        result = json.loads(cli("--json"))
        assert result["classes"] == classes
        assert [row["truth"] for row in result["rows"]] == classes
        for role, expected in fixture_expect.items():
            assert [row[role] for row in result["rows"]] == expected
        assert len(cli().strip().splitlines()) == 22
        p = tmp / "custom.json"
        write(p, read(output / "examples.json")[0]["ppi"])
        one = json.loads(cli("--input", str(p), "--scores"))
        for key in fixture_expect:
            row = one["rows"][0]
            prob = row[key + "_scores"]
            assert row["truth"] is None and len(prob) == 20 and abs(sum(prob)-1) < 1e-5
            assert row[key] == fixture_expect[key][0] == classes[int(np.argmax(prob))]
        os.replace(archive, DEST)
    assert sha(LEGACY) == legacy_sha
    write(HERE / "verification.json",
          {"models": stats, "torch": str(torch.__version__), "python": sys.version.split()[0],
           "zip_sha": sha(DEST), "zip_bytes": DEST.stat().st_size, "spring_zip_sha_unchanged": legacy_sha,
           "W47_n": len(ids), "fixed_unique_verification_n": len(xs), "fixtures": len(chosen),
           "cli_fixture_expected_matches": 80, "cli_custom_expected_matches": 4,
           "expected_labels": fixture_expect, "selection_sha": sha(LOCAL/"target_selection.json"),
           "attribution_source_sha": sha(zenodo)})
    print("OK", DEST, DEST.stat().st_size, sha(DEST), stats, flush=True)


if __name__ == "__main__":
    main()
