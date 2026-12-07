"""Save the exact training order and archived teacher probabilities/one latent signal."""
from setup_kd import BANK, BASE, HIST, OUT, SEEDS, atomic_npz, blocks, byte_hash, np, rc, setup, timestamp, torch


def run(seed):
    pieces = []
    receipts = []
    teacher = rc.Teacher("mixed20", seed)
    teacher_lock = rc.read(BASE / "teacher_selected.json")
    assert teacher_lock["mix"] == .5 and teacher_lock["step"] == 3000
    projector = teacher.old.base.extractor.proj["v"]
    # Deep-path v immediately precedes the raw three-channel positional features.
    dim, bins, raw = projector.shape[0], 4, 5 * 30
    manifest = rc.read(HIST / "data_manifest.json")["files"]
    for name, source in blocks(seed):
        data_sha = rc.sha(source)
        assert manifest[str(source.relative_to(HIST))] == data_sha
        with np.load(source) as data:
            x, y, ids, month = (data[k] for k in ("X", "y", "id", "month"))
        cache = BASE / f"features_{name}_{seed}.npz"
        record = rc.read(cache.with_suffix(".json"))
        assert rc.sha(cache) == record["sha256"]
        assert byte_hash(ids.astype("i8")) == record["ids_sha256"]
        with np.load(cache) as feats:
            np.testing.assert_array_equal(feats["id"], ids)
            f, q = feats["f"], feats["q"]
        # Keep peak memory bounded while retaining the original 512-row dense computation.
        targets = np.concatenate([teacher.from_features(f[i:i+4096], q[i:i+4096])
                                  for i in range(0, len(q), 4096)]).astype("f4")
        hint = f[:, -(raw + dim*bins):-raw].reshape(-1, dim, bins).copy()
        assert np.isfinite(hint).all() and np.allclose(targets.sum(1), 1, atol=1e-5)
        # Test semantic alignment with a fresh forward of the fine-tuned third block.
        sample = np.linspace(0, len(y)-1, 32, dtype=int)
        x_sample = torch.from_numpy(x[sample])
        with torch.inference_mode():
            _, taps = teacher.old.base.extractor.one(teacher.old.base.deep.backbone, x_sample)
        live = taps[1].numpy().reshape(-1, dim, bins)
        np.testing.assert_allclose(live, hint[sample], rtol=3e-3, atol=1.5e-3)
        direct = teacher.prob(x[sample])
        discrepancy = float(np.abs(direct - targets[sample]).max())
        assert discrepancy < 2e-3, discrepancy
        receipts.append(dict(block=name, n=len(y), dataset_sha256=data_sha,
                             cache_sha256=record["sha256"], max_abs_q=discrepancy,
                             max_abs_tap=float(abs(live - hint[sample]).max())))
        pieces.append((ids, y, month, targets, hint))
        del x, y, ids, month, f, q, hint, targets
    ids, y, month, probs, hint = [np.concatenate(a) for a in zip(*pieces)]
    target_path = BANK / f"targets_s{seed}.npz"
    hint_path = BANK / f"hint_s{seed}.npz"
    atomic_npz(target_path, id=ids, y=y, month=month, probs=probs)
    atomic_npz(hint_path, id=ids, features=hint, projector=projector.numpy())
    rc.dump(BANK / f"receipt_s{seed}.json", dict(
        created=timestamp(), seed=seed, protocols=rc.sha(OUT/"PROTOCOL.md"),
        teacher_selection_sha256=rc.sha(BASE/"teacher_selected.json"),
        shape=list(probs.shape), target_sha256=rc.sha(target_path),
        hint_sha256=rc.sha(hint_path), blocks=receipts,
        tool_sha256=rc.sha(OUT/"cache_targets.py")))
    print(seed, len(y), "target and latent bank ready", flush=True)


if __name__ == "__main__":
    setup()
    for seed in SEEDS:
        run(seed)
