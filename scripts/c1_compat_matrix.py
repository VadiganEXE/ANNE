"""Diagnostic target-MoE-input -> donor-MoE-input affine map matrix.

This matrix measures raw activation-space predictability only. It is NOT a
criterion for whether a donor expert function can be represented in the target
model, and must not be used as proof of functional incompatibility.
"""
import json
import time
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from anne.capture_manifest import capture_file_valid, compatibility_fingerprint
CAP = ROOT / "state/capture"
FIT, HOLD, LAM = 6144, 2048, 1e-4
TARGET_LAYERS, DONOR_LAYERS = 24, 40


def pair_metrics(job):
    t, d = job
    with np.load(CAP / "target" / f"L{t}.npz", allow_pickle=False) as zt, \
         np.load(CAP / "donor" / f"L{d}.npz", allow_pickle=False) as zd:
        if not np.array_equal(zt["sample_indices"], zd["sample_indices"]):
            raise ValueError(f"sample indices differ for target {t}, donor {d}")
        xt = zt["Xs"].astype(np.float32)
        xd = zd["Xs"].astype(np.float32)

    if xt.shape[0] < FIT + HOLD or xd.shape[0] < FIT + HOLD:
        raise ValueError(
            f"pair {t},{d} needs {FIT + HOLD} rows; got {xt.shape[0]} and {xd.shape[0]}"
        )
    x_train, y_train = xt[:FIT], xd[:FIT]
    x_hold, y_hold = xt[FIT:FIT + HOLD], xd[FIT:FIT + HOLD]

    # Affine ridge: centering is important because hidden activations are not
    # guaranteed to have zero mean. Solve the regularized normal equations.
    x_mean = x_train.mean(axis=0, keepdims=True)
    y_mean = y_train.mean(axis=0, keepdims=True)
    xc = x_train - x_mean
    yc = y_train - y_mean
    gram = xc.T @ xc
    scale = float(np.trace(gram) / gram.shape[0])
    if not np.isfinite(scale) or scale <= 1e-12:
        raise ValueError(f"target L{t} has degenerate training covariance")
    reg = gram + (LAM * scale) * np.eye(gram.shape[0], dtype=np.float32)
    transform = np.linalg.solve(reg, xc.T @ yc)

    train_pred = xc @ transform + y_mean
    hold_pred = (x_hold - x_mean) @ transform + y_mean

    def relerr(pred, truth):
        denom = max(float(np.linalg.norm(truth)), 1e-12)
        return float(np.linalg.norm(pred - truth) / denom)

    return t, d, {
        "e_train": relerr(train_pred, y_train),
        "e_in": relerr(hold_pred, y_hold),
        "fit_rows": FIT,
        "hold_rows": HOLD,
        "metric": "centered_affine_ridge_relative_frobenius",
        "verdict": "diagnostic_only",
    }


def _atomic_json(path: Path, value):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, sort_keys=True))
    tmp.replace(path)


def main():
    out = ROOT / "state/layer_compat.json"
    target_manifest_path = CAP / "target" / "capture_manifest.json"
    donor_manifest_path = CAP / "donor" / "capture_manifest.json"
    if not target_manifest_path.is_file() or not donor_manifest_path.is_file():
        raise SystemExit("missing target/donor capture manifest; complete both captures first")
    mt = json.loads(target_manifest_path.read_text())
    md = json.loads(donor_manifest_path.read_text())

    shared_fields = (
        "capture_schema_version", "token_fingerprint", "sequence_count",
        "token_count", "sample_seed", "sample_count", "sample_index_seed",
    )
    mismatches = [key for key in shared_fields if mt.get(key) != md.get(key)]
    if mismatches:
        raise SystemExit(f"target/donor capture manifests differ: {mismatches}")
    if mt.get("capture_schema_version") != 2:
        raise SystemExit("capture schema is stale; rerun scripts/c1_capture.py for both models")
    if not mt.get("model_identity") or not md.get("model_identity"):
        raise SystemExit("capture manifests lack model identity; recapture both models")
    if int(mt.get("sample_count", 0)) < FIT + HOLD:
        raise SystemExit(
            f"capture has {mt.get('sample_count')} samples; need at least {FIT + HOLD}"
        )

    token_count = int(mt["token_count"])
    sample_count = int(mt["sample_count"])
    for side, layers in (("target", TARGET_LAYERS), ("donor", DONOR_LAYERS)):
        for layer in range(layers):
            path = CAP / side / f"L{layer}.npz"
            if not capture_file_valid(path, token_count, sample_count):
                raise SystemExit(f"invalid/stale {side} capture L{layer}; recapture that model")

    fingerprint = compatibility_fingerprint(mt, md, FIT, HOLD, LAM)
    progress = ROOT / "state" / f"layer_compat.{fingerprint}.progress.json"
    results = {}
    if progress.exists():
        try:
            candidate = json.loads(progress.read_text())
            for key, value in candidate.items():
                if (isinstance(value, dict) and np.isfinite(value.get("e_in", np.nan))
                        and np.isfinite(value.get("e_train", np.nan))):
                    results[key] = value
        except (OSError, json.JSONDecodeError, TypeError):
            results = {}

    jobs = [(t, d) for t in range(TARGET_LAYERS) for d in range(DONOR_LAYERS)
            if f"{t},{d}" not in results]
    print(f"{len(jobs)} pairs remaining ({len(results)}/960 cached)")
    started = time.time()
    with Pool(2) as pool:
        for n, (t, d, metrics) in enumerate(pool.imap(pair_metrics, jobs), 1):
            results[f"{t},{d}"] = metrics
            if n % 10 == 0:
                _atomic_json(progress, results)
                print(f"{len(results)}/960 in {time.time() - started:.0f}s", flush=True)

    expected = {f"{t},{d}" for t in range(TARGET_LAYERS) for d in range(DONOR_LAYERS)}
    if set(results) != expected:
        raise SystemExit(f"incomplete matrix: {len(results)}/960 pairs; not publishing")
    _atomic_json(progress, results)
    _atomic_json(out, results)
    # Publish the fingerprint last. A crash before this point leaves the old
    # fingerprint, so consumers fail closed rather than accepting stale data.
    fp = ROOT / "state/layer_compat.fingerprint"
    tmp = fp.with_name(fp.name + ".tmp")
    tmp.write_text(fingerprint)
    tmp.replace(fp)

    for t in range(TARGET_LAYERS):
        e, d = min((results[f"{t},{d}"]["e_in"], d) for d in range(DONOR_LAYERS))
        print(f"target L{t:02d}: best donor L{d:02d}, diagnostic held-out error={e:.4f}")
    print("saved 960 raw-activation diagnostics; these are not expert-function compatibility verdicts")


if __name__ == "__main__":
    main()
