"""Versioned capture identity and validation shared by capture and analysis scripts."""
from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np

CAPTURE_SCHEMA_VERSION = 2
SAMPLE_INDEX_SEED = 11
COMPAT_METRIC_VERSION = "affine-ridge-v2"


def expected_sample_indices(token_count: int, sample_count: int, seed: int = SAMPLE_INDEX_SEED) -> np.ndarray:
    if token_count < 1 or sample_count < 1 or sample_count > token_count:
        raise ValueError("invalid token_count/sample_count")
    return np.random.RandomState(seed).choice(token_count, sample_count, replace=False).astype(np.int32)


def capture_identity(manifest: dict) -> tuple:
    return (
        manifest.get("capture_schema_version"),
        manifest.get("token_fingerprint"),
        manifest.get("sequence_count"),
        manifest.get("token_count"),
        tuple(sorted(manifest.get("domains", []))),
        manifest.get("sample_seed"),
        manifest.get("sample_count"),
        manifest.get("sample_index_seed"),
        manifest.get("model_identity"),
    )


def manifests_compatible(left: dict, right: dict) -> bool:
    return bool(left.get("model_identity") and right.get("model_identity")
                and capture_identity(left) == capture_identity(right))


def compatibility_fingerprint(target: dict, donor: dict, fit_rows: int,
                              hold_rows: int, ridge: float) -> str:
    payload = {
        "target": capture_identity(target),
        "donor": capture_identity(donor),
        "fit_rows": int(fit_rows),
        "hold_rows": int(hold_rows),
        "ridge": float(ridge),
        "metric": COMPAT_METRIC_VERSION,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def capture_file_valid(path: str | Path, token_count: int, sample_count: int,
                       seed: int = SAMPLE_INDEX_SEED) -> bool:
    expected = expected_sample_indices(token_count, sample_count, seed)
    try:
        with np.load(path, allow_pickle=False) as data:
            required = {"N", "Xs", "sample_indices", "topk", "entropy"}
            if not required.issubset(data.files):
                return False
            if int(data["N"]) != token_count:
                return False
            if data["Xs"].shape[0] != sample_count:
                return False
            if data["sample_indices"].shape != expected.shape:
                return False
            if not np.array_equal(data["sample_indices"], expected):
                return False
            if data["topk"].shape[0] != token_count:
                return False
            if data["entropy"].shape[0] != token_count:
                return False
        return True
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
        return False
