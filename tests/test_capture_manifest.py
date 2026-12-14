import tempfile
import unittest
from pathlib import Path

import numpy as np

from anne.capture_manifest import (
    capture_file_valid,
    compatibility_fingerprint,
    expected_sample_indices,
    manifests_compatible,
)


class CaptureManifestTests(unittest.TestCase):
    def manifest(self, **updates):
        value = {
            "capture_schema_version": 2,
            "token_fingerprint": "tokens",
            "sequence_count": 64,
            "token_count": 9000,
            "sample_seed": 7,
            "sample_count": 8192,
            "sample_index_seed": 11,
            "model_identity": "model",
        }
        value.update(updates)
        return value

    def test_manifest_compatibility_includes_sample_count_and_schema(self):
        base = self.manifest()
        self.assertTrue(manifests_compatible(base, dict(base)))
        self.assertFalse(manifests_compatible(base, self.manifest(sample_count=4096)))
        self.assertFalse(manifests_compatible(base, self.manifest(capture_schema_version=1)))

    def test_compat_fingerprint_includes_fit_protocol(self):
        target, donor = self.manifest(model_identity="target"), self.manifest(model_identity="donor")
        first = compatibility_fingerprint(target, donor, 6144, 2048, 1e-4)
        self.assertNotEqual(first, compatibility_fingerprint(target, donor, 2048, 1024, 1e-4))
        self.assertNotEqual(first, compatibility_fingerprint(target, donor, 6144, 2048, 1e-3))

    def test_capture_file_checks_full_row_count_and_indices(self):
        n, k = 100, 80
        idx = expected_sample_indices(n, k)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "layer.npz"
            np.savez(path, N=n, Xs=np.zeros((k, 4)), sample_indices=idx,
                     topk=np.zeros((n, 2)), entropy=np.zeros(n))
            self.assertTrue(capture_file_valid(path, n, k))
            np.savez(path, N=n, Xs=np.zeros((40, 4)), sample_indices=idx[:40],
                     topk=np.zeros((n, 2)), entropy=np.zeros(n))
            self.assertFalse(capture_file_valid(path, n, k))


if __name__ == "__main__":
    unittest.main()
