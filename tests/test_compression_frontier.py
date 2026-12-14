import unittest

import numpy as np

from anne.functional_alignment import AlignmentConfig, AlignmentRejected
from anne.compression_frontier import build_expert_patch_frontier


def silu(x):
    return x / (1.0 + np.exp(-np.clip(x, -80.0, 80.0)))


class CompressionFrontierTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(19)
        self.n, self.h, self.i = 1200, 8, 12
        self.xt = rng.normal(size=(self.n, self.h))
        q, _ = np.linalg.qr(rng.normal(size=(self.h, self.h)))
        self.xd = self.xt @ (q * 1.1)
        self.g = rng.normal(scale=0.2, size=(self.i, self.h))
        self.u = rng.normal(scale=0.2, size=(self.i, self.h))
        self.d = rng.normal(scale=0.15, size=(self.h, self.i))
        self.g[8:] = 0
        self.u[8:] = 0
        self.d[:, 8:] = 0
        act = silu(self.xd @ self.g.T) * (self.xd @ self.u.T)
        self.y = act @ self.d.T

    def test_returns_target_shape_and_zero_padded_channels(self):
        patch = build_expert_patch_frontier(
            self.xt, self.xd, self.y, self.g, self.u, self.d,
            AlignmentConfig(
                ridge=1e-10, keep_channels=10, min_train_rows=64,
                max_input_error=1e-5, max_output_error=1e-5,
            ),
            widths=[4, 8, 10],
        )
        self.assertEqual(patch.gate.shape, (10, self.h))
        self.assertEqual(patch.up.shape, (10, self.h))
        self.assertEqual(patch.down.shape, (self.h, 10))
        self.assertEqual(patch.report["effective_width"], 8)
        k = patch.report["effective_width"]
        self.assertTrue(np.all(patch.gate[k:] == 0))
        self.assertTrue(np.all(patch.up[k:] == 0))
        self.assertTrue(np.all(patch.down[:, k:] == 0))
        self.assertLess(patch.report["expert_output_error_heldout"], 1e-5)

    def test_rejects_when_no_width_passes(self):
        bad = np.random.default_rng(23).normal(size=self.xd.shape)
        with self.assertRaises(AlignmentRejected):
            build_expert_patch_frontier(
                self.xt, bad, self.y, self.g, self.u, self.d,
                AlignmentConfig(
                    keep_channels=10, min_train_rows=64,
                    max_input_error=1e-5, max_output_error=1e-5,
                ),
                widths=[4, 8],
            )


if __name__ == "__main__":
    unittest.main()
