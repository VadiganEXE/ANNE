import unittest

import numpy as np

from anne.functional_alignment import (
    AlignmentConfig,
    AlignmentRejected,
    build_expert_patch,
)


def silu(x):
    return x / (1.0 + np.exp(-np.clip(x, -80.0, 80.0)))


class FunctionalAlignmentTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(4)
        self.rng = rng
        self.n, self.h, self.i = 1400, 12, 16
        self.xt = rng.normal(size=(self.n, self.h))
        q, _ = np.linalg.qr(rng.normal(size=(self.h, self.h)))
        self.a = q * 1.15
        self.xd = self.xt @ self.a
        self.wg = rng.normal(scale=0.25, size=(self.i, self.h))
        self.wu = rng.normal(scale=0.25, size=(self.i, self.h))
        self.wd = rng.normal(scale=0.2, size=(self.h, self.i))
        self.r, _ = np.linalg.qr(rng.normal(size=(self.h, self.h)))
        act = silu(self.xd @ self.wg.T) * (self.xd @ self.wu.T)
        yd = act @ self.wd.T
        self.yt = yd @ self.r

    def test_folded_patch_matches_target_expert_on_heldout(self):
        patch = build_expert_patch(
            self.xt, self.xd, self.yt, self.wg, self.wu, self.wd,
            AlignmentConfig(
                ridge=1e-10, train_fraction=0.8, keep_channels=self.i,
                max_input_error=1e-5, max_output_error=1e-5,
                min_train_rows=64, seed=11,
            ),
        )
        pred = silu(self.xt @ patch.gate.T) * (self.xt @ patch.up.T)
        pred = pred @ patch.down.T
        self.assertLess(patch.report["input_error_heldout"], 1e-5)
        self.assertLess(patch.report["expert_output_error_heldout"], 1e-5)
        self.assertLess(patch.report["folded_parity_error"], 1e-8)
        self.assertLess(np.linalg.norm(pred - self.yt) / np.linalg.norm(self.yt), 1e-5)

    def test_high_raw_input_error_can_pass_when_expert_ignores_unpredictable_directions(self):
        rng = np.random.default_rng(81)
        noisy = self.xd.copy()
        noisy[:, 6:] += rng.normal(scale=4.0, size=noisy[:, 6:].shape)
        gate = self.wg.copy()
        up = self.wu.copy()
        gate[:, 6:] = 0.0
        up[:, 6:] = 0.0
        act = silu(self.xd @ gate.T) * (self.xd @ up.T)
        donor_y = act @ self.wd.T
        target_y = donor_y @ self.r

        patch = build_expert_patch(
            self.xt, noisy, target_y, gate, up, self.wd,
            AlignmentConfig(
                ridge=1e-10, train_fraction=0.8, keep_channels=self.i,
                max_input_error=1e-6, max_output_error=1e-4,
                min_train_rows=64, seed=11,
            ),
        )
        self.assertGreater(patch.report["input_error_heldout"], 0.1)
        self.assertFalse(patch.report["input_error_gate_applied"])
        self.assertLess(patch.report["expert_output_error_heldout"], 1e-4)

    def test_rejects_poor_input_alignment(self):
        bad = self.rng.normal(size=self.xd.shape)
        with self.assertRaises(AlignmentRejected):
            build_expert_patch(
                self.xt, bad, self.yt, self.wg, self.wu, self.wd,
                AlignmentConfig(
                    keep_channels=self.i, max_input_error=0.01,
                    min_train_rows=64,
                ),
            )

    def test_rejects_insufficient_samples(self):
        with self.assertRaises(AlignmentRejected):
            build_expert_patch(
                self.xt[:100], self.xd[:100], self.yt[:100],
                self.wg, self.wu, self.wd,
                AlignmentConfig(keep_channels=self.i, min_train_rows=512),
            )

    def test_shape_errors_are_explicit(self):
        with self.assertRaises(ValueError):
            build_expert_patch(
                self.xt, self.xd[:-1], self.yt, self.wg, self.wu, self.wd
            )


if __name__ == "__main__":
    unittest.main()
