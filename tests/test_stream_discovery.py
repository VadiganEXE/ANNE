import unittest

import numpy as np

from anne.donor import DonorStreamer
from anne_np.stream_discovery import select_candidates


class StreamingDiscoveryTests(unittest.TestCase):
    def test_tensor_slice_bytes_reads_only_selected_expert_exact_bytes(self):
        s = DonorStreamer.__new__(DonorStreamer)
        s.weight_map = {"experts.gate_up_proj": "shard-1.safetensors"}
        s.tensor_meta = lambda name: {
            "shape": [3, 2, 4], "dtype": "BF16", "data_offsets": [100, 148]
        }
        calls = []
        s._range_read = lambda shard, start, end, what: (
            calls.append((shard, start, end, what)) or b"x" * (end - start)
        )
        raw = s.tensor_slice_bytes("experts.gate_up_proj", 1)
        self.assertEqual(len(raw), 16)
        self.assertEqual(calls, [
            ("shard-1.safetensors", 116, 132, "experts.gate_up_proj[1]")
        ])

    def test_candidate_selection_preserves_domain_specialist_within_cap(self):
        counts = np.zeros(256, dtype=np.int64)
        weights = np.zeros(256, dtype=np.float64)
        counts[0:3] = [100, 90, 1]
        weights[0:3] = [10.0, 9.0, 0.01]
        contribution = np.zeros(256, dtype=np.float64)
        contribution[0] = 100.0
        domain = {"math": {
            "routing_weight_sum": np.zeros(256, dtype=np.float64),
            "contribution_l2_sum": np.zeros(256, dtype=np.float64),
        }}
        domain["math"]["contribution_l2_sum"][3] = 100.0
        counts[3] = 1
        selected = select_candidates(counts, weights, contribution, domain, keep_per_layer=2)
        self.assertIn(0, selected)
        self.assertIn(3, selected)
        self.assertLessEqual(len(selected), 2)
        self.assertTrue(all(counts[i] > 0 for i in selected))


if __name__ == "__main__":
    unittest.main()
