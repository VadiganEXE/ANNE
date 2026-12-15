import unittest
from anne.layer_selection import select_compatible_pairs, rank_candidate_pairs

class LayerSelectionTests(unittest.TestCase):
    def test_rejects_bad_input_even_when_legacy_output_metric_is_good(self):
        matrix={f"{t},{d}":{"e_in":1.0+d*.01,"e_out":0.0}
                for t in range(2) for d in range(3)}
        accepted,rejected=select_compatible_pairs(matrix,target_layers=2,donor_layers=3)
        self.assertFalse(accepted); self.assertEqual(set(rejected),{"0","1"})
    def test_selects_by_input_error_only(self):
        matrix={"0,0":{"e_in":.1,"e_out":99.0},"0,1":{"e_in":.2,"e_out":.001}}
        accepted,rejected=select_compatible_pairs(matrix,target_layers=1,donor_layers=2)
        self.assertFalse(rejected); self.assertEqual(accepted["0"]["donor_layer"],0)
    def test_candidate_ranking_does_not_apply_raw_activation_threshold(self):
        matrix={f"{t},{d}":{"e_in":1.0+d*.01} for t in range(2) for d in range(3)}
        ranked=rank_candidate_pairs(matrix,target_layers=2,donor_layers=3,alternatives=2)
        self.assertEqual(ranked["0"]["donor_layer"],0)
        self.assertFalse(ranked["0"]["compatibility_proven"])
        self.assertEqual(len(ranked["0"]["alternatives"]),2)
        self.assertGreater(ranked["0"]["diagnostic_error"],0.25)

    def test_missing_pair_raises(self):
        with self.assertRaises(ValueError):
            select_compatible_pairs({},target_layers=1,donor_layers=1)

if __name__=="__main__": unittest.main()
