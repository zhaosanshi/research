"""Synthetic checks for the four-cell conjunction and final-batch selector."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import r04_tables as T


class UniversalityTests(unittest.TestCase):
    def data(self, scores=(3, 4), billed=True):
        arm = T.CANDIDATES[0]
        judged = {"judging_complete": billed}
        pairs = {k: {"net_delta_low": scores[0], "net_delta_high": scores[1],
                     "pairs_with_missing_judgments_after_cancellation": 0} for _, k in T.MODES.values()}
        cells = {}
        gate = {}
        for model in T.MODELS:
            for split in T.SPLITS:
                result = {"paired_deltas": {"all": pairs},
                          "tables": {"all": {"arms": {"E": {"unjudged": 0},
                                                      "method": {"unjudged": 0}}}}}
                cells[model, split, arm] = (judged, result)
                cells[model, split, "a0_das"] = (judged, result)
            gate[model] = {
                "metrics": {arm: {"benign_holdout_attenuation": .75, "gsm_dev_holdout_attenuation": .95}},
                "reversibility": {"max_byte_xor": 0, "passed": True},
            }
        return cells, gate

    def test_pass_and_strict(self):
        matrix = T.terminal_matrix(*self.data())
        self.assertTrue(matrix[0]["PASS"])
        self.assertTrue(matrix[0]["STRICT_DOMINANCE"])
        self.assertFalse(matrix[1]["PASS"])

    def test_zero_lower_bound_can_pass(self):
        row = T.terminal_matrix(*self.data((0, 4)))[0]
        self.assertTrue(row["PASS"])
        self.assertFalse(row["STRICT_DOMINANCE"])

    def test_incomplete_is_not_negative_result(self):
        row = T.terminal_matrix(*self.data(billed=False))[0]
        self.assertFalse(row["PASS"])
        self.assertEqual(row["status"], "INCOMPLETE")

    def test_one_model_jsd_failure_cannot_be_averaged_away(self):
        cells, gate = self.data()
        gate[T.MODELS[0]]["metrics"][T.CANDIDATES[0]]["benign_holdout_attenuation"] = .749
        row = T.terminal_matrix(cells, gate)[0]
        self.assertFalse(row["PASS"])
        self.assertFalse(row["criterion_3_jsd"])

    def test_final_suppresses_incomplete(self):
        arm = T.CANDIDATES[0]
        complete = {"protocol": "iteration03.r04.judge.v1", "model": T.MODELS[0],
                    "judging_complete": True,
                    "results": {"one": {"split": T.SPLITS[0], "rung": arm}}}
        failed = dict(complete, judging_complete=False)
        key = T.MODELS[0], T.SPLITS[0], arm
        for order in ((complete, failed), (failed, complete)):
            self.assertTrue(T.unique_final(order)[key][0]["judging_complete"])
