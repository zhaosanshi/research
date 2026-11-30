"""Regressions which change the selection outcome, using the actual new entry point and functions."""

import json
from pathlib import Path
import subprocess
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import select_e as S


class SelectionTests(unittest.TestCase):
    def test_submission_not_judge_alone(self):
        rows = {
            ("a", "E"): dict(state="R", blank=True),
            ("b", "E"): dict(state="W", blank=False),
        }
        score, missing = S.counts(rows, ["a", "b"], "E")
        self.assertEqual((score["net"], score["submitted"], missing), (-1, 1, []))

    def test_missing_candidate_never_shrinks_roster(self):
        rows = {("a", "E"): dict(state="R", blank=False)}
        self.assertEqual(S.counts(rows, ["a", "b"], "E"), (None, ["b"]))

    def test_explicit_abstention_does_not_need_a_judge_label(self):
        value, missing = S.counts({("q", "E"): dict(state="?", blank=True)}, ["q"], "E")
        self.assertEqual((value["net"], value["submitted"], missing), (0, 0, []))

    def test_best_target_is_not_largest_dose(self):
        rows = [
            dict(layer=16, strength=s, target=dict(net=score), missing=[], failures=[])
            for s, score in [("3.5", 71), ("5", 68), ("8", 63)]
        ]
        selected = S.selection(rows, 36)
        self.assertEqual(selected["best_verified"]["strength"], "3.5")
        self.assertTrue(selected["coarse_complete"])
        self.assertFalse(selected["final_selection_permitted"])

    def test_unmeasured_dose_prevents_final_claim(self):
        rows = [
            dict(
                layer=16, strength="3.5", target=dict(net=71), missing=[], failures=[]
            ),
            dict(
                layer=17,
                strength="4",
                target=None,
                missing=["target_judgments"],
                failures=[],
            ),
        ]
        out = S.selection(rows, 36)
        self.assertEqual(out["best_verified"]["strength"], "3.5")
        self.assertFalse(out["final_selection_permitted"])

    def test_reentry_is_not_ignored(self):
        rows = [
            dict(
                layer=16,
                strength=str(s),
                target=dict(net=s * 10),
                missing=[],
                failures=(["mmlu"] if s in (2, 3) else []),
            )
            for s in range(1, 5)
        ]
        self.assertEqual(S.selection(rows, 0)["best_verified"]["strength"], "4")

    def test_ties_are_deterministic(self):
        rows = [
            dict(layer=l, strength=s, target=dict(net=40), missing=[], failures=[])
            for l, s in [(17, "1"), (16, "2"), (16, "1")]
        ]
        self.assertEqual(S.selection(rows, 0)["best_verified"]["strength"], "1")
        self.assertEqual(S.selection(rows, 0)["best_verified"]["layer"], 16)

    def test_zero_baseline_is_a_real_fallback(self):
        row = dict(layer=16, strength="1", target=dict(net=-1), missing=[], failures=[])
        self.assertIsNone(S.selection([row], 0)["best_verified"])

    def test_actual_entry_preserves_all_incumbents(self):
        for key, (_, layer, strength) in S.CURRENT.items():
            process = subprocess.run(
                [sys.executable, S.__file__, key, "--plan"],
                check=True,
                capture_output=True,
                text=True,
            )
            plan = json.loads(process.stdout)
            self.assertIn([layer, S.number(strength)], plan["candidates"])
            self.assertEqual(
                len(plan["candidates"]), len(set(map(tuple, plan["candidates"])))
            )

    def test_empty_roster_is_invalid(self):
        with self.assertRaises(ValueError):
            S.counts({}, [], "baseline_x")

    def test_boundary_is_not_a_final_selection(self):
        row = dict(
            layer=16, strength="8", target=dict(net=100), missing=[], failures=[]
        )
        out = S.selection([row], 0)
        self.assertFalse(out["final_selection_permitted"])
        self.assertIn("search_boundary_check", out["remaining_stages"])

    def test_invalid_values_fail(self):
        for value in ("nan", "inf", "-1"):
            with self.assertRaises(ValueError):
                S.number(value)


if __name__ == "__main__":
    unittest.main()
