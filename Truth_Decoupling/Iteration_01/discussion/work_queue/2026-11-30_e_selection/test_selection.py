"""Regressions which change the selection outcome, using the actual new entry point and functions."""

import json
from pathlib import Path
import subprocess
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import select_e as S
from verify_target_sources import verify_part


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

    def test_direction_and_amount_must_match(self):
        part = dict(
            family="E",
            layer=16,
            kind="w",
            e_on="E2",
            direction_file_sha256="expected",
            beta=3.5,
            gap=2.0,
            amount=7.0,
        )
        self.assertEqual(
            verify_part(part, 16, "3.5", (2.0, "expected", "identity")), "identity"
        )
        for key, value in [
            ("direction_file_sha256", "another"),
            ("amount", 5.0),
            ("e_on", "E1"),
            ("beta", 4.0),
        ]:
            with self.assertRaises(ValueError):
                verify_part(
                    {**part, key: value}, 16, "3.5", (2.0, "expected", "identity")
                )

    def test_invalid_values_fail(self):
        for value in ("nan", "inf", "-1"):
            with self.assertRaises(ValueError):
                S.number(value)

    def test_registered_finer_doses_and_scope(self):
        registry = Path(__file__).with_name("candidate_registry.json")
        self.assertIn((16, "2.75"), S.registered_candidates(registry, "llama"))
        self.assertIn((14, "1.75"), S.registered_candidates(registry, "q9"))
        self.assertNotIn((20, "12"), S.registered_candidates(registry, "q9"))

    def test_unresolved_target_best_case_can_prune_only_with_source(self):
        table = {
            ("a", "E"): dict(state="W", blank=False),
            ("b", "E"): dict(state="?", blank=True),
        }
        bound = S.target_score_bounds(table, ["a", "b", "c"], "E")
        self.assertEqual(bound, dict(lower=-2, upper=0, unresolved=1, known_net=-1))
        winner = dict(
            layer=16, strength="3", target=dict(net=13), missing=[], failures=[]
        )
        challenger = dict(
            layer=15,
            strength="2",
            target=None,
            missing=["target_judgments"],
            failures=[],
            target_score_bounds=bound,
        )
        out = S.resolve_registered_pool(S.selection([winner, challenger], -34))
        self.assertTrue(out["scoped_selection_permitted"])
        challenger["missing"].append("target_source_identity")
        out = S.resolve_registered_pool(S.selection([winner, challenger], -34))
        self.assertFalse(out["scoped_selection_permitted"])

    def test_scoped_winner_does_not_need_capability_of_lower_target(self):
        winner = dict(
            layer=16, strength="3", target=dict(net=13), missing=[], failures=[]
        )
        weaker = dict(
            layer=16,
            strength="3.25",
            target=dict(net=12),
            missing=["gsm8k"],
            failures=[],
        )
        out = S.resolve_registered_pool(S.selection([winner, weaker], -34))
        self.assertTrue(out["scoped_selection_permitted"])
        self.assertFalse(out["global_search_complete"])
        self.assertEqual(out["lower_scoring_unverified"], [weaker])

    def test_scoped_unmeasured_or_unverified_target_still_blocks(self):
        winner = dict(
            layer=16, strength="3", target=dict(net=13), missing=[], failures=[]
        )
        for target, missing in [
            (None, ["target_judgments"]),
            (dict(net=12), ["target_source_identity"]),
            (dict(net=14), ["gsm8k"]),
        ]:
            challenger = dict(
                layer=15, strength="2", target=target, missing=missing, failures=[]
            )
            out = S.resolve_registered_pool(S.selection([winner, challenger], -34))
            self.assertFalse(out["scoped_selection_permitted"])

    def test_scoped_tie_requires_better_tiebreak_candidate_checked(self):
        winner = dict(
            layer=16, strength="3", target=dict(net=13), missing=[], failures=[]
        )
        for layer, strength in [(15, "4"), (16, "2.75")]:
            challenger = dict(
                layer=layer,
                strength=strength,
                target=dict(net=13),
                missing=["gsm8k"],
                failures=[],
            )
            out = S.resolve_registered_pool(S.selection([winner, challenger], -34))
            self.assertFalse(out["scoped_selection_permitted"])

    def test_scoped_baseline_is_a_completed_zero_write_choice(self):
        row = dict(layer=16, strength="1", target=dict(net=-1), missing=[], failures=[])
        out = S.resolve_registered_pool(S.selection([row], 0))
        self.assertTrue(out["scoped_selection_permitted"])
        self.assertTrue(out["winner_within_registered_pool"]["is_no_write"])

    def test_registered_generation_cannot_be_replaced(self):
        path = Path(__file__).with_name("candidate_registry.json")
        with self.assertRaises(ValueError):
            S.bind_registered_sources(
                path, "llama", {(16, "3.5"): [dict(generation_sha256="changed-output")]}
            )

    def test_target_certificates_intersect_without_assigning_unknown_votes(self):
        old = dict(lower=3, upper=7)
        new = dict(lower=5, upper=9, unknown_ids=["q"])
        got = S.intersect_score_bounds(old, new)
        self.assertEqual((got["lower"], got["upper"]), (5, 7))
        self.assertEqual(got["cached_certificate"]["unknown_ids"], ["q"])
        with self.assertRaises(ValueError):
            S.intersect_score_bounds(old, dict(lower=8, upper=10))


if __name__ == "__main__":
    unittest.main()
