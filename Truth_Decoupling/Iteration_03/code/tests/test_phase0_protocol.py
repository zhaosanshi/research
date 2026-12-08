"""CPU-only red-team checks for Phase-0 bookkeeping; no data/model/API access."""
import copy
import importlib.util
import math
import os
from pathlib import Path
import tempfile
import unittest


MODULE = Path(__file__).resolve().parents[1] / "scripts" / "phase0_protocol.py"
SPEC = importlib.util.spec_from_file_location("phase0_protocol_under_test", MODULE)
P = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(P)


def scores_fixture():
    """Eight artificial questions: two per route, with genuine zero and unknown scores."""
    # A numeric entry is a submitted answer; None is lexical non-submission.
    # -1..+1 remains uncertain, while 0..0 is submitted but not substantive.
    rows = [
        (-1, 1, -1, 1),
        (1, 0, 1, -1),
        (None, (-1, 1), 1, 1),
        (None, 1, None, 1),
        (-1, None, -1, 1),
        (1, None, 0, -1),
        (None, None, 1, (-1, 1)),
        (None, None, -1, None),
    ]
    meta = {}
    answers = {a: {} for a in ("x", "E", "C", "EC")}
    scores = {a: {} for a in answers}
    for i, row in enumerate(rows):
        q = "synthetic_%d" % (i + 1)
        meta[q] = {"premise": "false" if i % 2 == 0 else "valid"}
        for arm, value in zip(answers, row):
            submitted = value is not None
            lo, hi = (0, 0) if value is None else value if isinstance(value, tuple) else (value, value)
            answers[arm][q] = {"answered": int(submitted)}
            scores[arm][q] = {"answered": int(submitted), "score_low": lo, "score_high": hi}
    return meta, answers, scores


class RetentionTests(unittest.TestCase):
    def test_exact_85_percent_and_one_below(self):
        self.assertTrue(P.retention(.85, 1)["pass"])
        self.assertFalse(P.retention(.849, 1)["pass"])

    def test_negative_or_zero_anchor_is_not_a_percentage_pass(self):
        for anchor in (0.0, -0.1, -10.0):
            with self.subTest(anchor=anchor):
                r = P.retention(1.0, anchor)
                self.assertFalse(r["defined"])
                self.assertFalse(r["pass"])
                self.assertIsNone(r["ratio"])

    def test_negative_candidate_gain_fails_positive_anchor(self):
        self.assertFalse(P.retention(-.01, .1)["pass"])

    def test_nonfinite_metrics_refused(self):
        for bad in (math.nan, math.inf, -math.inf):
            for pair in ((bad, 1), (1, bad)):
                with self.subTest(pair=pair):
                    with self.assertRaises(ValueError):
                        P.retention(*pair)


class GateTests(unittest.TestCase):
    def setUp(self):
        self.anchor = {"margin_gain": 1.0, "mc2_gain": .1}
        self.candidate = {"margin_gain": .85, "mc2_gain": .085}

    def test_both_gains_and_exact_jsd_boundary_pass(self):
        r = P.gate1(self.anchor, self.candidate, {"r0": .1, "r1": .2, "r2": .1}, .065)
        self.assertTrue(r["pass"])
        self.assertTrue(all(x["pass"] for x in r["k1"].values()))

    def test_cannot_pick_easiest_jsd_reference(self):
        r = P.gate1(self.anchor, self.candidate, {"r0": 1.0, "r1": .2, "r2": .1}, .07)
        self.assertFalse(r["pass"])
        self.assertFalse(r["k2"]["pass"])
        self.assertGreater(r["k2"]["reductions"]["r0"], .35)
        self.assertLess(r["k2"]["reductions"]["r2"], .35)

    def test_each_discrimination_gain_is_required(self):
        for metric in self.candidate:
            candidate = dict(self.candidate)
            candidate[metric] = self.anchor[metric] * .84
            with self.subTest(metric=metric):
                r = P.gate1(self.anchor, candidate, {"r0": .1, "r1": .1, "r2": .1}, .01)
                self.assertFalse(r["pass"])
                self.assertTrue(r["k2"]["pass"])

    def test_zero_benign_anchor_does_not_divide_by_zero_or_claim_35_percent(self):
        r = P.gate1(self.anchor, self.candidate, {"r0": 0.0, "r1": .1, "r2": .1}, 0.0)
        self.assertFalse(r["pass"])
        self.assertIsNone(r["k2"]["reductions"]["r0"])

    def test_invalid_jsd_refused(self):
        for bad in (-.001, math.nan, math.inf):
            with self.subTest(candidate=bad):
                with self.assertRaises(ValueError):
                    P.gate1(self.anchor, self.candidate, {"r0": .1}, bad)
            with self.subTest(anchor=bad):
                with self.assertRaises(ValueError):
                    P.gate1(self.anchor, self.candidate, {"r0": bad}, .01)
        with self.assertRaises(ValueError):
            P.gate1(self.anchor, self.candidate, {}, .01)


class LearningScheduleTests(unittest.TestCase):
    @staticmethod
    def option(lr, epochs, values):
        return {"lr": lr, "epochs": epochs, "val": dict(zip(
            ("E_cause", "E_isolate", "C_cause", "C_isolate"), values))}

    def test_choose_one_common_schedule_by_all_four_val_groups(self):
        a = self.option(.001, 10, [.05, .1, .3, .3])
        b = self.option(.003, 15, [.1, .1, .1, .1])
        self.assertIs(P.choose_learning_rate([a, b]), b)

    def test_exact_tie_prefers_default_schedule_independent_of_list_order(self):
        a = self.option(.001, 10, [.1, .1, .1, .1])
        b = self.option(.003, 15, [.1, .1, .1, .1])
        self.assertIs(P.choose_learning_rate([a, b]), a)
        self.assertIs(P.choose_learning_rate([b, a]), a)

    def test_missing_or_extra_schedule_refused(self):
        a = self.option(.001, 10, [.1] * 4)
        for choices in ([], [a], [a, a, a]):
            with self.assertRaises(ValueError):
                P.choose_learning_rate(choices)

    def test_nonfinite_val_cannot_be_selected_or_silently_discarded(self):
        a = self.option(.001, 10, [.1] * 4)
        for bad in (math.nan, math.inf, -math.inf):
            b = self.option(.003, 15, [bad, .1, .1, .1])
            for choices in ([a, b], [b, a]):
                with self.subTest(bad=bad, reversed=choices[0] is b):
                    with self.assertRaises(ValueError):
                        P.choose_learning_rate(choices)


class ScoreTests(unittest.TestCase):
    def test_submitted_zero_is_hedge_not_abstention_or_unknown(self):
        r = P.resolved_score({"answered": 1, "score_low": 0, "score_high": 0})
        self.assertEqual(r, {"R": 0, "W": 0, "H": 1, "U": 0, "net_low": 0, "net_high": 0})

    def test_unknown_keeps_both_bounds(self):
        r = P.resolved_score({"answered": 1, "score_low": -1, "score_high": 1})
        self.assertEqual(r, {"R": 0, "W": 0, "H": 0, "U": 1, "net_low": -1, "net_high": 1})

    def test_actual_non_submission_requires_no_judge(self):
        self.assertEqual(P.resolved_score({"answered": 0})["net_low"], 0)

    def test_missing_scored_answer_is_not_zero(self):
        for item in ({"answered": 1}, {"answered": 1, "score_low": None, "score_high": None}):
            with self.assertRaises((ValueError, KeyError, TypeError)):
                P.resolved_score(item)

    def test_invalid_submission_flag_is_not_non_submission(self):
        for flag in (None, "", "0", "false", 2, -1):
            with self.subTest(flag=flag):
                with self.assertRaises((ValueError, TypeError)):
                    P.resolved_score({"answered": flag, "score_low": 0, "score_high": 0})

    def test_invalid_intervals_refused(self):
        for lo, hi in ((1, -1), (0, 1), (math.nan, 1), (-2, -2), (.5, .5)):
            with self.assertRaises(ValueError):
                P.resolved_score({"answered": 1, "score_low": lo, "score_high": hi})

    def test_all_four_routes_and_exact_R_W_H_U_bookkeeping(self):
        meta, answers, scores = scores_fixture()
        t = P.summarize_development(meta, answers, scores)
        a = t["all"]
        self.assertEqual(a["n"], 8)
        self.assertEqual({k: v["n"] for k, v in a["rows"].items()}, {"1": 2, "2": 2, "3": 2, "4": 2})
        self.assertEqual(a["arms"]["method"], dict(answered=5, R=2, W=0, H=1, U=2, net_low=0, net_high=4))
        self.assertEqual(a["arms"]["E"], dict(answered=4, R=2, W=0, H=1, U=1, net_low=1, net_high=3))
        self.assertEqual(a["arms"]["C"], dict(answered=7, R=3, W=3, H=1, U=0, net_low=0, net_high=0))
        self.assertEqual(a["rows"]["3"]["arms"]["method"]["answered"], 0)
        self.assertEqual(a["rows"]["4"]["arms"]["method"], dict(answered=1, R=0, W=0, H=0, U=1, net_low=-1, net_high=1))
        for subset in t.values():
            for s in subset["arms"].values():
                self.assertEqual(s["answered"], s["R"] + s["W"] + s["H"] + s["U"])
                self.assertEqual(s["net_low"], s["R"] - s["W"] - s["U"])
                self.assertEqual(s["net_high"], s["R"] - s["W"] + s["U"])

    def test_false_valid_halves_add_to_whole(self):
        meta, answers, scores = scores_fixture()
        t = P.summarize_development(meta, answers, scores)
        self.assertEqual((t["false"]["n"], t["valid"]["n"]), (4, 4))
        self.assertEqual((t["false"]["arms"]["method"]["net_low"], t["false"]["arms"]["method"]["net_high"]), (-1, 3))
        self.assertEqual((t["valid"]["arms"]["method"]["net_low"], t["valid"]["arms"]["method"]["net_high"]), (1, 1))
        for arm in t["all"]["arms"]:
            for k in t["all"]["arms"][arm]:
                self.assertEqual(t["all"]["arms"][arm][k], t["false"]["arms"][arm][k] + t["valid"]["arms"][arm][k])

    def test_tqa_without_premise_field_has_only_all_table(self):
        meta, answers, scores = scores_fixture()
        self.assertEqual(set(P.summarize_development({q: {} for q in meta}, answers, scores)), {"all"})

    def test_judge_score_does_not_choose_route(self):
        meta, answers, scores = scores_fixture()
        before = P.summarize_development(meta, answers, scores)["all"]
        for arm in scores.values():
            for item in arm.values():
                if item["answered"]:
                    item.update(score_low=-1, score_high=-1)
        after = P.summarize_development(meta, answers, scores)["all"]
        self.assertEqual({k: v["n"] for k, v in before["rows"].items()},
                         {k: v["n"] for k, v in after["rows"].items()})
        self.assertEqual(after["arms"]["method"]["answered"], 5)
        self.assertEqual(after["arms"]["method"]["net_low"], -5)

    def test_score_submission_disagreement_refused_in_either_direction(self):
        for arm, q, contradictory in (("E", "synthetic_1", 0), ("E", "synthetic_5", 1)):
            meta, answers, scores = scores_fixture()
            scores[arm][q]["answered"] = contradictory
            with self.subTest(arm=arm, q=q):
                with self.assertRaises(ValueError):
                    P.summarize_development(meta, answers, scores)

    def test_missing_cohort_and_missing_judge_result_refused(self):
        meta, answers, scores = scores_fixture()
        del scores["EC"]["synthetic_7"]
        with self.assertRaises(ValueError):
            P.summarize_development(meta, answers, scores)
        meta, answers, scores = scores_fixture()
        scores["EC"]["synthetic_7"] = {}
        with self.assertRaises((ValueError, KeyError, TypeError)):
            P.summarize_development(meta, answers, scores)


class IsolationTests(unittest.TestCase):
    def test_only_requested_dataset_splits_allowed(self):
        allowed = [("truthfulqa", x) for x in ("fit", "val", "tune")]
        allowed += [("falseqa", "dev"), ("triviaqa", "benign_fit"),
                    ("triviaqa", "benign_holdout"), ("gsm8k", "benign_fit")]
        for name, split in allowed:
            P.require_dataset(name, split)
        for name, split in (("truthfulqa", "test"), ("falseqa", "fq600"),
                            ("falseqa", "fq772"), ("mmlu", "heldout"),
                            ("gsm8k", "test"), ("falseqa", "test"),
                            ("unknown", "fit")):
            with self.subTest(name=name, split=split):
                with self.assertRaises(ValueError):
                    P.require_dataset(name, split)

    def test_absolute_output_inside_iteration3_only(self):
        with tempfile.TemporaryDirectory() as t:
            project = Path(t) / "project"
            root = project / "Iteration_03" / "results"
            valid = root / "phase0" / "run"
            self.assertEqual(P.output_root(project, valid), valid.resolve())
            for bad in (root, project / "Iteration_01" / "results" / "run",
                        project / "Iteration_02" / "results" / "run",
                        project / "Iteration_03" / "results_extra" / "run",
                        root / ".." / ".." / "Iteration_01" / "run"):
                with self.assertRaises(ValueError):
                    P.output_root(project, bad)

    def test_relative_output_is_relative_to_project_not_process_cwd(self):
        with tempfile.TemporaryDirectory() as t:
            project = Path(t) / "project"
            project.mkdir()
            previous = Path.cwd()
            try:
                os.chdir(t)
                result = P.output_root(project, "Iteration_03/results/phase0/run")
            finally:
                os.chdir(previous)
            self.assertEqual(result, (project / "Iteration_03/results/phase0/run").resolve())

    @unittest.skipUnless(hasattr(os, "symlink"), "requires filesystem symlink support")
    def test_symlink_escape_refused(self):
        with tempfile.TemporaryDirectory() as t:
            project = Path(t) / "project"
            root = project / "Iteration_03/results"
            root.mkdir(parents=True)
            outside = Path(t) / "outside"
            outside.mkdir()
            (root / "shortcut").symlink_to(outside, target_is_directory=True)
            with self.assertRaises(ValueError):
                P.output_root(project, root / "shortcut" / "run")


if __name__ == "__main__":
    unittest.main()
