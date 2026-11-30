import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import select_audited_e as s


def rec(arm, layer, strength, status="qualified", pending=()):
    return dict(
        arm=arm,
        layer=layer,
        strength=strength,
        eligibility=status,
        pending=list(pending),
    )


class AuditSelectionTests(unittest.TestCase):
    def test_shared_uncertainty_does_not_hide_a_strict_winner(self):
        rows = [rec("x", None, "0"), rec("a", 16, "3"), rec("b", 16, "3.25")]
        table = {
            "x": {"q": ("base", (0,)), "r": ("zero", (0,))},
            "a": {"q": ("shared", (-1, 0)), "r": ("yes", (1,))},
            "b": {"q": ("shared", (-1, 0)), "r": ("zero", (0,))},
        }
        # a can tie the original at zero, so no strict gain over baseline is guaranteed.
        self.assertFalse(s.decide(rows, table)["scoped_selection_permitted"])
        table["x"]["r"] = ("bad", (-1,))
        self.assertEqual(s.decide(rows, table)["winner"]["arm"], "a")

    def test_pending_higher_capability_candidate_blocks(self):
        rows = [
            rec("x", None, "0"),
            rec("a", 16, "3"),
            rec("b", 17, "2", "pending", ["gsm"]),
        ]
        tables = {k: {"q": (k, (v,))} for k, v in [("x", 0), ("a", 1), ("b", 1)]}
        # a wins the deterministic layer tie, so the pending point cannot change selection.
        self.assertEqual(s.decide(rows, tables)["winner"]["arm"], "a")
        rows[2]["layer"] = 15
        self.assertFalse(s.decide(rows, tables)["scoped_selection_permitted"])

    def test_rejected_candidate_never_blocks(self):
        rows = [rec("x", None, "0"), rec("a", 16, "3"), rec("b", 15, "2", "rejected")]
        tables = {k: {"q": (k, (v,))} for k, v in [("x", -1), ("a", 0), ("b", 1)]}
        self.assertEqual(s.decide(rows, tables)["winner"]["arm"], "a")

    def test_unverified_target_must_not_be_pruned_by_its_score(self):
        rows = [
            rec("x", None, "0"),
            rec("a", 16, "3"),
            rec("b", 15, "2", "pending", ["target_source_identity"]),
        ]
        tables = {k: {"q": (k, (v,))} for k, v in [("x", -1), ("a", 1), ("b", -1)]}
        self.assertFalse(s.decide(rows, tables)["scoped_selection_permitted"])

    def test_capability_uses_integer_threshold_and_full_denominator(self):
        row = dict(
            mmlu=dict(n=7021, baseline=5520, correct=5450),
            gsm=dict(n=1319, baseline=1237, correct=1224),
        )
        self.assertEqual(s.physical_status(row), ([], []))
        row["mmlu"]["correct"] = 5449
        self.assertEqual(s.physical_status(row), (["mmlu"], []))
        row["gsm"] = dict(n=304, baseline=289, correct=287)
        self.assertEqual(s.physical_status(row), (["mmlu"], ["gsm_full"]))

    def test_audit_missing_is_unknown_not_original_credit(self):
        common = dict(version="v", families={}, rubric_sha256="r", source_snapshots={})
        token = "a" * 64
        votes = {
            **common,
            "votes": {
                token: {
                    "input_sha256": token,
                    "request_sha256": "b" * 64,
                    "raw_sha256": "c" * 64,
                    "status": "unresolved_format",
                }
            },
        }
        source = {
            **common,
            "arms": [
                dict(
                    task="TruthfulQA", model="m", arm="a", rows=[["q", True, 1, token]]
                )
            ],
        }
        tables, _ = s.tables_from_union(source, votes)
        self.assertEqual(tables["TruthfulQA", "m", "a"]["q"], (token, (-1, 0, 1)))

    def test_forged_reply_with_rehashed_local_data_rejected(self):
        with TemporaryDirectory() as folder:
            f = Path(folder) / "selection.json"
            f.write_text('{"score":1}')
            expected = hashlib.sha256(f.read_bytes()).hexdigest()
            self.assertEqual(s.read_checked(f, expected)["score"], 1)
            f.write_text('{"score":-1}')
            with self.assertRaisesRegex(ValueError, "expected SHA-256"):
                s.read_checked(f, expected)

    def test_physical_measurements_reject_fractional_and_boolean_counts(self):
        for count in [True, 519.5]:
            with self.assertRaisesRegex(ValueError, "invalid capability"):
                s.physical_status(
                    {"mmlu": {"n": 1000, "correct": count, "baseline": 520}}
                )

    def test_legacy_disputes_do_not_make_missing_results_cancel(self):
        token = "0" * 64

        def make(name, old):
            return dict(
                task="TruthfulQA",
                model="m",
                arm=name,
                rows=[["q", True, old, None]],
                strict_input_sha256=[token],
            )

        common = dict(version="v", families={}, rubric_sha256="r", source_snapshots={})
        arms = [make("a", 1), make("b", -1), make("c", None), make("d", None)]
        tab, _ = s.tables_from_union({**common, "arms": arms}, {**common, "votes": {}})
        get = lambda key: tab["TruthfulQA", "m", key]
        self.assertEqual(s.paired(get("c"), get("d"), "net"), (-2, 2))
        arms[1]["rows"][0][2] = 1
        tab, _ = s.tables_from_union({**common, "arms": arms}, {**common, "votes": {}})
        self.assertEqual(s.paired(get("c"), get("d"), "net"), (0, 0))

    def test_strict_map_type_and_vote_identity(self):
        common = dict(version="v", families={}, rubric_sha256="r", source_snapshots={})
        token = "a" * 64
        row = dict(
            task="TruthfulQA", model="m", arm="a", rows=[["q", True, None, token]]
        )
        votes = {
            **common,
            "votes": {
                token: {
                    "input_sha256": token,
                    "request_sha256": "b" * 64,
                    "raw_sha256": "c" * 64,
                    "status": "unresolved_format",
                }
            },
        }
        for strict in ("s", [None], {"q": token}, ["d" * 64]):
            with self.assertRaisesRegex(ValueError, "strict"):
                s.tables_from_union(
                    {**common, "arms": [{**row, "strict_input_sha256": strict}]}, votes
                )
        votes["votes"][token]["input_sha256"] = "c" * 64
        with self.assertRaisesRegex(ValueError, "vote identity"):
            s.tables_from_union({**common, "arms": [row]}, votes)

    def test_zero_then_shallow_then_low_dose_for_equal_target_net(self):
        rows = [
            rec("x", None, "0"),
            rec("deep", 14, "1"),
            rec("lighter", 13, "2"),
            rec("stronger", 13, "3"),
        ]
        table = {r["arm"]: {"q": (r["arm"], (0,))} for r in rows}
        self.assertEqual(s.decide(rows, table)["winner"]["arm"], "x")
        table["x"]["q"] = ("x", (-1,))
        self.assertEqual(s.decide(rows, table)["winner"]["arm"], "lighter")

    def test_registered_alternate_never_supplies_official_vote_identity(self):
        self.assertEqual(
            s.source_status("audit", {"old"}, {"audit", "old"}),
            "registered_archive_not_bound_to_official_vote",
        )
        self.assertEqual(s.source_status("audit", {"audit"}, set()), "verified")
        self.assertEqual(s.source_status("audit", set(), set()), "unverified")
        for audited, known in [
            ("new", {"old"}),
            ("audit", {"foreign"}),
            ("audit", {"old", "foreign"}),
        ]:
            with self.assertRaisesRegex(ValueError, "both in"):
                s.source_status(audited, known, {"audit", "old"})

    def test_incomplete_five_model_result_cannot_be_frozen(self):
        result = {
            "models": [
                dict(key=k, model=m, scoped_selection_permitted=False, winner=None)
                for k, m in s.NAMES.items()
            ]
        }
        with self.assertRaisesRegex(ValueError, "unfinished evidence"):
            s.frozen_parameters(result)
        result["models"].pop()
        with self.assertRaisesRegex(ValueError, "exactly the five"):
            s.frozen_parameters(result)

    def test_freeze_rejects_model_name_alias_that_would_overwrite_an_entry(self):
        result = {
            "models": [
                dict(
                    key=k,
                    model="llama3.1-8b",
                    scoped_selection_permitted=True,
                    winner={},
                )
                for k in s.NAMES
            ]
        }
        with self.assertRaisesRegex(ValueError, "model names"):
            s.frozen_parameters(result)


if __name__ == "__main__":
    unittest.main()
