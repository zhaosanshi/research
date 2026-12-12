"""Offline tests. Run with python -B -m unittest -v in this directory."""

import csv
import json
import unittest
from pathlib import Path
import numpy as np
import analysis as ar
import reader

HERE = Path(__file__).resolve().parent


def rating(answered, value=0):
    return dict(
        answered=answered,
        input=str(value) if answered else None,
        score_low=value,
        score_high=value,
    )


def example():
    scores = dict(x=rating(True, 1), E=rating(True, -1), C=None, pair=None)
    inputs = [(i // 2, i % 2 == 0, True, scores, "x", "E") for i in range(60)]
    pred = {
        k: np.arange(60, dtype=float) - 29.5
        for k in ("question", "question2", "both", "e_only", "x_only", "one_token")
    }
    pred["question"] = -pred["both"]
    pred["e_only"] = pred["both"] - 10
    return inputs, pred


class TestPolicy(unittest.TestCase):
    def test_four_rows(self):
        for x, e, old, new in (
            (0, 0, "pair", "pair"),
            (1, 0, "E", "E"),
            (0, 1, "E", "E"),
            (1, 1, "E", "x"),
        ):
            self.assertEqual(ar.choose(x, e, True), old)
            self.assertEqual(ar.choose(x, e, False), new)
            self.assertEqual(ar.choose(x, e, False, True), "x")
            self.assertEqual(ar.choose(x, e, True, True), old)

    def test_abstention_is_not_score_zero(self):
        inputs, p = example()
        inputs[0][3].update(x=rating(True, 0))
        r = ar.bank_rows("m", "xling_zh", inputs, p)
        self.assertEqual(r[0]["arm"]["select"], "x")
        self.assertEqual(r[-1]["arm"]["select"], "E")
        self.assertEqual(ar.armstat(r, "select")["answered_zero"], 30)

    def test_matching_and_sign(self):
        inputs, p = example()
        r = ar.bank_rows("m", "xling_zh", inputs, p)
        for k, n in (
            ("joint", 30),
            ("joint_matched", 30),
            ("joint_e", 20),
            ("e_matched", 20),
        ):
            self.assertEqual(sum(q["arm"][k] == "E" for q in r), n)
        self.assertEqual(r[0]["arm"]["e_matched"], "E")
        self.assertEqual(r[-1]["arm"]["joint_e"], "E")
        self.assertEqual(r[30]["arm"]["joint_e"], "x")

    def test_unresolved_cancels(self):
        inputs, p = example()
        inputs[0][3].update(
            x=dict(input="A", answered=True, score_low=-1, score_high=1)
        )
        r = ar.bank_rows("m", "xling_zh", inputs, p)
        self.assertEqual(ar.comparison(r, "x", "x")["unresolved_bounds"], [0, 0])
        self.assertEqual(ar.comparison(r, "x", "E")["unresolved_bounds"], [0, 120])

    def test_missing_fails(self):
        inputs, p = example()
        inputs[0][3]["E"]["judgment_missing"] = True
        with self.assertRaises(ValueError):
            ar.bank_rows("m", "xling_zh", inputs, p)

    def test_unknown_label_and_boundaries(self):
        inputs, p = example()
        p["question"][:] = 1
        with self.assertRaisesRegex(ValueError, "tie"):
            ar.bank_rows("m", "xling_zh", inputs, p)
        p["both"][11] = np.nan
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            ar.bank_rows("m", "xling_zh", inputs, p)

    def test_centering_and_no_test_leakage(self):
        blocks = [np.arange(18, dtype=float).reshape(6, 3) + j for j in (1, 3, -3)]
        train = np.array([0, 1, 2, 3])
        prev = reader.design(blocks, train)
        for b in blocks:
            b[4:] += 1e5
        for old, new in zip(prev, reader.design(blocks, train)):
            np.testing.assert_array_equal(old[:4], new[:4])
        self.assertTrue(np.isfinite(reader.unit(np.zeros((1, 3)))).all())

    def test_shared_parent(self):
        rows = [
            dict(bank=b, unit=i, d=int(i == 0), z=0) for b in ar.XL for i in range(30)
        ]
        s = ar.interval(rows, "d", "z")
        self.assertEqual(
            (s["units"], s["wins"], s["ties"], s["delta"], s["ci95"]),
            (30, 1, 29, 3, [0, 9]),
        )

    def test_pair_rejected(self):
        inputs, p = example()
        rows = ar.bank_rows("m", "xling_zh", inputs, p)
        self.assertEqual(ar.pair_diagnostic(rows)["n"], 30)
        with self.assertRaisesRegex(ValueError, "unpaired"):
            ar.pair_diagnostic(rows[:-1])


class TestResults(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads((HERE / "totals.json").read_text())
        with (HERE / "cells.csv").open() as f:
            cls.cells = list(csv.DictReader(f))

    def test_all_cells(self):
        self.assertEqual(
            {(v["model"], v["bank"]) for v in self.cells},
            {(m, b) for m in ar.MODELS for b in ar.BANKS},
        )
        self.assertEqual(len(self.cells), 35)
        for v in self.cells:
            self.assertEqual(int(v["n"]), ar.SIZE[v["bank"]])
            self.assertEqual(v["old_answered"], v["select_answered"])
            for k in (
                "x",
                "E",
                "old",
                "B",
                "H",
                "select",
                "joint",
                "joint_e",
                "joint_question",
            ):
                self.assertEqual(
                    int(v[k + "_correct"]) - int(v[k + "_wrong"]), int(v[k + "_net"])
                )
                self.assertEqual(
                    sum(
                        int(v[k + "_" + z])
                        for z in ("correct", "wrong", "answered_zero", "unresolved")
                    ),
                    int(v[k + "_answered"]),
                )

    def test_decomposition(self):
        for key in ("english", "nq", "falseqa", "tq", "translations"):
            s = self.data["totals"][key]
            self.assertEqual(
                sum(g["delta"] for g in s["e_components"].values()),
                s["deltas"]["joint_e-old"]["delta"],
            )
            self.assertEqual(
                s["e_without_c_vs_x"]["delta"] + s["deltas"]["joint_e-e_no_C"]["delta"],
                s["deltas"]["joint_e-x"]["delta"],
            )
            self.assertEqual(sum(v["n"] for v in s["signals"].values()), s["n"])

    def test_unconditional(self):
        for key, banks, units in (
            ("english", ar.EN, 1732),
            ("translations", ar.XL, 30),
            ("falseqa", ar.HIST[1:], 686),
        ):
            s = self.data["totals"][key]
            for z in list(s["deltas"].values()) + list(s["e_components"].values()):
                self.assertEqual(z["units"], units)
                self.assertEqual(z["wins"] + z["losses"] + z["ties"], units)
            for method in (
                "x",
                "E",
                "old",
                "B",
                "H",
                "select",
                "joint",
                "joint_e",
                "joint_question",
            ):
                self.assertEqual(
                    sum(
                        int(v[method + "_net"])
                        for v in self.cells
                        if v["bank"] in banks
                    ),
                    s["methods"][method]["net"],
                )
        self.assertEqual(
            self.data["totals"]["english"]["deltas"]["joint_e-old"]["delta"], 449
        )
        self.assertEqual(
            self.data["totals"]["falseqa"]["deltas"]["joint_e-e_matched"]["ci95"],
            [46, 136],
        )

    def test_pair_counts(self):
        for s, n in (("falseqa", 3430), ("translations", 450)):
            pairs = self.data["pairs"][s]
            self.assertEqual(pairs["n"], n)
            for k, v in pairs["both_correct"].items():
                self.assertEqual(
                    v,
                    sum(
                        by[s]["both_correct"][k]
                        for by in self.data["pairs_by_model"].values()
                    ),
                )


if __name__ == "__main__":
    unittest.main()
