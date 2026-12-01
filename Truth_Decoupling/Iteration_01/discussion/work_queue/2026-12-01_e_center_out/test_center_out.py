#!/usr/bin/env python3
"""Unit tests for center_out.py. Run: python3 -m unittest test_center_out -v"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from center_out import COARSE, Cell, allowed, center, fmt, walk  # noqa: E402

PASS = {"mmlu_screen": "pass", "gsm_screen": "pass", "ordinary": "pass"}


def full_layer(layer, nets, fail_from=None):
    """One layer with every coarse strength measured. nets: list of 8 net scores
    (None = cell fails a gate). fail_from: strengths >= this fail mmlu."""
    out = []
    for s, n in zip(COARSE, nets):
        if n is None or (fail_from is not None and s >= fail_from):
            out.append(Cell(layer, s, {"mmlu_screen": "fail"}, None))
        else:
            out.append(Cell(layer, s, dict(PASS), (n, n)))
    return out


def grid(num_layers, per_layer_best, default=-50):
    """Every allowed layer fully measured; layer best net at strength 1."""
    cells = []
    for l in range(num_layers):
        if not allowed(l, num_layers):
            continue
        b = per_layer_best.get(l, default)
        cells += full_layer(l, [b - 5, b, b - 3, b - 4, b - 6, b - 7, b - 8, b - 9])
    return cells


class Geometry(unittest.TestCase):
    def test_center_and_limits(self):
        self.assertEqual(center(32), 15)        # (15+1)/32 = 0.5
        self.assertEqual(center(64), 31)
        self.assertEqual(center(48), 23)
        self.assertEqual(center(62), 30)
        self.assertFalse(allowed(8, 32))        # 9/32 = 0.28
        self.assertTrue(allowed(9, 32))
        self.assertTrue(allowed(24, 32))        # 25/32 = 0.78
        self.assertFalse(allowed(25, 32))

    def test_coarse_grid_stops_at_4(self):
        self.assertEqual([fmt(s) for s in COARSE], ["0.5", "1", "1.5", "2", "2.5", "3", "3.5", "4"])


class Walk(unittest.TestCase):
    def test_peak_at_center_stops_after_patience(self):
        r = walk(32, grid(32, {15: 40}), patience=3)
        self.assertEqual(r["status"], "done")
        self.assertEqual(r["top3"][0]["layer"], 15)
        self.assertEqual(r["top3"][0]["strength"], "1")
        visited = sorted(int(k) for k in r["visited"])
        self.assertEqual(visited, [12, 13, 14, 15, 16, 17, 18])   # 3 each side, then stop

    def test_better_layer_resets_streak(self):
        # 15 best so far, 17 is worse, 18 beats -> right side continues 3 more after 18
        r = walk(32, grid(32, {15: 40, 16: 10, 17: 10, 18: 60}), patience=3)
        self.assertEqual(r["top3"][0]["layer"], 18)
        visited = sorted(int(k) for k in r["visited"])
        self.assertIn(21, visited)
        self.assertNotIn(22, visited)

    def test_patience_two_misses_far_peak_patience_three_finds_it(self):
        layers = {15: 40, 16: 10, 17: 10, 18: 70}
        r2 = walk(32, grid(32, layers), patience=2)
        r3 = walk(32, grid(32, layers), patience=3)
        self.assertEqual(r2["top3"][0]["layer"], 15)            # right side stopped after 16, 17
        self.assertEqual(r3["top3"][0]["layer"], 18)

    def test_tie_prefers_shallower_layer(self):
        r = walk(32, grid(32, {15: 40, 13: 40, 17: 40}), patience=3)
        self.assertEqual(r["top3"][0]["layer"], 13)

    def test_tie_within_layer_prefers_lighter_strength(self):
        cells = grid(32, {})
        cells = [c for c in cells if c.layer != 15]
        cells += full_layer(15, [10, 30, 30, 5, 5, 5, 5, 5])
        r = walk(32, cells, patience=3)
        self.assertEqual(r["visited"]["15"]["best_strength"], "1")

    def test_outer_limit_stops_side(self):
        r = walk(32, grid(32, {9: 99}), patience=10)
        self.assertEqual(r["top3"][0]["layer"], 9)
        events = [t for t in r["trace"] if t.get("event") == "outer_limit"]
        self.assertTrue(any(t["layer"] == 8 for t in events))

    def test_failed_cells_never_qualify(self):
        cells = [c for c in grid(32, {15: 40}) if c.layer != 16]
        cells += full_layer(16, [90] * 8, fail_from=COARSE[0])   # every cell fails mmlu
        r = walk(32, cells, patience=3)
        self.assertEqual(r["top3"][0]["layer"], 15)

    def test_missing_cells_block_and_list_needs(self):
        cells = [c for c in grid(32, {15: 40}) if c.layer != 14]
        r = walk(32, cells, patience=3)
        self.assertEqual(r["status"], "blocked")
        self.assertTrue(all(n["layer"] == 14 for n in r["need"]))
        self.assertEqual(r["need"][0]["missing"], ["mmlu_screen", "target", "ordinary", "gsm_screen"])

    def test_dominated_open_cells_are_not_requested(self):
        # layer 14: one qualified cell at 50 (beats 40); another open cell whose
        # target upper bound 45 cannot change the verdict -> nothing needed
        cells = [c for c in grid(32, {15: 40}) if c.layer != 14]
        cells += full_layer(14, [50, None, None, None, None, None, None, None])
        cells = [c for c in cells if not (c.layer == 14 and c.strength == COARSE[1])]
        cells.append(Cell(14, COARSE[1], {"mmlu_screen": "pass"}, (40, 45)))
        r = walk(32, cells, patience=3)
        self.assertEqual(r["status"], "done")
        self.assertEqual(r["top3"][0]["layer"], 14)

    def test_uncertain_bounds_block_only_when_they_matter(self):
        cells = [c for c in grid(32, {15: 40}) if c.layer != 14]
        cells += full_layer(14, [None] * 8)
        cells = [c for c in cells if not (c.layer == 14 and c.strength == COARSE[0])]
        cells.append(Cell(14, COARSE[0], dict(PASS), (35, 45)))   # straddles 40
        r = walk(32, cells, patience=3)
        self.assertEqual(r["status"], "blocked")
        self.assertEqual([(n["layer"], n["strength"]) for n in r["need"]], [(14, "0.5")])

    def test_fine_tune_plan_and_cap(self):
        cells = [c for c in grid(32, {15: 40}) if c.layer != 15]
        cells += full_layer(15, [1, 2, 3, 4, 5, 6, 7, 80])       # best at 4.0
        r = walk(32, cells, patience=3)
        top = r["top3"][0]
        self.assertEqual((top["layer"], top["strength"]), (15, "4"))
        plan15 = [p["strength"] for p in r["fine_tune_plan"] if p["layer"] == 15]
        self.assertEqual(plan15, ["3.75"])                         # 4.25 is beyond the cap
        self.assertEqual(r["best_at_strength_cap"], [15])


if __name__ == "__main__":
    unittest.main()
