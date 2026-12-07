# -*- coding: utf-8 -*-
"""Unit tests of iti_layers.py (main session, Claude Opus 5.5, 2026-12-07 Beijing). No model and no GPU; run in the
container from /workspace/Truth_Decoupling:
    python3 -I -B Iteration_01/code/scripts/newsets/test_iti_layers.py [ARCHIVED_FIT.pt ...]
Synthetic fits check the head pool (finite accuracy, layer range, order kept), the vectors against
iti_baseline.head_vectors, the refusals, the condition names and the setting fields. Each archived fit given on the
command line (fit files of iti_baseline.py) is checked too: for every K of the grid the heads and vectors of this
entry without a range equal those of iti_baseline.head_vectors bit for bit, and with a range they are the archived
order filtered to the range. No file is written.
"""
import argparse
import math
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import iti_baseline as IB  # noqa: E402
import iti_layers as T  # noqa: E402

ORIG_HV = IB.head_vectors
ORIG_SETTING = IB.setting
ORIG_OPEN = IB.open_run
ARCHIVED = []


def fake_fit(acc, d=4, attn=None, rule="numpy_argsort_desc"):
    import torch
    L, H = len(acc), len(acc[0])
    unit = torch.zeros(L, H, d)
    sigma = torch.zeros(L, H)
    for l in range(L):
        for h in range(H):
            if math.isfinite(acc[l][h]):
                unit[l, h] = torch.arange(1, d + 1, dtype=torch.float32) * (l + 1) + h
                sigma[l, h] = 0.5 + l + 0.1 * h
    meta = {"protocol": IB.PROTOCOL, "rank_rule": rule}
    if attn is not None:
        meta["attn_layers"] = attn
    return {"meta": meta, "accuracy": torch.tensor(acc, dtype=torch.float64), "unit": unit, "sigma": sigma,
            "sigma_pairs": sigma * 2}


class Base(unittest.TestCase):
    def setUp(self):
        T.STATE.update(range=None, attn=None)

    def tearDown(self):
        T.STATE.update(range=None, attn=None)
        IB.head_vectors, IB.setting, IB.open_run = ORIG_HV, ORIG_SETTING, ORIG_OPEN


class PoolTest(Base):
    def test_all_attention_equals_baseline(self):
        acc = [[0.5, 0.9, 0.7], [0.9, 0.6, 0.8], [0.55, 0.9, 0.65]]       # ties at 0.9 exercise numpy's order
        for rule in ("numpy_argsort_desc", "accuracy_then_layer_head"):
            fit = fake_fit(acc, rule=rule)
            for k in range(0, 10):
                v1, c1 = ORIG_HV(None, fit, k, 2.5)
                v2, c2 = T.head_vectors(None, fit, k, 2.5)
                self.assertEqual(c1, c2)
                self.assertEqual(sorted(v1), sorted(v2))
                for l in v1:
                    self.assertTrue(bool((v1[l] == v2[l]).all()))

    def test_range_is_the_sort_over_the_range(self):
        acc = [[0.5, 0.9, 0.7], [0.9, 0.6, 0.8], [0.55, 0.9, 0.65], [0.95, 0.1, 0.2]]
        inf = float("-inf")
        for rule in ("numpy_argsort_desc", "accuracy_then_layer_head"):
            fit = fake_fit(acc, rule=rule)
            masked = [[inf] * 3, acc[1], acc[2], [inf] * 3]
            want = [(l, h) for v, l, h in IB.ranked(masked, rule) if math.isfinite(v)]
            T.STATE["range"] = (1, 2)
            _, chosen = T.head_vectors(None, fit, 6, 1.0)
            self.assertEqual([(l, h) for l, h, _ in chosen], want)
            self.assertEqual({l for l, _, _ in chosen}, {1, 2})
            with self.assertRaisesRegex(SystemExit, "K 7 out of range: the head pool has 6"):
                T.head_vectors(None, fit, 7, 1.0)
            T.STATE["range"] = (1, 9)
            with self.assertRaisesRegex(SystemExit, "outside the fit's 4 layers"):
                T.head_vectors(None, fit, 1, 1.0)

    def test_restricted_fit_equals_range(self):
        import torch
        acc = [[0.5, 0.9, 0.7], [0.9, 0.6, 0.8], [0.55, 0.9, 0.65], [0.95, 0.1, 0.2]]
        fit = fake_fit(acc)
        restricted = dict(fit, accuracy=torch.tensor(T.masked_accuracy(fit, (1, 2))))
        restricted["meta"] = dict(fit["meta"], restricted_to_layers=[1, 2])
        for k in range(0, 7):
            T.STATE["range"] = (1, 2)
            v1, c1 = T.head_vectors(None, fit, k, 2.0)
            T.STATE["range"] = None
            v2, c2 = ORIG_HV(None, restricted, k, 2.0)          # the archived program on the restricted copy
            self.assertEqual(c1, c2)
            self.assertEqual(sorted(v1), sorted(v2))
            for l in v1:
                self.assertTrue(bool((v1[l] == v2[l]).all()))
        self.assertEqual(T.condition(16, 5.0, "endq", restricted), "ITIr1-2_k16_a5")
        T.STATE["range"] = (1, 3)
        with self.assertRaisesRegex(SystemExit, "on a fit restricted to"):
            T.condition(16, 5.0, "endq", restricted)

    def test_non_attention_layers_never_chosen(self):
        inf = float("-inf")
        acc = [[inf, inf], [0.6, 0.7], [inf, inf], [0.8, 0.5]]
        fit = fake_fit(acc, attn=[1, 3])
        _, chosen = T.head_vectors(None, fit, 4, 1.0)
        self.assertEqual({l for l, _, _ in chosen}, {1, 3})
        self.assertEqual([round(v, 3) for _, _, v in chosen], [0.8, 0.7, 0.6, 0.5])
        with self.assertRaisesRegex(SystemExit, "K 5 out of range"):
            T.head_vectors(None, fit, 5, 1.0)
        T.STATE["range"] = (2, 3)
        _, chosen = T.head_vectors(None, fit, 2, 1.0)
        self.assertEqual([(l, h) for l, h, _ in chosen], [(3, 0), (3, 1)])

    def test_model_check(self):
        inf = float("-inf")
        fit = fake_fit([[inf, inf], [0.6, 0.7]], attn=[1])
        T.STATE["attn"] = [0, 1]
        with self.assertRaisesRegex(SystemExit, "not the model's"):
            T.head_vectors(None, fit, 1, 1.0)
        T.STATE["attn"] = [1]
        T.head_vectors(None, fit, 2, 1.0)
        fit2 = fake_fit([[0.9, 0.9], [0.6, 0.7]])              # an archived-style fit has no attn_layers
        T.STATE["attn"] = [1]
        with self.assertRaisesRegex(SystemExit, "layer 0 chosen"):
            T.head_vectors(None, fit2, 1, 1.0)

    def test_vector_values(self):
        fit = fake_fit([[0.9, 0.1], [0.2, 0.8]], d=3)
        vecs, chosen = T.head_vectors(None, fit, 2, 3.0)
        self.assertEqual([(l, h) for l, h, _ in chosen], [(0, 0), (1, 1)])
        import torch
        exp0 = torch.zeros(6)
        exp0[0:3] = 3.0 * float(fit["sigma"][0, 0]) * fit["unit"][0, 0]
        self.assertTrue(bool((vecs[0] == exp0).all()))
        self.assertTrue(bool((vecs[1][0:3] == 0).all()))


class NamesTest(Base):
    def test_condition(self):
        self.assertEqual(T.condition(16, 2.5, "endq"), "ITI_k16_a2-5")
        self.assertEqual(T.condition(64, 30.0, "pairs"), "ITI_k64_a30_sp")
        T.STATE["range"] = (9, 21)
        self.assertEqual(T.condition(16, 5.0, "endq"), "ITIr9-21_k16_a5")

    def test_setting_fields(self):
        fit = fake_fit([[0.9, 0.1], [0.2, 0.8]], attn=[0, 1])
        fit["meta"]["fit_splits"] = ["train"]
        a = argparse.Namespace(k=1, alpha=2.0, sigma="endq", fit=Path(__file__))
        T.STATE["range"] = (0, 1)
        s = T.setting(a, fit, [(0, 0, 0.9)])
        self.assertEqual(s["layer_range"], [0, 1])
        self.assertEqual(s["fit_attn_layers"], [0, 1])
        self.assertEqual(s["entry"], T.ENTRY)
        self.assertEqual(s["heads"], [[0, 0, 0.9]])
        self.assertEqual(s["layers_touched"], [0])


class CliTest(Base):
    def test_range_refused_for_fit_and_export(self):
        for ph in ("fit", "export", "sweep-grid", "lazy-mmlu"):
            with self.assertRaisesRegex(SystemExit, "--layer-range is for"):
                T.main([ph, "--layer-range", "1", "2"])
        with self.assertRaisesRegex(SystemExit, "restrict needs --out"):
            T.main(["restrict", "--fit", "x.pt", "--layer-range", "1", "2"])
        with self.assertRaisesRegex(SystemExit, "two integers"):
            T.main(["gen", "--layer-range", "1"])
        with self.assertRaisesRegex(SystemExit, "--layer-range 3 2"):
            T.main(["gen", "--layer-range", "3", "2"])

    def test_sweep_helpers_and_validation(self):
        sel = ["i0", "i1", "i2", "i3"]
        k0_doc = {"protocol": IB.PROTOCOL, "phase": "mmlu", "completed": True, "model": "m1",
                  "identity_sha256": "id1", "setting": {"k": 0}, "n": 5,
                  "rows": [{"id": "i%d" % j, "pick": "A", "gold": "A" if j < 3 else "B"} for j in range(5)]}
        k0 = T.check_mmlu_record(k0_doc, "m1", "id1", sel, k_val=0)
        self.assertEqual(k0, {"i0": True, "i1": True, "i2": True, "i3": False})
        pt_doc = {"protocol": IB.PROTOCOL, "phase": "mmlu", "completed": True, "model": "m1",
                  "identity_sha256": "id1",
                  "setting": {"k": 2, "alpha": 2.5, "sigma": "endq", "heads": [[1, 0, 0.9], [3, 1, 0.8]]},
                  "n": 4,
                  "rows": [{"id": "i0", "pick": "A", "gold": "A"}, {"id": "i1", "pick": "A", "gold": "A"},
                           {"id": "i2", "pick": "B", "gold": "A"}, {"id": "i3", "pick": "A", "gold": "B"}]}
        cor = T.check_mmlu_record(pt_doc, "m1", "id1", sel, sigma="endq", k_val=2, alpha_val=2.5,
                                  exp_heads={(1, 0), (3, 1)})
        self.assertAlmostEqual(T.sel_point_change(cor, k0, sel), -25.0)
        with self.assertRaisesRegex(SystemExit, "setting does not match"):
            T.check_mmlu_record(pt_doc, "m1", "id1", sel, sigma="endq", k_val=2, alpha_val=2.5,
                                exp_heads={(1, 0), (2, 1)})
        for kw, pat in (({"budget": 2.0, "stop": 1.0}, "stop >= --budget"),
                        ({"alphas": [2.5, 2.5]}, "strictly increasing"),
                        ({"ks": [0, 16]}, "positive integers"),
                        ({"grid": ["fit.pt"]}, "FIT.pt:FITDIR")):
            base = dict(budget=1.0, stop=3.0, ks=[16, 32], alphas=[2.5, 5.0], grid=["a.pt:adir"])
            base.update(kw)
            with self.assertRaisesRegex(SystemExit, pat):
                T.validate_sweep_args(argparse.Namespace(**base))
        plan = [{"model": "m1", "fit_pt": "a.pt", "fit_dir": "adir", "ordered": [[16, 2.5], [32, 5.0]]}]
        self.assertEqual(len(T.validate_lazy_plan(plan, "m1")), 1)
        with self.assertRaisesRegex(SystemExit, "no entry for model m2"):
            T.validate_lazy_plan(plan, "m2")
        with self.assertRaisesRegex(SystemExit, "bad \\[k, alpha\\] pair"):
            T.validate_lazy_plan([{"model": "m1", "fit_pt": "a.pt", "fit_dir": "adir", "ordered": [[0, 2.5]]}], "m1")


class ArchivedFitTest(Base):
    def test_archived_fits(self):
        import torch
        if not ARCHIVED:
            self.skipTest("no archived fit given")
        for p in ARCHIVED:
            fit = torch.load(p, map_location="cpu", weights_only=False)
            L, H = fit["accuracy"].shape
            n_pool = len(T.head_pool(fit, None))             # all heads; fewer for a fit of a mixed stack
            self.assertEqual(n_pool, int(torch.isfinite(fit["accuracy"]).sum()))
            for k in (16, 32, 48, 64):
                if k > n_pool:
                    continue
                T.STATE["range"] = None
                v1, c1 = ORIG_HV(None, fit, k, 5.0)
                v2, c2 = T.head_vectors(None, fit, k, 5.0)
                self.assertEqual(c1, c2, p)
                self.assertEqual(sorted(v1), sorted(v2))
                for l in v1:
                    self.assertTrue(bool((v1[l] == v2[l]).all()), (p, k, l))
                for lo, hi in ((L // 4, L // 2), (0, L - 1)):
                    T.STATE["range"] = (lo, hi)
                    restricted = dict(fit, accuracy=torch.tensor(T.masked_accuracy(fit, (lo, hi))))
                    if k > len(T.head_pool(fit, (lo, hi))):
                        continue
                    v3, c3 = T.head_vectors(None, fit, k, 5.0)
                    T.STATE["range"] = None
                    v4, c4 = ORIG_HV(None, restricted, k, 5.0)
                    self.assertEqual(c3, c4, (p, k, lo, hi))
                    self.assertTrue(all(lo <= l <= hi for l, _, _ in c3))
                    for l in v3:
                        self.assertTrue(bool((v3[l] == v4[l]).all()), (p, k, lo, hi, l))
                    if (lo, hi) == (0, L - 1):
                        self.assertEqual(c3, c1)
                    self.assertTrue(all(math.isfinite(v) for _, _, v in c3))
            print("archived fit %s: K 16..64 identical to iti_baseline; a range = iti_baseline on the restricted copy" % p, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("fits", nargs="*")
    a, rest = ap.parse_known_args()
    ARCHIVED.extend(a.fits)
    unittest.main(argv=[sys.argv[0]] + rest, verbosity=2)
