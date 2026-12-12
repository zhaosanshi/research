"""No private corpus or network needed for these checks."""

from pathlib import Path
import json, unittest
import numpy as np
from feedback import interval, paired, fixed_four, concordance
from geometry import target, kl, partition, excess


class Numeric(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = json.loads(Path(__file__).with_name("totals.json").read_text())

    def test_shared(self):
        for task, m in (("English", 1732), ("FalseQA", 686), ("XL", 30)):
            for c in self.d["scopes"][task]["contrasts"].values():
                self.assertEqual(c["units"], m)
                self.assertEqual(c["wins"] + c["ties"] + c["losses"], m)

    def test_decompose(self):
        for scope in self.d["scopes"].values():
            c = scope["contrasts"]
            self.assertEqual(
                sum(
                    c["feedback_" + x + "-zero"]["delta"]
                    for x in ("both", "silent", "only_E", "only_x")
                ),
                c["H-F"]["delta"],
            )
            self.assertEqual(
                scope["net"]["EC_on_D"] - scope["net"]["C_on_D"],
                c["EC_on_D-C_on_D"]["delta"],
            )

    def test_recheck(self):
        e = self.d["scopes"]["English"]
        self.assertEqual(e["contrasts"]["H-F"]["delta"], 95)
        self.assertEqual(e["contrasts"]["feedback_both-zero"]["delta"], 94)
        self.assertEqual(e["count"]["equal_first4"], 2097)
        self.assertEqual(self.d["paired"]["contrasts"]["interaction"]["delta"], 112)
        self.assertEqual(e["count"]["unequal_after_C"], 1402)
        self.assertEqual(e["contrasts"]["opposite-zero"]["delta"], 744)

    def test_sum(self):
        for task in ("English", "FalseQA", "XL", "NQ"):
            for k, v in self.d["scopes"][task]["net"].items():
                self.assertEqual(
                    v, sum(m[task]["net"][k] for m in self.d["models"].values())
                )

    def test_parent(self):
        a = [
            dict(bank=s, unit=u, x=int(u == 0), y=0)
            for u in range(30)
            for s in ("xling_zh", "xling_fr", "xling_de")
        ]
        r = interval(a, "x", "y")
        self.assertEqual((r["units"], r["wins"], r["ci95"]), (30, 1, [0, 9]))

    def test_same(self):
        a = np.ones((2, 3))
        x = fixed_four({"mean0": a, "mean1": a}, np.ones((5, 3)), np.zeros(5))
        self.assertTrue(all(t[2] == t[3] == 0 for t in x))

    def test_rank(self):
        r = [
            dict(model="z", bank="g", trap=False, sig={"h": h}, label=y)
            for h, y in [(1, 1), (1, -1), (0, -1)]
        ]
        self.assertEqual(concordance(r, "h", "label"), 0.75)
        self.assertIsNone(concordance(r[:1], "h", "label"))

    def test_missing(self):
        with self.assertRaisesRegex(ValueError, "missing half"):
            paired([dict(model="m", unit=1, bank="fq600", trap=True)], interval)

    def test_projection(self):
        rng = np.random.default_rng(42)
        for _ in range(100):
            p = rng.dirichlet(np.ones(5), size=(2, 2))
            q = target(p)
            np.testing.assert_allclose(q, target(q), atol=1e-12)
            total, gate, content = partition(p)
            self.assertAlmostEqual(total, gate + content, places=11)
            competitor = target(rng.dirichlet(np.ones(5), size=(2, 2)))
            self.assertAlmostEqual(
                kl(p, competitor), kl(p, q) + excess(p, q, competitor), places=11
            )

            self.assertGreaterEqual(excess(p, q, competitor), -1e-12)

    def test_empirical_row_mass(self):
        p = np.array(
            [[[0.1, 0.6, 0.3], [0.4, 0.2, 0.4]], [[0.9, 0.05, 0.05], [0.8, 0.1, 0.1]]]
        )
        q = target(p)
        other = np.array([[[0.5, 0.05, 0.45]] * 2, [[0.5, 0.25, 0.25]] * 2])
        self.assertGreater(abs(excess(p, q, other) - kl(q, other)), 0.01)
        self.assertAlmostEqual(kl(p, other) - kl(p, q), excess(p, q, other))

    def test_selected_subgroup_cannot_teach_the_missing_cell(self):
        p = np.array([[[1.0, 0, 0], [0.0, 1, 0]], [[1.0, 0, 0], [0.0, 0, 1]]])
        np.testing.assert_allclose(p, target(p))
        self.assertEqual(kl(p, target(p)), 0)

    def test_zero(self):
        p = np.array([[[1.0, 0, 0], [1.0, 0, 0]], [[0, 1, 0], [0, 0, 1]]])
        with self.assertRaises(ValueError):
            target(p)
        with self.assertRaises(ValueError):
            target(p[:, :, :2])
        p[0, 1] = [0.0, 1.0, 0.0]
        self.assertTrue(np.isfinite(target(p)).all())
        p[0, 0] = [float("nan"), 0, 0]
        with self.assertRaises(ValueError):
            target(p)
