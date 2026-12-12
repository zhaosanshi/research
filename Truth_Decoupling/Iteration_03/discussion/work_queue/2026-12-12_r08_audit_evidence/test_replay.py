"""CPU regression tests for the independent R08 replay. No private inputs required."""
import unittest

from replay import interval, matched, route


def action(r, *, domain=True, veto=False, step=3, x=1, e=0, no_x=False, no_e=False):
    probe = domain and r < 0.5
    prev = dict(veto=veto, step=step if probe else 0, old_probe=probe,
                c2=True, old_keep=True, old_veto=False)
    return route(r, domain, prev, x, e, -1, 1, no_x, no_e)


class ReplayTests(unittest.TestCase):
    def test_cutoffs(self):
        self.assertEqual(action(1/26 - 1e-9)["H"], 1)
        self.assertEqual(action(1/26)["H"], 0)
        self.assertEqual(action(.5)["H"], 0)
        self.assertFalse(action(.5)["gray"])
        self.assertEqual(action(None, domain=False)["H"], 1)

    def test_fallback_when_no_original_answer(self):
        self.assertEqual(action(.01, x=0, no_x=True)["H"], -1)
        self.assertEqual(action(.3, veto=True, x=0, no_x=True)["H"], -1)
        self.assertEqual(action(.8, x=0, no_x=True, no_e=True)["H"], 1)
        self.assertEqual(action(.8, x=0, no_x=True, no_e=False)["H"], 0)
        self.assertEqual(action(.8, no_e=True)["H"], 0)

    def test_cannot_treat_missing_r07_probe_as_retention(self):
        old = dict(veto=False, step=2, old_probe=False, old_keep=True, old_veto=False, c2=True)
        with self.assertRaises(ValueError):
            route(.25, True, old, 1, 0, -1, 1, False, False)

    def test_late_veto(self):
        row = action(.2, veto=True)
        self.assertEqual([row[k] for k in ("H2","H4","H8","H16","H")], [0,1,1,1,1])

    def test_quota_match(self):
        rows = [action(.01), action(.09), action(.15, veto=True), action(.7)]
        for r in rows:
            r["off"] = 1
        self.assertEqual(matched(rows, "gray", "F", "rank"), 1)
        self.assertEqual([r["rank"] for r in rows], [1,1,0,0])

    def test_shared_parents_with_ties(self):
        rows = [dict(bank=s, unit=i, a=int(i==0), b=0)
                for s in ("xling_zh","xling_fr","xling_de") for i in range(30)]
        result = interval(rows, "a", "b")
        self.assertEqual((result["units"],result["wins"],result["ties"]), (30,1,29))
        self.assertEqual(result["ci95"][0], 0)

    def test_translation_opposite_signs(self):
        rows = [dict(bank=s, unit=i, a=0, b=0)
                for s in ("xling_zh","xling_fr","xling_de") for i in range(30)]
        rows[0]["a"], rows[30]["a"], rows[60]["a"] = 1, -4, -3
        rows[1]["a"] = -2
        self.assertEqual(interval(rows, "a", "b"),
                         dict(delta=-8, ci95=[-22,0], units=30, wins=0, losses=2, ties=28))


if __name__ == "__main__":
    unittest.main()
