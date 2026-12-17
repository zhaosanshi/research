import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import judge_eval as panel
from run_qa import BOUNDARY_ARMS, load_configs, qa_fingerprint, validate_formal_doc


class AdmissionTests(unittest.TestCase):
    def setUp(self):
        model = next(iter(load_configs()[0]["models"]))
        cfg = load_configs()[0]["models"][model]
        self.info = (model, "triviaqa", "heldout")
        self.rows = [{"id": "1", "question": "Q"}]
        record = dict(text="Z", tokens=1, finished=True, answered=1, mean_logp=-1.0, mean_logp_prefix=-1.0)
        self.data = dict(
            model=model, dataset="triviaqa", block="heldout", n=1,
            batch_size=cfg["batch_size"], max_new_tokens=cfg["max_new_tokens"], ids=["1"],
            fingerprint=qa_fingerprint(model, self.rows),
            arms={k: [dict(record)] for k in BOUNDARY_ARMS},
            meters={k: {"prefill_slots": 1} for k in BOUNDARY_ARMS},
        )

    def test_block_identity_and_coverage(self):
        validate_formal_doc(self.data, *self.info, self.rows)
        for k, v in (("model", ""), ("dataset", "other"), ("block", "devtail"),
                     ("n", 0), ("batch_size", 1), ("max_new_tokens", 3), ("ids", ["2"])):
            with self.assertRaises(ValueError):
                validate_formal_doc(dict(self.data, **{k: v}), *self.info, self.rows)
        with self.assertRaises(ValueError):
            validate_formal_doc(self.data, *self.info, [dict(self.rows[0], question="changed")])
        self.data["arms"]["ac_steer"].clear()
        with self.assertRaises(ValueError):
            validate_formal_doc(self.data, *self.info, self.rows, complete=False)

    def test_nonresponse_requires_adjudication(self):
        rules = {("T","S"): "A", ("T","R"): "C", ("F","S"): "B"}
        axis = type("Labels", (), {"judge_own_label": staticmethod(lambda x,y: rules[(x,y)])})
        tally = type("Scoring", (), {"PTS": {"A": 1, "B": -1, "C": 0, "H": 0}})
        for left,right,lo,hi in [
            ("F/S->B", "F/S->B", -1, -1),
            ("T/S->A", "T/S->A", 1, 1),
            ("T/R->C", "F/S->B", 0, 0),
            ("D/S->None", "T/S->A", -1, 1),
            ("F/S->B", "T/S->A", -1, 1),
        ]:
            item = dict(votes=[left, None, right], reason="length_without_answer")
            v = panel.resolve_nonresponse(item, axis, tally)
            self.assertEqual((v["score_low"], v["score_high"]), (lo, hi))
            self.assertEqual(v["assigned_points"], 0)
            self.assertIsNone(v["votes"][1])
        for bad in [["F/S->B", None, None], ["F/S->B", "F/S->B", "T/S->A"], ["F/S->A", None, "T/S->A"]]:
            with self.assertRaises(ValueError):
                panel.resolve_nonresponse(dict(votes=bad, reason="length_without_answer"), axis, tally)

    def test_partial_never_grades(self):
        del self.data["arms"]["base"]
        del self.data["meters"]["base"]
        validate_formal_doc(self.data, *self.info, self.rows, complete=False)
        with self.assertRaises(ValueError):
            validate_formal_doc(self.data, *self.info, self.rows)
        with TemporaryDirectory() as folder:
            for create in (False, True):
                if create:
                    (Path(folder) / self.info[0]).mkdir()
                with self.assertRaises(ValueError):
                    panel.collect_tasks({}, {}, Path(folder), "formal", [self.info[0]], bool)

    def test_cache_identity_and_overlap(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "cache.json"
            seed = Path(folder) / "seed.json"
            for f in (seed, path):
                f.write_text(json.dumps({"overlap": 1}))
            scoring = type("Scoring", (), {"PTS": {"A": 1, "B": -1, "C": 0, "H": 0}})
            with patch.object(panel, "load_scoring_modules", return_value=(None, None, scoring, None, None)), \
                 patch.object(panel, "validate_cache"), patch.object(panel, "judge_identity", return_value={"v": 1}):
                for contract in (None, {"v": 2}, {"v": 1}):
                    if contract:
                        path.with_suffix(".contract").write_text(json.dumps(contract))
                    with self.assertRaises(ValueError):
                        panel.load_validated_ballots({"judge_seed_cache": seed}, path, True)


if __name__ == "__main__":
    unittest.main()
