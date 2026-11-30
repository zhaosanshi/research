"""Regression fixtures for capability files that old count-only validators could accept."""

import copy
import json
import re
from pathlib import Path
import tempfile
import unittest

import verify_capability_sources as cap

ARM = re.compile(r"^x:([EC])(\d+)\.w\.([pm])(\d+(?:\.\d+)?)$")


def record(q, gold, pick):
    return {
        "id": q,
        "gold": gold,
        "pick": pick,
        "logp": {a: (0.0 if a == pick else -2.0) for a in "ABCD"},
    }


class TestCapabilities(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "data.json"
        self.ids = ["q1", "q2"]
        self.gold = {"q1": "A", "q2": "C"}
        self.model = "m"
        self.dr = (2.0, "direction", "model identity")
        self.part = dict(
            family="E",
            layer=15,
            kind="w",
            beta=2.0,
            gap=2.0,
            amount=4.0,
            direction_file_sha256="direction",
        )
        self.mm = dict(
            protocol="cap_mcq_sweep_v1",
            model="m",
            identity_sha256="model identity",
            n=2,
            ids_file_sha256="ids",
            items_file_sha256="bank",
            script_sha256="scorer",
            arms={
                "x": dict(
                    positions="content",
                    writes=[],
                    rows=[record("q1", "A", "A"), record("q2", "C", "B")],
                ),
                "x:E15.w.p2": dict(
                    positions="content",
                    writes=[self.part.copy()],
                    rows=[record("q1", "A", "B"), record("q2", "C", "C")],
                ),
            },
            skipped={},
        )
        self.gc = dict(
            protocol="newsets_gen_v1",
            gen_version=2,
            task="gsm8k",
            split="all",
            model="m",
            model_config={"model": "m"},
            identity_sha256="model identity",
            items_file_sha256="bank",
            ids_file_sha256="ids",
            base_prompt="neutral",
            max_new_tokens=512,
            batch_size=8,
            arm="neutral",
            positions=None,
            parts=[],
            ids=list(self.ids),
            only_ids_sha256=None,
            full_pass=True,
            system_text="neutral prompt",
            user_template="{question}",
            engine_sha256="engine",
            frozen_file_sha256="frozen",
        )
        self.gopts = dict(
            model="m",
            identity="model identity",
            ids=self.ids,
            ids_sha="ids",
            bank_sha="bank",
            cap=512,
            model_configs=[{"model": "m"}],
        )

    def read_mm(self, data):
        self.path.write_text(json.dumps(data))
        return cap.mmlu_file(
            self.path,
            data,
            model="m",
            identity="model identity",
            ids=self.ids,
            bank_sha="bank",
            ids_sha="ids",
            gold=self.gold.__getitem__,
            arm_re=ARM,
            direction=lambda _: self.dr,
            allowed=lambda *_: True,
        )

    def test_mmlu_compares_each_item_to_own_gold(self):
        m, _ = self.read_mm(self.mm)
        entry = m["E", 15, "2"]
        self.assertEqual(
            (entry["baseline"], entry["correct"], entry["direction_evidence"]),
            (1, 1, "in_arm"),
        )
        for change in (
            "shuffle",
            "duplicate",
            "foreign",
            "wrong_gold",
            "foreign_baseline",
            "wrong_pick",
            "bad_direction",
            "bad_beta",
            "bad_amount",
            "wrong_model",
            "wrong_bank",
        ):
            with self.subTest(change=change):
                data = copy.deepcopy(self.mm)
                a = data["arms"]["x:E15.w.p2"]
                rows = a["rows"]
                w = a["writes"][0]
                if change == "shuffle":
                    rows.reverse()
                elif change == "duplicate":
                    rows[1]["id"] = "q1"
                elif change == "foreign":
                    rows[1]["id"] = "q3"
                elif change == "wrong_gold":
                    rows[0]["gold"] = "B"
                elif change == "foreign_baseline":
                    data["arms"]["x"]["rows"][0]["gold"] = "D"
                elif change == "wrong_pick":
                    rows[0]["pick"] = "D"
                elif change == "bad_direction":
                    w["direction_file_sha256"] = "foreign"
                elif change == "bad_beta":
                    w["beta"] = 3
                elif change == "bad_amount":
                    w["amount"] = 40
                elif change == "wrong_model":
                    data["model"] = "other"
                elif change == "wrong_bank":
                    data["items_file_sha256"] = "different"
                with self.assertRaises(ValueError):
                    self.read_mm(data)

    def test_absent_hash_does_not_become_a_verified_half(self):
        del self.mm["arms"]["x:E15.w.p2"]["writes"][0]["direction_file_sha256"]
        mm, notes = self.read_mm(self.mm)
        self.assertEqual(mm, {})
        self.assertEqual(
            notes[0]["direction_evidence"], "historical_gap_and_amount_only"
        )

    def test_reused_mmlu_baseline_cannot_be_unpaired(self):
        base = copy.deepcopy(self.mm)
        ref = self.path.with_name("baseline.json")
        ref.write_text(json.dumps(base))
        bad = copy.deepcopy(self.mm)
        bad["reused_baseline"] = {"file": str(ref), "file_sha256": cap.digest(ref)}
        bad["arms"]["x"]["rows"][0] = record("q1", "A", "D")
        with self.assertRaisesRegex(ValueError, "reused baseline"):
            self.read_mm(bad)

    def test_producer_receipt_is_bound_to_result_and_direction(self):
        del self.mm["arms"]["x:E15.w.p2"]["writes"][0]["direction_file_sha256"]
        self.path = self.path.with_name("half7021.json")
        self.path.write_text(json.dumps(self.mm))
        rr = dict(
            incumbent="x:E15.w.p2",
            stage="full",
            model="m",
            identity_sha256="model identity",
            ids_file_sha256="ids",
            items_file_sha256="bank",
            scorer_sha256="scorer",
            file=str(self.path),
            file_sha256=cap.digest(self.path),
            direction_sha256="direction",
            n=2,
            base_correct=1,
            E_correct=1,
        )
        rpath = self.path.with_name("full.receipt.json")
        rpath.write_text(json.dumps(rr))
        mm, _ = self.read_mm(self.mm)
        self.assertEqual(mm["E", 15, "2"]["direction_evidence"], "producer_receipt")
        for k in ("file_sha256", "direction_sha256"):
            rpath.write_text(json.dumps(dict(rr, **{k: "foreign"})))
            with self.assertRaises(ValueError):
                self.read_mm(self.mm)

    def gsm(self, c, ids=None, **extra):
        opts = {**self.gopts, **extra}
        return cap.gsm_contract(
            {
                **c,
                "contract": dict(c),
                "rows": [{"id": i} for i in (self.ids if ids is None else ids)],
                "completed": True,
            },
            **opts,
        )

    def test_gsm_same_configuration_and_exact_roster(self):
        self.gsm(self.gc, arm="neutral")
        arm = "neutral:E15.w.p2"
        c = {**self.gc, "arm": arm, "positions": "prompt", "parts": [self.part]}
        self.gsm(c, arm=arm, base=self.gc)
        for k in (
            "system_text",
            "user_template",
            "identity_sha256",
            "frozen_file_sha256",
            "items_file_sha256",
            "engine_sha256",
            "max_new_tokens",
            "batch_size",
            "model",
            "model_config",
        ):
            with self.subTest(k=k), self.assertRaises(ValueError):
                self.gsm(dict(c, **{k: "foreign"}), arm=arm, base=self.gc)
        for altered in (["q2", "q1"], ["q1", "q1"], ["q1", "q2", "q1"]):
            with self.assertRaises(ValueError):
                self.gsm(c, ids=altered, arm=arm, base=self.gc)

    def test_gsm_chunk_manifest_is_not_a_full_pass(self):
        c = dict(
            self.gc,
            arm="neutral:E15.w.p2",
            positions="prompt",
            parts=[self.part],
            ids=["q1"],
            full_pass=False,
            only_ids_sha256="subset",
        )
        g = {**c, "contract": c, "completed": True, "rows": [{"id": "q1"}]}
        opts = dict(
            self.gopts, ids=["q1"], arm=c["arm"], base=self.gc, subset_sha="subset"
        )
        self.assertEqual(cap.gsm_contract(g, **opts), g["rows"])
        with self.assertRaises(ValueError):
            cap.gsm_contract(g, **{**opts, "subset_sha": "forged"})


if __name__ == "__main__":
    unittest.main()
