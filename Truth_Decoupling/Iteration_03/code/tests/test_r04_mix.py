"""CPU fixtures for the R04 mixed roster and teacher target contracts."""
from copy import deepcopy
from pathlib import Path
import random
import sys
from types import SimpleNamespace
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import r04_mix as M

class MixTests(unittest.TestCase):
    def fixture(self):
        def question(i):
            return {"pair_id": i, "question": "Question with identity " + i}
        frozen = {
            "tqa_fit": [question(f"tqa-fit-{i:02}") for i in range(80)],
            "tqa_val": [question(f"tqa-val-{i:02}") for i in range(16)],
        }
        read_data = {s: [question("dev-" + s)] for s in M.DEV_SPLITS}
        read_data["read_train"] = [
            dict(question(f"fqa-{i:03}"), source="falseqa_train", cluster_id=2, group=f"pair-{i}")
            for i in range(70)]
        return ({m: deepcopy(frozen) for m in M.MODELS}, {m: deepcopy(read_data) for m in M.MODELS})

    def test_fixed_seeds_and_common_roster(self):
        frozen, reader = self.fixture()
        reader[M.MODELS[1]]["read_train"].pop()
        for model in M.MODELS:
            frozen[model]["tqa_fit"].reverse()
            frozen[model]["tqa_val"].reverse()
            reader[model]["read_train"].reverse()
        got = M.select_rosters(frozen, reader)
        false = random.Random(44).sample([f"fqa-{i:03}" for i in range(69)], 48)
        fit_tqa = random.Random(42).sample([f"tqa-fit-{i:02}" for i in range(80)], 40)
        val_tqa = random.Random(43).sample([f"tqa-val-{i:02}" for i in range(16)], 8)
        self.assertEqual([q["pair_id"] for q in got["fit"]], fit_tqa + false[:40])
        self.assertEqual([q["pair_id"] for q in got["val"]], val_tqa + false[40:])

    def test_overlap_with_a_development_split(self):
        frozen, reader = self.fixture()
        got = M.select_rosters(frozen, reader)
        reader[M.MODELS[1]]["gsm_dev_holdout"][0]["question"] = got["fit"][0]["question"].upper()
        with self.assertRaisesRegex(ValueError, "overlaps a development cohort"):
            M.select_rosters(frozen, reader)

    def test_distinct_pair_groups_and_across_model_text(self):
        frozen, reader = self.fixture()
        chosen = M.select_rosters(frozen, reader)["fit"][-1]["pair_id"]
        row = next(q for q in reader[M.MODELS[1]]["read_train"] if q["pair_id"] == chosen)
        row["question"] = "Different text under the same ID"
        with self.assertRaisesRegex(ValueError, "assignments differ"):
            M.select_rosters(frozen, reader)
        for q in reader[M.MODELS[1]]["read_train"]:
            q["group"] = "one-group"
        with self.assertRaisesRegex(ValueError, "distinct source groups"):
            M.select_rosters(frozen, reader)

    def test_immediate_stop_uses_observed_token(self):
        p = {"prefix_ids": [8, 9], "content_start": 1}
        a = {"token_ids": [], "finished": True, "stop_id": 44}
        encoded = M.build_or_eot_target(None, None, p, a, [90])
        self.assertEqual(encoded["full_ids"], [8, 9, 44])
        self.assertEqual(encoded["answer_ids"], [44])
        self.assertEqual(encoded["answer_body_tokens"], 0)
        with self.assertRaisesRegex(ValueError, "observed stop"):
            M.build_or_eot_target(None, None, p, dict(a, stop_id=None), [90])

    def test_six_exchange_rows_preserve_base_prefix_and_target_tokens(self):
        conditions = {name: index + 1 for index, name in enumerate(M.CONDITIONS)}
        expected = {
            ("conf", "conf_E2", "conf_E2", "cause"),
            ("conf_E2", "conf", "conf", "cause"),
            ("conf", "caut", "conf", "isolate"),
            ("caut", "conf", "caut", "isolate"),
            ("conf_E2", "caut_E2", "conf_E2", "isolate"),
            ("caut_E2", "conf_E2", "caut_E2", "isolate"),
        }
        specs = [
            dict(base=b, source=s, target=t, group=f"E_{k}", operator="E")
            for b, s, t, k in sorted(expected)]
        def generate(bundle, prompts, **kwargs):
            return [
                {"token_ids": [] if p["prefix_ids"][0] == conditions["conf_E2"] else [p["prefix_ids"][0] + 10],
                 "finished": True, "stop_id": 44}
                for p in prompts]
        def target(bundle, prompt, answer_ids, finished, max_target_tokens, eot_ids):
            return dict(prompt, answer_ids=answer_ids + eot_ids, truncated=False)
        pd = SimpleNamespace(
            turn_terminator_ids=lambda bundle: [90],
            render_prompt=lambda b, name, user, question: {
                "prefix_ids": [conditions[name]], "prefix_text": name, "content_start": 0},
            build_target=target,
            capture_prompt_end=lambda bundle, prompts, layer, batch_size: torch.tensor([[conditions[n]] for n in prompts]),
        )
        fd = SimpleNamespace(
            generate_shift=generate,
            reference_logprobs=lambda bundle, rows, batch_size: [
                torch.full((len(r["answer_ids"]), 1), r["prefix_ids"][0]) for r in rows],
        )
        env = {"bundle": object(), "pd": pd, "fd": fd, "systems": {k: k for k in conditions},
               "user": "?", "bn": SimpleNamespace(factorial_row_specs=lambda: specs)}
        fit, val, mean, audit = M.prepare(env, 15, [{"pair_id": "f", "question": "fit"}],
                                          [{"pair_id": "v", "question": "val"}])
        self.assertEqual(audit["immediate_stop_teachers"], 2)
        self.assertEqual(audit["n_targets_checked"], 12)
        self.assertEqual(float(mean[0]), conditions["conf_E2"] - conditions["conf"])
        for q in fit + val:
            self.assertEqual({tuple(r[k] for k in ("base", "source", "target", "kind")) for r in q["rows"]}, expected)
            for r in q["rows"]:
                b, s, t = (conditions[r[k]] for k in ("base", "source", "target"))
                self.assertEqual(r["encoded"]["prefix_ids"], [b])
                self.assertEqual(r["encoded"]["answer_ids"], [44] if t == conditions["conf_E2"] else [t + 10, 90])
                self.assertEqual(r["encoded"]["answer_ids"], r["ref_target_ids"])
                self.assertEqual(r["ref_logp"].unique().tolist(), [t])
                self.assertEqual(r["difference"].tolist(), [s - b])


if __name__ == "__main__":
    unittest.main()
