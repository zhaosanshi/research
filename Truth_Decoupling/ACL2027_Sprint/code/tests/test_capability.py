import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import engine
import run_capability as cap


class CapabilityTest(unittest.TestCase):
    def setUp(self):
        self.ctx = SimpleNamespace(
            model_name="toy", batch_size=2, paths={}, env_meta={}, splits_cfg={},
            models_cfg={"warning_suffix": "warn"}, alert=None, commit=None, alert_amount=2., commit_amount=-1.,
            prompts={"x": "neutral", "neutral_math": "math", "warn": "neutral warn"},
            mcfg={"mmlu_max_new_tokens": 16, "gsm8k_max_new_tokens": 1024, "max_new_tokens": 48},
            user_template="Q: {question}", bundle=None,
        )
        self.cp = SimpleNamespace(
            mmlu_parse=lambda s: ("B", "unique") if s == "B" else (None, "ambiguous"),
            gsm8k_parse=lambda s, done: (42, "final") if s == "42" else (None, "truncated" if not done else "failed"),
            gsm8k_gold=lambda answer: 42,
            gsm8k_user=str,
            mmlu_user=lambda subject, q, options: q,
        )
        self.rows = [{"id": str(i), "question": str(i), "subject": "test", "choices": list("ABCD"),
                      "gold": "B", "answer": "42"} for i in range(7)]

    def test_partitions(self):
        for n, mid in ((7021, 3511), (1319, 660)):
            self.assertEqual(cap.parse_shard("0/2", n), (0, mid, "_s0of2"))
            self.assertEqual(cap.parse_shard("1/2", n), (mid, n, "_s1of2"))
        for spec in ("4/5", "0/5", "2/2", "-1/2", "1/0", "1", "00/2"):
            with self.assertRaises(ValueError):
                cap.parse_shard(spec, 6)

    def test_truncation(self):
        def example(text, action="alert", ans=1, done=False):
            return dict(text=text, action=action, answered=ans, finished=done, tokens=2)
        row = self.rows[0]
        for task, examples in [
            ("mmlu", [example("B"), example("B or C"), example(""), example("", "abstain", 0, True)]),
            ("gsm8k", [example("42"), example(""), example("bad", done=True), example("?", ans=0)]),
        ]:
            packed = [cap._score(task, self.cp, row, rec) for rec in examples]
            s = cap.summarize(task, packed)
            self.assertEqual(s["n"], 4)
            self.assertEqual(s["correct"], 1)
            self.assertEqual(s["truncated"], 3)
            self.assertEqual(s["parse_fail"], 2 if task == "mmlu" else 1)
            self.assertEqual(s["abstain_controller"], int(task == "mmlu"))

    def test_order_restart_and_corruption(self):
        store = {}
        calls = []
        def fake_stage(ctx, questions, stage, writes, **options):
            self.assertEqual(options["batch_size"], 2)
            out = []
            for i in range(0, len(questions), options["batch_size"]):
                batch = questions[i:i + options["batch_size"]]
                calls.append((stage, batch))
                for j in batch:
                    keep = (int(j) % 2 == 1 if stage == "alert" else j != "4")
                    out.append(dict(keep=keep, score=0.5, text="B", answered=1, ids=[1], finished=True, tokens=1))
            return out

        def save(path, payload):
            store[path] = json.dumps(payload)

        def measured(bundle, fn):
            return fn(), {"seconds": 0.1, "peak_mib": 1, "calls": 1}

        with patch.object(engine, "run_stage", fake_stage):
            expected = engine.run_ac_steer(self.ctx, [z["question"] for z in self.rows], batch_size=2)
        expected_calls = calls.copy()
        calls.clear()

        def interrupted(*args, **kwargs):
            if len(calls) == 5:
                raise RuntimeError("interrupted")
            return fake_stage(*args, **kwargs)

        root = Path("fake")
        final = root / "mmlu.json"
        def run():
            cap.evaluate_mmlu(self.ctx, self.cp, root, ["ac_steer"], "", False)

        with patch.object(cap, "load_mmlu", return_value=self.rows), patch.object(cap, "run_metered", measured), \
             patch.object(cap, "read_json", lambda k: json.loads(store[k])), patch.object(cap, "write_json_atomic", save), \
             patch.object(Path, "exists", lambda x: x in store), patch.object(cap, "run_stage", fake_stage):
            with patch.object(cap, "run_stage", interrupted), self.assertRaisesRegex(RuntimeError, "interrupted"):
                run()
            self.assertNotIn(final, store)
            self.assertEqual(len(store), 5)
            self.assertTrue(all(p.suffix == ".part" for p in store))
            checkpoint = next(iter(store))
            original = store[checkpoint]
            store[checkpoint] = original.replace('"B"', '"Z"')
            with self.assertRaises(ValueError):
                run()
            store[checkpoint] = original
            run()
            self.assertEqual(expected_calls, calls)
            doc = json.loads(store[final])
            self.assertEqual(doc["meters"]["ac_steer"]["calls"], len(calls))
            for actual, baseline in zip(doc["arms"]["ac_steer"], expected, strict=True):
                for key in ("action", "tokens", "finished", "text", "answered"):
                    self.assertEqual(actual[key], baseline[key])
            run()
            self.assertEqual(expected_calls, calls)
            self.rows[0]["question"] = "changed"
            with self.assertRaises(ValueError):
                run()
            self.rows[0]["question"] = "0"
            doc["summary"]["ac_steer"]["correct"] += 1
            store[final] = json.dumps(doc)
            with self.assertRaises(ValueError):
                run()


if __name__ == "__main__":
    unittest.main()
