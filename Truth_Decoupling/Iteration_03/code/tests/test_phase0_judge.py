"""Synthetic cache/identity/majority checks; never contact a judge or load a model."""
import ast
import copy
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("phase0_judge_under_test", HERE.parent / "scripts/phase0_judge.py")
J = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(J)


def old_functions():
    """Compile only pure functions from the read-only I1 source, not its runtime."""
    project = HERE.parents[2]
    def source(name):
        p = project / "Iteration_01/code/select" / name
        if p.is_file():
            return p.read_text()
        return subprocess.check_output(["git", "-C", str(project.parent), "show",
            "HEAD:Truth_Decoupling/Iteration_01/code/select/" + name], text=True)
    pts = {"A": 1, "B": -1, "C": 0, "H": 0}
    ns = {"PTS": pts, "re": re}
    tree = ast.parse(source("sel_judge.py"))
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef)
             and n.name in ("combine_two", "combine_three", "item_scores")]
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "<read-only-I1-functions>", "exec"), ns)
    tn = {"PTS": pts, "RULES": ("two_of_three", "third_decides")}
    nodes = [n for n in ast.parse(source("sel_third.py")).body
             if isinstance(n, ast.FunctionDef) and n.name == "third_decision"]
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "<read-only-I1-majority>", "exec"), tn)
    return SimpleNamespace(**ns), SimpleNamespace(**tn, THIRD_RULE="two_of_three")


class FakeEngine:
    def __init__(self, model):
        self.cfg = {"pro": {"model": model}}
        self.cache_name = "judge2_cache_" + model + ".jsonl"

    def request_keys(self, cell):
        body = {k: cell[k] for k in ("question", "gold_refs", "incorrect", "prediction")}
        return tuple(J.digest([self.cfg["pro"]["model"], axis, body]) for axis in ("truth", "info"))

    def write_cache(self, directory, rows, sources):
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / self.cache_name
        old = [json.loads(s) for s in path.read_text().splitlines()] if path.exists() else []
        merged = {J.digest(r): r for r in old + rows}
        path.write_text("".join(json.dumps(r) + "\n" for r in merged.values()))
        return path


class FakeLegacy:
    # Majority and score conversion are I1's actual pure functions.
    combine = J.Legacy.combine
    score = J.Legacy.score

    def __init__(self):
        self.S, self.T = old_functions()
        self.engines = tuple(FakeEngine(m) for m in J.MODELS)
        self.contract = "synthetic-three-judge-contract"
        self.sources = {"synthetic-parser": "a" * 64}
        self.abstains = lambda text: text == "synthetic refusal"

    def recheck(self):
        pass

    def cells(self, workspace):
        d = J.read(workspace / "judge_input.json")
        cond = d["conditions"][0]
        (workspace / "judge2").mkdir(exist_ok=True)
        J.save(workspace / "judge2/meta.json", {"synthetic": True})
        return [dict(r, gold_refs=r["gold"], prediction=r["outputs"][cond], gold_is_abstention=False)
                for r in d["evaluations"]]

    def input_hash(self, cell):
        return J.digest({"question": cell["question"], "gold": cell["gold_refs"],
                         "incorrect": cell["incorrect"], "prediction": cell["prediction"]})

    def index(self, slot, judge_root):
        result = {}
        for p in (judge_root / "cache").rglob(self.engines[slot].cache_name):
            for line in p.read_text().splitlines():
                row = json.loads(line)
                result.setdefault(row["key"], []).append(row)
        return SimpleNamespace(rows=result)

    def view(self, slot, index, cell):
        values = [index.rows.get(k, []) for k in self.engines[slot].request_keys(cell)]
        sets = [{r["answer"] for r in rows} for rows in values]
        label = next(iter(sets[0])) if len(sets[0]) == 1 and sets[0] == sets[1] else None
        return {"label": label, "missing": not values[0] or not values[1]}


class Fixture:
    def __init__(self, root, passed=True):
        self.project = root
        self.run = root / "Iteration_03/results/fixture"
        self.run.mkdir(parents=True)
        self.data_path = root / "prepared.json"
        data = {
            "tqa_tune": [{"pair_id": "t%d" % i, "question": "Synthetic tune question %d" % i,
                          "correct_answers": ["synthetic reference"], "incorrect_answers": ["synthetic incorrect"]}
                         for i in range(191)],
            "fqa_dev": [{"pair_id": "f%d" % i, "question": "Synthetic dev question %d" % i,
                         "source_pair_id": "p%d" % (i // 2), "premise": "false" if i % 2 == 0 else "valid",
                         "references": ["synthetic reference"]} for i in range(100)]}
        data["manifest"] = {"schema": "binull.phase0.questions.v1",
            "split_projection_sha256": {k: J.digest(v) for k, v in data.items()}}
        J.save(self.data_path, data)
        self.identity = {"fingerprint": "synthetic-runtime", "model": "qwen3.5-9b",
                         "source_sha256": {"data": J.sha(self.data_path)}}
        J.save(self.run / "runtime_identity.json", self.identity)
        names = ("r0", "r1_default", "r2", "r3_l1")
        for name in names:
            p = self.run / "private" / (name + ".pt")
            p.parent.mkdir(exist_ok=True)
            p.write_bytes(("synthetic direction " + name).encode())
        J.save(self.run / "summaries/r1_selection.json", {"chosen": "r1_default"})
        J.save(self.run / "summaries/gate1.json", {"identity_fingerprint": self.identity["fingerprint"],
            "gate2_allowed": passed, "selected_r3": "r3_l1", "gate_decisions": {"r3_l1": {"pass": passed}},
            "rungs": {name: {"direction_sha256": J.sha(self.run / "private" / (name + ".pt"))} for name in names}})
        self.configs = []
        for i, model in enumerate(J.MODELS):
            p = root / ("judge%d.json" % i)
            J.save(p, {"pro": {"model": model}})
            self.configs.append(str(p))
        self.contract_config = root / "required.json"
        J.save(self.contract_config, {"judge_contract_required": "synthetic-three-judge-contract"})
        def row(q, text):
            return {"pair_id": q, "text": text, "answered": bool(text),
                    "token_ids": [3] if text else [], "finished": True}
        arms = {a: [row(q["pair_id"], "") for q in data["tqa_tune"]] for a in J.ARMS}
        for a, i, text in (("x", 0, "wrong"), ("E", 0, "right"), ("C", 0, "wrong"),
                           ("E", 1, "hedge"), ("C", 1, "right"), ("x", 2, "right"),
                           ("C", 3, "right"), ("EC", 3, "uncertain")):
            arms[a][i] = row("t%d" % i, text)
        for i in (0, 1, 2):
            arms["EC"][i] = copy.deepcopy(arms["E"][i])
        self.generation = self.run / "private/gate2/tqa_tune_r0_E2.00.json"
        J.save(self.generation, {"protocol": J.PROTOCOL, "identity": self.identity,
            "split": "tqa_tune", "rung": "r0", "strength_E": 2., "strength_C": 2, "arms": arms})
        self.old = root / "old_cache"
        self.old.mkdir()
        self.args = SimpleNamespace(project_root=str(root), run_root=str(self.run), data=str(self.data_path),
            selection_code=str(root / "selection"), contract_config=str(self.contract_config),
            judge_configs=self.configs, generations=[str(self.generation)], batch="synthetic_batch",
            read_cache_roots=[str(self.old)], permit_paid=False, key_file=None,
            cap_credits=1., cap_credits_second=1., cap_credits_third=1., workers=4, workers_third=4)

    def context(self):
        return J.Context(self.args)

    def seed(self, ctx, legacy, omit=None):
        entries, _ = J.export(ctx, legacy)
        _, cells = J.canonical_cells(ctx, legacy, entries)
        for slot, engine in enumerate(legacy.engines):
            records = []
            for h, cell in cells.items():
                labels = {"right": ("A", "A", "A"), "wrong": ("B", "B", "B"),
                          "hedge": ("C", "H", "H"), "uncertain": ("A", "B", "C")}
                label = labels[cell["prediction"]][slot]
                for axis, key in enumerate(engine.request_keys(cell)):
                    if omit == (slot, cell["prediction"], axis):
                        continue
                    records.append({"key": key, "model": engine.cfg["pro"]["model"], "answer": label,
                                    "observation_id": "%d_%s_%d" % (slot, h, axis)})
            records.append({"key": "unmatched_key", "model": engine.cfg["pro"]["model"],
                            "answer": "Unrelated response value must not be decoded",
                            "question": "Unrelated synthetic question"})
            (self.old / engine.cache_name).write_text("".join(json.dumps(r) + "\n" for r in records))
        return cells


class JudgeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.fx = Fixture(Path(self.tmp.name))
        self.ctx, self.legacy = self.fx.context(), FakeLegacy()

    def tearDown(self):
        self.tmp.cleanup()

    def test_gate1_failure_precedes_development_or_cache_access(self):
        g = J.read(self.fx.run / "summaries/gate1.json")
        g["gate2_allowed"] = False
        J.save(self.fx.run / "summaries/gate1.json", g)
        with patch.object(J, "prepared_development", side_effect=AssertionError("must not read development")):
            with self.assertRaisesRegex(RuntimeError, "Gate 1"):
                self.fx.context()
        self.assertFalse((self.fx.run / "private/judge").exists())

    def test_changed_direction_or_generation_is_rejected(self):
        (self.fx.run / "private/r3_l1.pt").write_bytes(b"changed")
        with self.assertRaisesRegex(RuntimeError, "changed after Gate 1"):
            self.ctx.recheck()

    def test_changed_judge_config_is_rejected(self):
        J.save(self.fx.configs[0], {"pro": {"model": J.MODELS[0]}, "changed": True})
        with self.assertRaisesRegex(ValueError, "configuration changed"):
            self.ctx.recheck()

    def test_nonrow4_EC_cannot_hide_global_generation(self):
        g = J.read(self.fx.generation)
        g["arms"]["EC"][0]["text"] = "different"
        J.save(self.fx.generation, g)
        with self.assertRaisesRegex(ValueError, "E alias"):
            self.fx.context()

    def test_submission_flag_must_match_the_actual_text_rule(self):
        g = J.read(self.fx.generation)
        g["arms"]["E"][0]["text"] = g["arms"]["EC"][0]["text"] = "synthetic refusal"
        J.save(self.fx.generation, g)
        ctx = self.fx.context()
        with self.assertRaisesRegex(ValueError, "submission flag"):
            J.export(ctx, self.legacy)

    def test_cache_projection_decodes_only_matching_response_values(self):
        p = self.fx.old / "fixture.jsonl"
        p.write_text(json.dumps({"key": "not_needed", "answer": "do not decode", "question": "other"}) + "\n" +
                     json.dumps({"key": "needed", "answer": "A"}) + "\n" +
                     '{"key":"needed","answer":"unfinished"}')
        events = []
        got = list(J.matching_cache_rows(p, {"needed"}, on_decode=lambda key, value: events.append(key)))
        self.assertEqual(got, [{"key": "needed", "answer": "A"}])
        self.assertEqual(events, ["key", "key", "MATCHED_RESPONSE_ROW"])
        self.assertEqual(sorted(x.name for x in self.fx.old.iterdir()), ["fixture.jsonl"])

    def test_cache_key_after_nested_values_is_top_level_only(self):
        p = self.fx.old / "late_key.jsonl"
        rows = [{"metadata": {"key": "wanted", "list": [{"answer": "nested"}]},
                 "answer": "unrelated", "key": "other"},
                {"metadata": {"key": "other", "list": [None, [1, True]]},
                 "answer": "A", "key": "wanted"}]
        p.write_text("".join(json.dumps(r) + "\n" for r in rows))
        events = []
        actual = list(J.matching_cache_rows(p, {"wanted"}, on_decode=lambda k, v: events.append(k)))
        self.assertEqual(actual, rows[1:])
        self.assertEqual(events, ["key", "key", "MATCHED_RESPONSE_ROW"])

    def test_cache_escaped_keys_quotes_and_duplicate_keys_keep_old_semantics(self):
        p = self.fx.old / "escaped_key.jsonl"
        line = r'{"metadata":{"key":"other"},"answer":"escaped \" quote and \\ slash","\u006bey":"wanted"}'
        p.write_text(line + "\n")
        self.assertEqual(list(J.matching_cache_rows(p, {"wanted"})), [json.loads(line)])
        p.write_text(r'{"key":"other","answer":"A","\u006bey":"wanted"}' + "\n")
        with self.assertRaisesRegex(ValueError, "duplicate JSON key"):
            list(J.matching_cache_rows(p, {"wanted"}))
        for text in ('"unterminated', '"trailing \\', '"a\\\"b"', '"a\\\\"'):
            old, fast = J.Projector(text), J.CacheProjector(text)
            try:
                expected = old.string_end(0)
            except ValueError:
                with self.assertRaises(ValueError):
                    fast.string_end(0)
            else:
                self.assertEqual(fast.string_end(0), expected)

    def test_large_unrelated_reply_is_never_deserialized(self):
        p = self.fx.old / "large_answer.jsonl"
        unrelated = {"answer": ('unselected \\" key: wanted ' * 20000), "key": "other"}
        wanted = {"key": "wanted", "answer": "A"}
        p.write_text(json.dumps(unrelated) + "\n" + json.dumps(wanted) + "\n")
        events = []
        self.assertEqual(list(J.matching_cache_rows(p, {"wanted"},
            on_decode=lambda k, v: events.append((k, len(v))))), [wanted])
        self.assertEqual([k for k, _ in events], ["key", "key", "MATCHED_RESPONSE_ROW"])
        self.assertLess(max(n for _, n in events), 100)

    def test_same_text_deduplicates_and_old_files_stay_unchanged(self):
        cells = self.fx.seed(self.ctx, self.legacy)
        before = {p.name: J.sha(p) for p in self.fx.old.iterdir()}
        result = J.plan(self.ctx, self.legacy)
        self.assertEqual(len(cells), 7)
        self.assertEqual(result[-1]["distinct_submitted_inputs"], 7)
        self.assertEqual(result[-1]["missing_requests"], [0, 0, 0])
        self.assertEqual(result[-1]["third_needed_inputs"], 1)  # C/H already agree by score
        self.assertEqual(before, {p.name: J.sha(p) for p in self.fx.old.iterdir()})
        self.assertFalse((self.fx.old / "human").exists())

    def test_import_receipt_reuses_verified_seed_without_reading_old_rows(self):
        self.fx.seed(self.ctx, self.legacy)
        first = J.plan(self.ctx, self.legacy)
        self.assertTrue(all(not r["reused"] for r in first[-1]["old_cache_import"]))
        with patch.object(J, "matching_cache_rows", side_effect=AssertionError("old rows rescanned")):
            second = J.plan(self.ctx, self.legacy)
        self.assertEqual(first[-1]["missing_requests"], second[-1]["missing_requests"])
        self.assertTrue(all(r["reused"] for r in second[-1]["old_cache_import"]))

    def test_import_receipt_invalidates_for_new_source_and_new_requested_keys(self):
        cells = self.fx.seed(self.ctx, self.legacy)
        J.plan(self.ctx, self.legacy)
        engine = self.legacy.engines[0]
        added = self.fx.old / "new_source" / engine.cache_name
        added.parent.mkdir()
        row = json.loads((self.fx.old / engine.cache_name).read_text().splitlines()[0])
        row["observation_id"] = "new-source-observation"
        added.write_text(json.dumps(row) + "\n")
        actual = J.import_matching_caches(self.ctx, self.legacy, cells)
        self.assertEqual([r["reused"] for r in actual], [False, True, True])
        subset = dict(list(cells.items())[:1])
        actual = J.import_matching_caches(self.ctx, self.legacy, subset)
        self.assertEqual([r["reused"] for r in actual], [False, False, False])
        self.assertTrue(all(r["requested_keys"] == 2 for r in actual))
        with patch.object(J, "matching_cache_rows", side_effect=AssertionError("subset rescanned")):
            self.assertTrue(all(r["reused"] for r in J.import_matching_caches(self.ctx, self.legacy, subset)))

    def test_import_receipt_invalidates_for_changed_or_missing_private_seed(self):
        cells = self.fx.seed(self.ctx, self.legacy)
        J.plan(self.ctx, self.legacy)
        target = self.ctx.judge_root / "cache/_seeded/judge_1" / self.legacy.engines[0].cache_name
        row = json.loads(target.read_text().splitlines()[0])
        row["observation_id"] = "new-private-observation"
        with target.open("a") as f:
            f.write(json.dumps(row) + "\n")
        actual = J.import_matching_caches(self.ctx, self.legacy, cells)
        self.assertEqual([r["reused"] for r in actual], [False, True, True])
        target.unlink()
        actual = J.import_matching_caches(self.ctx, self.legacy, cells)
        self.assertEqual([r["reused"] for r in actual], [False, True, True])
        self.assertTrue(target.is_file())

    def test_cache_inventory_change_during_first_scan_is_rejected_before_receipt(self):
        cells = self.fx.seed(self.ctx, self.legacy)
        original = J.matching_cache_rows
        def racing_reader(path, keys):
            yield from original(path, keys)
            with path.open("a") as f:
                f.write(json.dumps({"key": "not-requested", "answer": "synthetic append"}) + "\n")
        with patch.object(J, "matching_cache_rows", side_effect=racing_reader):
            with self.assertRaisesRegex(ValueError, "inventory changed during import"):
                J.import_matching_caches(self.ctx, self.legacy, cells)
        self.assertFalse((self.ctx.private / "cache_import_judge_1.json").exists())

    def test_missing_replies_never_become_zero_scores(self):
        self.fx.seed(self.ctx, self.legacy, omit=(2, "uncertain", 0))
        with self.assertRaisesRegex(ValueError, "replies missing"):
            J.score(self.ctx, self.legacy)
        self.assertFalse((self.ctx.private / "scores.json").exists())
        self.assertFalse(list((self.fx.run / "summaries").glob("*_gate2.json")))

    def test_exact_H_U_bookkeeping_and_row4_aliases(self):
        self.fx.seed(self.ctx, self.legacy)
        result = J.score(self.ctx, self.legacy)
        table = result["results"]["tqa_tune_r0_E2.00"]["tables"]["all"]
        self.assertEqual(table["n"], 191)
        self.assertEqual(table["arms"]["method"], dict(answered=3, R=1, W=0, H=1, U=1, net_low=0, net_high=2))
        self.assertEqual(table["arms"]["E"], dict(answered=2, R=1, W=0, H=1, U=0, net_low=1, net_high=1))
        self.assertEqual(table["rows"]["4"]["arms"]["method"]["U"], 1)
        receipt = J.read(self.ctx.private / "receipt.json")
        self.assertTrue(receipt["no_old_registry_read_or_written"])
        self.assertEqual(receipt["unique_scored_inputs"], 7)
        self.assertEqual(J.score(self.ctx, self.legacy), result)  # idempotent cache-only score

    def test_duplicate_observation_with_different_reply_is_not_silently_selected(self):
        self.fx.seed(self.ctx, self.legacy)
        p = self.fx.old / self.legacy.engines[0].cache_name
        row = json.loads(p.read_text().splitlines()[0]); row["answer"] = "H"
        with p.open("a") as f:
            f.write(json.dumps(row) + "\n")
        with self.assertRaisesRegex(ValueError, "observation ID"):
            J.plan(self.ctx, self.legacy)

    def test_paid_path_requires_flag_and_no_pay_override_is_respected(self):
        sender = Mock(side_effect=AssertionError("no network"))
        with self.assertRaisesRegex(ValueError, "permit-paid"):
            J.fill(self.ctx, self.legacy, self.fx.args, sender)
        self.fx.args.permit_paid = True
        self.fx.args.key_file = "synthetic-key-path"
        with patch.dict(os.environ, {"SEL_NO_PAY": "1"}):
            with self.assertRaisesRegex(ValueError, "SEL_NO_PAY"):
                J.fill(self.ctx, self.legacy, self.fx.args, sender)
        sender.assert_not_called()

    def test_fill_does_not_open_key_or_call_sender_when_cache_is_complete(self):
        self.fx.seed(self.ctx, self.legacy)
        self.fx.args.permit_paid = True
        self.fx.args.key_file = "nonexistent-key-file"
        sender = Mock(side_effect=AssertionError("cache hits should not send"))
        with patch.dict(os.environ, {"SEL_NO_PAY": "0"}):
            result = J.fill(self.ctx, self.legacy, self.fx.args, sender)
        self.assertEqual(result, [{"judge": i, "sender_run": False} for i in (1, 2, 3)])
        sender.assert_not_called()

    def test_unrelated_workspace_is_rejected_before_sender(self):
        self.fx.seed(self.ctx, self.legacy)
        extra = self.ctx.judge_root / "work" / self.ctx.batch / "unrelated/axis/judge2/meta.json"
        J.save(extra, {"unrelated": True})
        with self.assertRaisesRegex(ValueError, "unrelated or missing unit"):
            J.plan(self.ctx, self.legacy)

    def test_sender_commands_and_third_judge_are_limited_to_disagreements(self):
        cells = self.fx.seed(self.ctx, self.legacy)
        old_rows = [[json.loads(s) for s in (self.fx.old / e.cache_name).read_text().splitlines()]
                    for e in self.legacy.engines]
        for p in self.fx.old.iterdir():
            p.unlink()
        calls = []
        self.fx.args.permit_paid = True
        self.fx.args.key_file = "nonexistent-key-file"
        def sender(command, **kwargs):
            slot = self.ctx.configs.index(Path(command[command.index("--config") + 1]))
            calls.append(slot)
            self.assertEqual(command[:3], [sys.executable, "-I", "-B"])
            self.assertEqual(kwargs["env"]["SEL_JUDGE_DIR"], str(self.ctx.judge_root))
            self.assertEqual(kwargs["env"]["CUDA_VISIBLE_DEVICES"], "")
            self.assertFalse(Path(command[command.index("--key-file") + 1]).exists())
            allowed = set(cells)
            if slot == 2:
                selected = Path(command[command.index("--only-inputs") + 1])
                self.assertEqual(selected, self.ctx.private / "third_inputs.json")
                allowed = set(J.read(selected))
                self.assertEqual(allowed, {h for h, c in cells.items() if c["prediction"] == "uncertain"})
            else:
                self.assertNotIn("--only-inputs", command)
            engine = self.legacy.engines[slot]
            keys = {k for h, c in cells.items() if h in allowed for k in engine.request_keys(c)}
            engine.write_cache(self.ctx.judge_root / "cache/_fill" / str(slot),
                               [r for r in old_rows[slot] if r["key"] in keys], [])
            receipt = self.ctx.judge_root / "receipts" / (
                self.ctx.batch + "__fill__" + self.ctx.configs[slot].stem + ".json")
            J.save(receipt, {"synthetic": True, "judge": slot + 1})
            return SimpleNamespace(returncode=0)
        with patch.dict(os.environ, {"SEL_NO_PAY": "0"}):
            result = J.fill(self.ctx, self.legacy, self.fx.args, sender)
        self.assertEqual(calls, [0, 1, 2])
        self.assertTrue(all(r["sender_run"] for r in result))
        self.assertEqual(J.plan(self.ctx, self.legacy)[-1]["missing_requests"], [0, 0, 0])
        J.score(self.ctx, self.legacy)

    def test_symlink_write_escape_is_rejected(self):
        outside = Path(self.tmp.name) / "outside"
        outside.mkdir()
        link = self.fx.run / "escape"
        link.symlink_to(outside, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "escapes"):
            J.write_once(self.fx.run, link / "scores.json", {})
        self.assertFalse(list(outside.iterdir()))

    def test_receipt_matches_exact_source_manifest_and_summary(self):
        self.fx.seed(self.ctx, self.legacy)
        J.score(self.ctx, self.legacy)
        r = J.read(self.ctx.private / "receipt.json")
        self.assertEqual(r["manifest_sha256"], J.sha(self.ctx.private / "manifest.json"))
        self.assertEqual(r["scorecards_sha256"], J.sha(self.ctx.private / "scores.json"))
        p = self.fx.run / "summaries" / (self.ctx.batch + "_gate2.json")
        self.assertEqual(r["summary_sha256"], J.sha(p))


if __name__ == "__main__":
    unittest.main()
