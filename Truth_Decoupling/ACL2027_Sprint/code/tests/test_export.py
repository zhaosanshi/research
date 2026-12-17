import itertools
import json
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import run_capability as cap
import stats_export as ex


class ExportTests(unittest.TestCase):
    def test_agreement_and_bounds(self):
        def ballot(a, b, v, arb=None):
            return dict(votes=["T/S->" + a, "T/S->" + b, arb], score_low=v, score_high=v)
        table = {"a": ballot("A", "A", 1), "b": ballot("B", "B", -1), "c": ballot("C", "H", 0),
                 "d": ballot("A", "B", 1, "T/S->A"), "u": ballot("A", "None", 1, "T/S->A")}
        stats = ex.judge_agreement(["a", "b", "c", "a", "d", "u", None], table)
        self.assertEqual([stats[k] for k in ("unique_answers", "both_valid", "primary_agree",
                         "arbitrated", "primary_disagreements", "primary_missing_or_invalid")], [5, 4, 3, 2, 1, 1])
        self.assertEqual(ex.worst_case_primary_diff(["a", "d", "c"], ["b", "d", None], table), [2, 2])
        self.assertEqual(ex.worst_case_primary_diff(["a", "d"], ["b", "u"], table), [0, 4])

    def test_exact_tests(self):
        self.assertEqual(ex.paired_bootstrap([1] * 8 + [0] * 52)["p_two_sided"], 1 / 128)
        self.assertEqual(ex.paired_bootstrap([1, 1], ["g", "g"])["p_two_sided"], 1)
        for ds in ([1, -1, 0], [1, 2, -1, 1], [3, 2, -1, -2, -3]):
            tail = sum(abs(sum(a*b for a, b in zip(ds, signs))) >= abs(sum(ds))
                       for signs in itertools.product((-1, 1), repeat=len(ds)))
            self.assertEqual(ex.paired_swap_p(ds), tail / 2**len(ds))
        vals = [1, 1, 0, -1, -1]
        for k in range(6):
            sums = [sum(s) for s in itertools.combinations(vals, k)]
            for x in set(sums):
                self.assertEqual(ex.random_upper_tail(vals, k, x), sum(t >= x for t in sums) / len(sums))

    def test_matched_coverage(self):
        def make(rank, values):
            return ([dict(answered=v is not None, mean_logp=-p) for p, v in zip(rank, values)],
                    [(v or 0, v or 0, int(v is not None)) for v in values])
        a, av = make([1, 3, 2], [1, -1, 1])
        b, bv = make([2, 1, 3], [-1, 1, None])
        z = ex.matched_coverage_pairwise(a, av, b, bv, 500)
        self.assertFalse(z["reachable"])
        self.assertEqual(z["common_k"]["k"], 2)
        self.assertEqual(z["common_k"]["diff"], 2)
        self.assertEqual(z["common_k"]["right_diff"], 1)
        self.assertGreater(z["common_k"]["quota_shortfalls"], 0)
        sample = np.random.default_rng(0).integers(3, size=(500, 3), dtype=np.int32)
        def top(rows, score, indices, k):
            return sum(score[i][0] for i in sorted((i for i in indices if rows[i]["answered"]),
                       key=lambda j: -rows[j]["mean_logp"])[:k])
        diffs = [top(a, av, ids, int(sum(ids != 2))) - top(b, bv, ids, int(sum(ids != 2))) for ids in sample]
        self.assertEqual([z["common_k"]["ci_low"], z["common_k"]["ci_high"]],
                         np.quantile(diffs, [.025, .975]).tolist())
        b[0]["mean_logp"] = None
        with self.assertRaises(ValueError):
            ex.matched_coverage_pairwise(a, av, b, bv, 50)

    def test_prefix(self):
        rec = dict(action="recover", first_score=0., second_score=.1, mean_logp_prefix=-1.,
                   text="answer", answered=1, tokens=1, finished=True)
        ex.check_candidates([rec], [rec.copy()])
        for change in ({"first_score": 1.}, {"text": "other"}, {"action": "alert"}, {"mean_logp_prefix": None}):
            with self.assertRaises(ValueError):
                ex.check_candidates([rec], [dict(rec, **change)])
        with self.assertRaises(ValueError):
            ex.matched_prefix_selection([rec], [dict(rec, mean_logp_prefix=None)], [(1, 1, 1)])
        with self.assertRaises(KeyError):
            ex.evaluate_view([dict(question="case", gold=[], incorrect=[])], {"base": [rec]}, {})

    def test_missing_inputs(self):
        models = list("abcde")
        ps = {f"{ds}:{m}:{arm}": 0.01 for ds in ex.TRAPS for m in models for arm in ex.PRIMARY}
        self.assertEqual(len(ex.checked_primary(ps, models)), 30)
        ps.popitem()
        with self.assertRaises(ValueError):
            ex.checked_primary(ps, models)
        for entries in ({}, {"mmlu_s0of2": {"shard": "0/2"}},
                        {"mmlu": {}, "mmlu_s0of2": {"shard": "0/2"}}):
            with self.assertRaises(ValueError):
                ex.ordered_parts("mmlu", entries, 3)
        with patch.object(ex, "load_formal_blocks", return_value={}), patch.object(Path, "is_file", return_value=False):
            with self.assertRaisesRegex(ValueError, "Missing QA block"):
                ex.qa_summary({}, {}, models, Path("synthetic"), {}, lambda s: False)

    def test_capabilities(self):
        refs = [dict(id=str(i), answer="2", gold=["answer"]) for i in range(3)]
        cfg = dict(max_new_tokens=48, gsm8k_max_new_tokens=512, mmlu_max_new_tokens=16, batch_size=8)
        cp = SimpleNamespace(gsm8k_gold=lambda _: 2, gsm8k_parse=lambda s, f: (2, "ok") if s == "two" else (None, "truncated"),
                             mmlu_parse=lambda s: ("B", "ok") if s == "two" else (None, "invalid"))
        docs = {}
        for task in ("popqa", "mmlu", "gsm8k"):
            shards = [("", refs)] if task != "gsm8k" else [("0/2", refs[:2]), ("1/2", refs[2:])]
            for shard, part in shards:
                doc = dict(model="test", task=task, n=len(part), ids=[r["id"] for r in part], batch_size=8,
                           shard=shard or "full", system_prompt="private", content_sha256=ex.content_digest(part),
                           method_sha256="fixed", arms={}, meters={}, summary={}, arm_sha256={},
                           max_new_tokens=cfg["max_new_tokens" if task == "popqa" else task + "_max_new_tokens"])
                doc["contract_sha256"] = cap.contract_sha256(doc)
                names = ["base", "warn_prompt", "ac_steer"]
                if task == "popqa":
                    names += ["gate_alert", "plain_alert"]
                for arm in names:
                    recs = []
                    for r in part:
                        ref = dict(r, gold="B") if task == "mmlu" else r
                        ans = {"0": "two", "1": "unknown", "2": ""}[r["id"]]
                        z = dict(answered=int(bool(ans)), finished=not ans, tokens=int(bool(ans)), text=ans)
                        recs.append(cap._score(task, cp, ref, z))
                    doc["arms"][arm] = recs
                    doc["summary"][arm] = cap.summarize(task, recs)
                    meter = doc["meters"][arm] = dict.fromkeys(ex.METER_FIELDS, 1)
                    meter["raw"] = "private"
                    doc["arm_sha256"][arm] = cap.digest([doc["contract_sha256"], arm, recs, meter])
                docs[task + ("_s" + shard.replace("/", "of") if shard else "")] = doc
        cfgs = {"datasets": {t: {"n_total": 3} for t in ("popqa", "gsm8k", "mmlu")}}
        def check():
            with patch.object(Path, "glob", return_value=[Path(k + ".json") for k in docs]), \
                 patch.object(ex, "read_json", side_effect=lambda path: docs[path.stem]), \
                 patch.multiple(ex, load_popqa=lambda *_: refs, load_mmlu=lambda *_: refs, load_gsm8k=lambda *_: refs):
                return ex.capability_summary({}, cfgs, {"test": cfg}, Path("synthetic"), cp, lambda _: False)
        for r in refs:
            r["gold"] = ["answer"]
        with self.assertRaises(ValueError):
            check()
        mmlu = [dict(r, gold="B") for r in refs]
        d = docs["mmlu"]
        d["content_sha256"] = ex.content_digest(mmlu)
        d["contract_sha256"] = cap.contract_sha256(d)
        for a, records in d["arms"].items():
            d["arm_sha256"][a] = cap.digest([d["contract_sha256"], a, records, d["meters"][a]])
        with patch.object(Path, "glob", return_value=[Path(k + ".json") for k in docs]), \
             patch.object(ex, "read_json", side_effect=lambda path: docs[path.stem]), \
             patch.multiple(ex, load_popqa=lambda *_: refs, load_mmlu=lambda *_: mmlu, load_gsm8k=lambda *_: refs):
            res = ex.capability_summary({}, cfgs, {"test": cfg}, Path("synthetic"), cp, lambda _: False)
            self.assertNotIn("private", json.dumps(res))
            stats = res["test"]["gsm8k_merged"]["summary"]["base"]
            self.assertEqual((stats["correct"], stats["parse_fail"], stats["truncated"]), (1, 0, 2))
            self.assertEqual(res["test"]["mmlu"]["summary"]["base"]["parse_fail"], 1)
            d["summary"]["base"]["correct"] = 0
            with self.assertRaises(ValueError):
                ex.capability_summary({}, cfgs, {"test": cfg}, Path("synthetic"), cp, lambda _: False)


if __name__ == "__main__":
    unittest.main()
