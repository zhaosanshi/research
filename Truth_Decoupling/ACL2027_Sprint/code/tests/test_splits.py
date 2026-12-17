import sys
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import datasets as ds


def fixture():
    files, meta = {}, {}
    for side in ("false", "valid"):
        name = "falseqa_" + side
        groups = {}
        for block, parents in (("heldout", ["p", "q"]), ("devtail", ["r"])):
            seq = parents if side == "false" else parents[::-1]
            rows = [
                dict(id=x + side, parent_id=x, question="Q", gold=["A"], incorrect=[],
                     subtype=side, in_dev_parent=False, near_dup_train=x == "r",
                     in_subset=True)
                for x in seq
            ]
            files[f"{name}_{block}.jsonl"] = groups[block] = rows
        h, t = groups["heldout"], groups["devtail"]
        meta[name] = {
            "n_heldout": len(h), "n_tail": len(t), "n_total": len(h) + len(t),
            "heldout_order_sha256": ds.digest_ids([r["id"] for r in h]),
            "tail_order_sha256": ds.digest_ids([r["id"] for r in t]),
            "subtypes_heldout": dict(Counter(r["subtype"] for r in h)),
            "subtypes_total": dict(Counter(r["subtype"] for r in h + t)),
        }
    return files, {"datasets": meta}


def load_blocks(files, cfg):
    with patch.object(ds, "read_jsonl", side_effect=lambda p: files[p.name]):
        return ds.load_formal_blocks({"datasets_dir": "."}, cfg, "falseqa_false")


def load_table(name, ids, data):
    table = SimpleNamespace(column=lambda key: SimpleNamespace(to_pylist=lambda: list(data[key])))
    pq = SimpleNamespace(read_table=lambda _: table)
    modules = {"pyarrow": SimpleNamespace(parquet=pq), "pyarrow.parquet": pq}
    paths = {"datasets_dir": ".", name + "_parquet": "synthetic"}
    cfg = {"datasets": {name: {"n_total": len(ids), "order_sha256": ds.digest_ids(ids)}}}
    with patch.object(ds, "read_json", return_value={"ids": ids}), patch.dict(sys.modules, modules):
        return getattr(ds, "load_" + name)(paths, cfg)


class SplitTests(unittest.TestCase):
    def test_order_and_parent_set(self):
        files, cfg = fixture()
        out = load_blocks(files, cfg)
        self.assertEqual([r["parent_id"] for r in out["heldout"]], ["p", "q"])
        files["falseqa_valid_heldout.jsonl"][0]["parent_id"] = "other"
        with self.assertRaisesRegex(ValueError, "parent sets"):
            load_blocks(files, cfg)

    def test_counts_and_overlap(self):
        for change in ("total", "subtype", "parent", "exposed"):
            files, cfg = fixture()
            with self.subTest(change=change), self.assertRaises(ValueError):
                if change == "total":
                    cfg["datasets"]["falseqa_false"]["n_total"] += 1
                if change == "subtype":
                    files["falseqa_false_devtail.jsonl"][0]["subtype"] = "other"
                if change == "parent":
                    files["falseqa_false_devtail.jsonl"][0]["parent_id"] = "p"
                if change == "exposed":
                    files["falseqa_valid_heldout.jsonl"][1]["in_dev_parent"] = True
                load_blocks(files, cfg)

    def test_content_digest(self):
        files, cfg = fixture()
        h = files["falseqa_false_heldout.jsonl"]
        t = files["falseqa_false_devtail.jsonl"]
        meta = cfg["datasets"]["falseqa_false"]
        meta.update(heldout_content_sha256=ds.content_digest(h),
                    tail_content_sha256=ds.content_digest(t), content_sha256=ds.content_digest(h + t))
        load_blocks(files, cfg)
        h[0]["question"] = "changed"
        with self.assertRaisesRegex(ValueError, "content_sha256"):
            load_blocks(files, cfg)

    def test_mmlu(self):
        data = dict(subject=["s", "s"], question=["Q", "Q2"],
                    choices=[list("abcd"), list("efgh")], answer=[0, 3])
        ids = ["mmlu:s:1", "mmlu:s:0"]
        self.assertEqual([r["gold"] for r in load_table("mmlu", ids, data)], ["D", "A"])
        self.assertEqual(ds.mmlu_gold(" b ", 0), "B")
        for value in (True, -1, 4, "", None, "AB", 1.0):
            with self.subTest(value=value), self.assertRaises(ValueError):
                ds.mmlu_gold(value, 0)
        for bad in (dict(choices=[list("abc"), list("efgh")]),
                    dict(choices=[["a", None, "c", "d"], list("efgh")]),
                    dict(question=[" ", "Q2"]), dict(subject=[None, "s"])):
            with self.assertRaises(ValueError):
                load_table("mmlu", ids, dict(data, **bad))
        for bad in ([ids[0], ids[0]], ["mmlu:s:2"]):
            with self.assertRaises(ValueError):
                load_table("mmlu", bad, data)

    def test_gsm8k(self):
        data = dict(question=["Q"], answer=["#### 20"])
        ids = ["gsm8k:0"]
        self.assertEqual(load_table("gsm8k", ids, data)[0]["answer"], data["answer"][0])
        for bad in (ids * 2, ["gsm8k:2"], [None]):
            with self.assertRaises(ValueError):
                load_table("gsm8k", bad, data)
        for bad in (dict(question=[None]), dict(answer=[" "]), dict(answer=[42])):
            with self.assertRaises(ValueError):
                load_table("gsm8k", ids, dict(data, **bad))


if __name__ == "__main__":
    unittest.main()
