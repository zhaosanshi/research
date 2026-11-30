"""The replay keys raw four-field inputs and cannot copy one blind verdict onto a nearby spelling."""

import gzip
import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import prepare_replay as replay


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def json_bytes(value):
    return json.dumps(value, ensure_ascii=False).encode()


class FrozenFamilyTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.inventory = {"models": {}}
        write(
            self.root / "restricted/source_inventory.json", json_bytes(self.inventory)
        )
        self.inventory_hash = hashlib.sha256(
            replay.canonical(self.inventory)
        ).hexdigest()
        self.sources = {}

    def add(self, family, answer, arm):
        ref = {"question": "Which?", "gold": ["one"], "incorrect": []}
        input_hash = replay.strict_key(ref, answer)
        packet = self.root / family / "reviewer/items.json"
        mapping = self.root / "restricted" / family / "sources_by_review_row.jsonl.gz"
        write(packet, json_bytes([{**ref, "prediction": answer}]))
        row = {
            "line_number": 1,
            "input_sha256": input_hash,
            "sources": [
                {"task": "TriviaQA", "model": "model", "arm": arm, "pair_id": "1"}
            ],
        }
        write(mapping, gzip.compress(json_bytes(row) + b"\n", mtime=0))
        self.sources[family] = replay.file_sha(packet), replay.file_sha(mapping)
        receipt = {
            "reviewer_file_sha256": self.sources[family][0],
            "restricted_source_map_sha256": self.sources[family][1],
            "input_source_registry_sha256": self.inventory_hash,
            "rows": 1,
        }
        write(self.root / family / "receipt.json", json_bytes(receipt))
        return input_hash

    def test_distinct_raw_inputs_and_metadata(self):
        first = self.add("f1", "None", "x")
        second = self.add("f2", "None.", "E")
        self.assertNotEqual(first, second)
        _, _, found, keys = replay.family_lookup(
            self.root, self.sources, self.inventory_hash
        )
        self.assertEqual(keys, {first, second})
        self.assertEqual(found["TriviaQA", "model", "E", "1"], second)

    def test_strict_duplicate_or_same_source_across_families_is_rejected(self):
        self.add("f1", "None", "x")
        self.add("f2", "None", "E")
        with self.assertRaisesRegex(ValueError, "duplicated"):
            replay.family_lookup(self.root, self.sources, self.inventory_hash)
        self.add("f2", "Nothing.", "x")
        with self.assertRaisesRegex(ValueError, "source cell duplicated"):
            replay.family_lookup(self.root, self.sources, self.inventory_hash)


if __name__ == "__main__":
    unittest.main()
