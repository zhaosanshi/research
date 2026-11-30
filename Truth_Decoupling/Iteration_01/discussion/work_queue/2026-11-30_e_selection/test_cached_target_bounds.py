"""Shared-request precedence and tamper regressions for cache-based target bounds."""

from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import json
import unittest

from verify_cached_target_bounds import _check_derived, _observations


class TestAuthenticatedBounds(unittest.TestCase):
    def test_primary_overrides_other_unanimous_reply_but_not_own_conflicts(self):
        primary = {"canonical": {"T"}, "ambiguous": {"T", "F"}}
        others = {
            "canonical": {"F"},
            "ambiguous": {"F"},
            "other": {"S"},
            "disagree": {"S", "R"},
        }
        sealed = {
            "canonical": {"T"},
            "ambiguous": {"T"},
            "other": {"S"},
            "disagree": {"R"},
            "paid": {"F"},
            "unsupported": {"T"},
        }
        observed, bad = _check_derived(
            sealed, set(), primary, {"ambiguous"}, others, set(), {"paid": {"F"}}
        )
        self.assertEqual(observed, {"canonical": "T", "other": "S", "paid": "F"})
        self.assertEqual(bad, {"ambiguous", "disagree", "unsupported"})

    def test_even_rehashed_snapshot_cannot_invent_a_reply(self):
        # The source file and its observation stay T. Replacing both the snapshot answer
        # and its self-declared SHA still cannot make the derived F legitimate.
        with TemporaryDirectory() as d:
            source = Path(d) / "source"
            snapshot = Path(d) / "snapshot"
            absent = Path(d) / "no-conflicts"
            source.write_text('{"key":"k","answer":"T"}\n')
            snapshot.write_text('{"key":"k","answer":"F"}\n')
            manifest = {"sha256": hashlib.sha256(snapshot.read_bytes()).hexdigest()}
            self.assertEqual(
                hashlib.sha256(snapshot.read_bytes()).hexdigest(), manifest["sha256"]
            )
            authority, b1 = _observations(source, absent)
            altered, b2 = _observations(snapshot, absent)
            with self.assertRaisesRegex(ValueError, "authenticated source reply"):
                _check_derived(altered, b2, authority, b1, {}, set(), {})

    def test_supplemental_source_disagreement_cannot_be_settled_by_a_later_call(self):
        valid, bad = _check_derived(
            {"same": {"T"}},
            set(),
            {},
            set(),
            {"same": {"T", "F"}},
            set(),
            {"same": {"T"}},
        )
        self.assertFalse(valid)
        self.assertEqual(bad, {"same"})


if __name__ == "__main__":
    unittest.main()
