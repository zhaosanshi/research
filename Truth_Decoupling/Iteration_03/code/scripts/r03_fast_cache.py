#!/usr/bin/env python3
"""Byte-prefilter wrapper for R03's unchanged canonical cache reader.

For valid UTF-8 JSONL cache objects (LF/CRLF), selected rows and their conflicts
are identical to CacheProjector. A unique canonical key miss is skipped without
JSON-deserializing other values. Candidates, escaped keys/values and ambiguous
key occurrences still use the original top-level projection and selected-row
validation. Like the original reader, an unterminated final line is ignored.

This deliberately does NOT claim the original exception behavior for corruption
in unrelated fields of a skipped canonical-miss line. Auditing every irrelevant
field and skipping its parse are different operations. Call with on_decode to
retain the original projection/callback behavior for a diagnostic pass.

CLI: use exactly r03_judge.py's arguments. The original adapter file/manifest is
unchanged; a separate numeric receipt records this wrapper's own source hash.
"""
from collections import Counter
import json
from pathlib import Path
import re
import sys
import threading
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import phase0_judge as J

_CANONICAL_HASH = re.compile(r'[0-9a-f]{64}\Z')
_MEMBER = re.compile(rb'"(?:k|\\u006[bB])(?:e|\\u0065)(?:y|\\u0079)"[ \t\r\n]*:')
_CANONICAL = re.compile(rb'"key"[ \t\r\n]*:[ \t\r\n]*"([0-9a-f]{64})"')
_STATS = Counter()
_LOCK = threading.Lock()


def stats(reset=False):
    with _LOCK:
        value = dict(_STATS)
        if reset: _STATS.clear()
    return value


def projected_row(raw, keys, on_decode):
    # Translation matches the old text reader's CRLF handling. Valid JSON
    # strings contain escaped, not literal, newlines.
    text = raw.decode('utf-8').replace('\r\n', '\n')
    p = J.CacheProjector(text, on_decode=on_decode)
    members = p.members(); key = p.get(members, 'key')
    if key not in keys: return None
    if on_decode: on_decode('MATCHED_RESPONSE_ROW', text)
    row = json.loads(text)
    J.require(isinstance(row.get('answer'), str), 'matched cached reply is malformed')
    return row


def matching_cache_rows(path, keys, *, on_decode=None):
    """Select by canonical metadata bytes; never decode an unmatched reply."""
    canonical_targets = all(isinstance(k, str) and _CANONICAL_HASH.fullmatch(k) for k in keys)
    wanted = {k.encode('ascii') for k in keys} if canonical_targets else set()
    counters = Counter(files=1)
    began = time.monotonic()
    try:
        with Path(path).open('rb') as handle:
            for raw in handle:
                counters['bytes_read'] += len(raw)
                if not raw.endswith(b'\n'):
                    counters['partial_tail_ignored'] += 1
                    break
                if not raw.strip(): continue
                counters['complete_nonblank_lines'] += 1
                skip = False
                if canonical_targets and on_decode is None:
                    member = _MEMBER.search(raw)
                    # Two occurrences may be a nested key, a duplicate top-level
                    # key or an escaped lookalike: project rather than guessing.
                    if member is not None and _MEMBER.search(raw, member.end()) is None:
                        canonical = _CANONICAL.match(raw, member.start())
                        if canonical is not None and canonical.group(1) not in wanted:
                            skip = True
                if skip:
                    counters['canonical_misses_skipped'] += 1
                    continue
                counters['projected_lines'] += 1
                row = projected_row(raw, keys, on_decode)
                if row is not None:
                    counters['selected_rows'] += 1
                    yield row
    finally:
        counters['elapsed_microseconds'] += int((time.monotonic() - began) * 1e6)
        with _LOCK: _STATS.update(counters)


def main(argv=None):
    import r03_judge as R
    argv = list(sys.argv[1:] if argv is None else argv)
    args = R.parser().parse_args(argv)
    project = Path(args.project_root).resolve()
    request = R.resolve(project, args.manifest)
    root = R.output_root(project, request.parent)
    original = J.matching_cache_rows
    stats(reset=True)
    J.matching_cache_rows = matching_cache_rows
    code = None
    try:
        code = R.main(argv)
        return code
    finally:
        J.matching_cache_rows = original
        receipt = {'schema': 'iteration03.r03.cache_reader_execution.v1', 'reader': 'byte_metadata_prefilter',
            'wrapper_sha256': R.sha(__file__), 'original_adapter_sha256': R.sha(R.__file__),
            'original_projector_sha256': R.sha(J.__file__), 'action': args.action, 'exit_code': code,
            'valid_jsonl_selected_row_equivalence': True,
            'unrelated_malformed_miss_fields_are_not_fully_validated': True,
            'unmatched_reply_values_deserialized': 0, 'counts': stats()}
        destination = R.inside(root, root / 'private/cache_reader_audits' / ('%d.json' % time.time_ns()))
        R.save(destination, receipt)
        print(json.dumps({'cache_reader': receipt['reader'], 'wrapper_sha256': receipt['wrapper_sha256'],
                          'counts': receipt['counts']}, sort_keys=True), flush=True)


if __name__ == '__main__':
    raise SystemExit(main())
