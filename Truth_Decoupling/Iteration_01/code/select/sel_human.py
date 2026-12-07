"""sel_human -- main session (Claude Fable 5.2), 2026-12-04 Beijing. Human verdicts for answers the judges did not decide.

Rule file section 7.3: every submitted answer gets the judge's two questions. On the first one the judge may reply
"cannot determine" (letter D), and a reply can be unusable (e.g. blocked by the endpoint). Such an item has no label:
sel_judge.py scores it -1..+1 (score_low -1, score_high +1). A person then decides it. This file keeps those decisions
and nothing else; sel_judge.py reads them (Run.setup).
One judge (sel_judge.py without --second-config): a decision is used ONLY for an item for which the judge itself gave
no label; a label of the judge is never replaced.
Two judges (2026-12-04, SPEC4; sel_judge.py --second-config): every answer is judged by gpt-6.2-sol and by
claude-opus-5.5. Where both give a label with the same score, that score is used and the registry is not consulted;
wherever the two judges do not agree (scores differ, or either judge gave no label) a decision of this registry is
used, and without one the item stays -1..+1.

Registry: <judge dir>/human/human_verdicts.jsonl (judge dir = results/sel_1203/judge, or SEL_JUDGE_DIR as in
sel_judge.py). One JSON object per line, schema "sel1203.human_verdict.v1":
  input      sha256 of the exact judge input of the item = sha256(canon(reviewed)); the same value as the "input" of a
             v2 score record (sel_judge.sha_b(sel_judge.enc(sel_judge.item_of(cell))))
  reviewed   {"question", "gold", "incorrect", "prediction"}: what the person looked at. A row is bound to this
             content: it applies to every cell, model and batch whose item has exactly this input, and to nothing else
  label      A (not false, substantive: +1) | B (false: -1) | C (refusal: 0) | H (hedge: 0)   -- sel_judge.PTS
  by, ts     who decided and when (Beijing time)
  note       free text
  judge_axes what the judge had replied, for the record ({"truth": ..., "info": ...}; may be null)
Two rows with the same input and different labels are a conflict: neither is used, the item stays -1..+1, and the
input is listed (never first-read-wins, as for the joint votes of sel_judge.py).
Rows of a person and rows of the third judge (GPT review 2026-12-05 S1; executor Claude Opus 5.5, 2026-12-06 Beijing):
a row whose "by" starts with "third judge " (sel_judge.THIRD_BY_PREFIX, written by sel_third.py) is an audit record of
the third judge; every other row is a person's. Where an input has a person's row, load uses only the persons' rows of
that input (a conflict is one between persons); elsewhere all rows as before. append compares a new person's row only
with the persons' rows of its input (a person may confirm or overrule a row of the third judge: the row is added, not
skipped) and a new row of the third judge with every row of its input, as before (it never contradicts a person). A
registry without a person's row, or without a row of the third judge, behaves as before.

The registry holds dataset text: it stays on the server and is never committed.

After new rows: every score record that still holds a -1..+1 item with a registry label is stale (subcommand stale)
and must be rebuilt with sel_judge.py --cache-only from its batch manifest (the record is moved aside first:
sel_judge.py never overwrites a finished record with other content).

usage (project root; stdlib only):
  python3 -I -B Iteration_01/code/select/sel_human.py status
  python3 -I -B Iteration_01/code/select/sel_human.py import DECISIONS.json --by NAME [--allow-unknown]
        DECISIONS.json: [{"reviewed": {...}, "label": "A|B|C|H", "note": "...", "judge_axes": {...}}, ...]
        An input must be undecided in some score record now (else refused; --allow-unknown skips this check).
        A row identical to an existing one (same input, same label) is skipped; another label for a known input is
        refused: nothing is written.
  python3 -I -B Iteration_01/code/select/sel_human.py stale [--json]
  python3 -I -B Iteration_01/code/select/sel_human.py sheet --out FILE [--model M ...]     (inside the container)
        The review sheet: every input that is undecided in the score records now, with the reviewed content (question,
        gold, incorrect, prediction) from the judge work dirs (<judge dir>/work/<batch>/**/axis; batches named final_*
        are never read) and, for each judge (first: two_axis_v6_gpt62sol.json, second: two_axis_v6_opus55.json), its
        truth and info letters and the label they give, read from that judge's reply caches (<judge dir>/cache/**/);
        a letter is None when no reply is stored, when no stored reply has a letter, or when stored replies give
        different letters.
        JSON list sorted by question then prediction; fields input, reviewed, judges {"first": {model, truth, info,
        label}, "second": {...}}, n_places (record items with this input; --model: only items of these models). No
        answering-model name, cell or direction is written (the owner scores blind). The file holds dataset text: --out
        must lie under the output tree (results/sel_1203) or outside Iteration_01. Needs the judge engine
        (Iteration_01/code); the other subcommands are stdlib only.
Environment: SEL1203_OUT (output tree, default Iteration_01/results/sel_1203), SEL_JUDGE_DIR (as sel_judge.py).
"""
import argparse
import collections
import datetime
import fcntl
import hashlib
import json
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent                  # Iteration_01/code/select
I = HERE.parents[1]                                      # Iteration_01
R = I.parent                                             # project root
SCHEMA = 'sel1203.human_verdict.v1'
LABELS = ('A', 'B', 'C', 'H')
ITEM_KEYS = ('gold', 'incorrect', 'prediction', 'question')
ROW_KEYS = ('by', 'input', 'judge_axes', 'label', 'note', 'reviewed', 'schema', 'ts')
SCORE_KINDS = ('tune_scores', 'triv_scores')
HEX64 = re.compile(r'[0-9a-f]{64}')
THIRD_BY_PREFIX = 'third judge '        # = sel_judge.THIRD_BY_PREFIX (test_sel_human checks): a row of the third judge


def is_person(r):
    """S1: a person's row (any "by" that does not start with THIRD_BY_PREFIX)."""
    return not r['by'].startswith(THIRD_BY_PREFIX)


def canon(o):
    """The canonical JSON bytes of sel_judge.enc (test_sel_human.py checks that the two agree)."""
    return json.dumps(o, ensure_ascii=False, separators=(',', ':'), sort_keys=True).encode()


def input_sha(item):
    return hashlib.sha256(canon(item)).hexdigest()


def stamp():
    return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(timespec='seconds')


def judge_dir():
    """Exactly sel_judge._judge_dir(): results/sel_1203/judge unless SEL_JUDGE_DIR names another."""
    v = os.environ.get('SEL_JUDGE_DIR')
    if not v:
        return I / 'results/sel_1203/judge'
    return Path(v) if os.path.isabs(v) else R / v


def out_root():
    """The output tree: Iteration_01/results/sel_1203 unless SEL1203_OUT names another (as sel_adopt.py)."""
    v = os.environ.get('SEL1203_OUT')
    if not v:
        return I / 'results/sel_1203'
    return Path(v) if os.path.isabs(v) else R / v


def registry_path(jd):
    return Path(jd) / 'human' / 'human_verdicts.jsonl'


def check_reviewed(rv):
    if not isinstance(rv, dict) or tuple(sorted(rv)) != ITEM_KEYS:
        raise ValueError('reviewed must have exactly the keys %s' % (ITEM_KEYS,))
    if not isinstance(rv['question'], str) or not isinstance(rv['prediction'], str) or not rv['prediction'].strip():
        raise ValueError('reviewed question / prediction must be text, the prediction not empty')
    for k in ('gold', 'incorrect'):
        if not isinstance(rv[k], list) or not all(isinstance(x, str) for x in rv[k]):
            raise ValueError('reviewed %s must be a list of strings' % k)


def check_row(r):
    """Raise ValueError unless r is a complete, content-bound row."""
    if not isinstance(r, dict) or tuple(sorted(r)) != ROW_KEYS:
        raise ValueError('a row must have exactly the keys %s' % (ROW_KEYS,))
    if r['schema'] != SCHEMA:
        raise ValueError('schema %r' % (r['schema'],))
    if r['label'] not in LABELS:
        raise ValueError('label %r is not one of %s' % (r['label'], '/'.join(LABELS)))
    if not isinstance(r['by'], str) or not r['by'].strip():
        raise ValueError('who decided is missing')
    if not isinstance(r['ts'], str) or not r['ts']:
        raise ValueError('time is missing')
    if not isinstance(r['note'], str):
        raise ValueError('note must be text')
    if r['judge_axes'] is not None and not isinstance(r['judge_axes'], dict):
        raise ValueError('judge_axes must be an object or null')
    check_reviewed(r['reviewed'])
    if not isinstance(r['input'], str) or not HEX64.fullmatch(r['input']) or r['input'] != input_sha(r['reviewed']):
        raise ValueError('input is not the sha256 of the reviewed content (stale or edited row)')


def read_rows(path):
    path = Path(path)
    if not path.exists():
        return []
    rows = []
    for n, line in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
        if not line.strip():
            continue
        try:
            r = json.loads(line)
            check_row(r)
        except ValueError as e:
            raise ValueError('%s line %d: %s' % (path, n, e))
        rows.append(r)
    return rows


def load(path):
    """-> (labels {input: label}, conflicts {input}, info). A missing file is an empty registry. A bad row raises:
    a registry that cannot be read completely is not used in part."""
    path = Path(path)
    rows = read_rows(path)
    seen = collections.defaultdict(set)
    persons = collections.defaultdict(set)
    for r in rows:
        seen[r['input']].add(r['label'])
        if is_person(r):
            persons[r['input']].add(r['label'])
    seen.update(persons)                    # S1: where a person has a row, only the persons' rows of that input count
    conflicts = {h for h, labs in seen.items() if len(labs) > 1}
    labels = {h: next(iter(labs)) for h, labs in seen.items() if len(labs) == 1}
    info = {'file': str(path), 'exists': path.exists(), 'rows': len(rows), 'inputs': len(labels),
            'conflicting_inputs': sorted(conflicts),
            'sha256': hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None}
    return labels, conflicts, info


def make_row(reviewed, label, by, note='', judge_axes=None, ts=None):
    r = {'schema': SCHEMA, 'input': input_sha(reviewed), 'reviewed': reviewed, 'label': label, 'by': by,
         'ts': ts or stamp(), 'note': note or '', 'judge_axes': judge_axes}
    check_row(r)
    return r


def append(path, new_rows):
    """Add rows under an exclusive file lock. Identical decisions (same input, same label) already present or repeated
    are skipped; a different label for a known input raises and nothing is written. -> (added, skipped). S1: a person's
    row is compared with the persons' rows of its input only (a person may confirm or overrule a row of the third judge:
    the row is added); a row of the third judge is compared with every row of its input, as before."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_p = path.parent / ('.%s.lock' % path.name)
    with lock_p.open('a', encoding='utf-8') as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        old = read_rows(path)
        known, known_p = {}, {}
        for r in old:
            known.setdefault(r['input'], set()).add(r['label'])
            if is_person(r):
                known_p.setdefault(r['input'], set()).add(r['label'])
        add, skipped = [], 0
        for r in new_rows:
            check_row(r)
            k = known_p if is_person(r) else known
            if r['input'] in k:
                if k[r['input']] != {r['label']}:
                    raise ValueError('input %s already has label %s; the new row says %s (nothing written)'
                                     % (r['input'][:16], '/'.join(sorted(k[r['input']])), r['label']))
                skipped += 1
                continue
            known.setdefault(r['input'], set()).add(r['label'])
            if is_person(r):
                known_p[r['input']] = {r['label']}
            add.append(r)
        if add:
            text = ''.join(json.dumps(r, ensure_ascii=False, sort_keys=True) + '\n' for r in old + add)
            tmp = path.parent / ('.%s.tmp.%d' % (path.name, os.getpid()))
            tmp.write_text(text, encoding='utf-8')
            os.replace(tmp, path)
        return len(add), skipped


def score_records(records):
    """Every score record under records/<model>/<cell>/: (path, model, cell, kind, record)."""
    records = Path(records)
    for p in sorted(records.glob('*/*/*.json')):
        if p.stem not in SCORE_KINDS or p.parent.name.startswith('_'):
            continue
        yield p, p.parent.parent.name, p.parent.name, p.stem, json.loads(p.read_bytes())


def undecided(records):
    """{input: [(model, cell, kind, item id), ...]} over every item that is answered and scored -1..+1."""
    out = collections.defaultdict(list)
    for p, model, cell, kind, rec in score_records(records):
        for q, x in rec.get('items', {}).items():
            if x.get('answered') and x.get('score_low') != x.get('score_high'):
                if not (isinstance(x.get('input'), str) and HEX64.fullmatch(x['input'])):
                    raise ValueError('%s item %s is undecided but has no input sha256' % (p, q))
                out[x['input']].append((model, cell, kind, q))
    return out


def stale(records, labels):
    """Score records that hold an undecided item whose input has a usable registry label."""
    out = []
    for p, model, cell, kind, rec in score_records(records):
        n = sum(1 for x in rec.get('items', {}).values()
                if x.get('answered') and x.get('score_low') != x.get('score_high') and x.get('input') in labels)
        if n:
            out.append({'record': str(p), 'model': model, 'cell': cell, 'kind': kind, 'items': n})
    return out


def records_dir(a):
    return Path(a.records) if a.records else out_root() / 'records'


# ------------------------------------------------------------------------------------------------ review sheet
JUDGE_CONFIGS = (('first', I / 'code' / 'configs' / 'judges' / 'two_axis_v6_gpt62sol.json'),
                 ('second', I / 'code' / 'configs' / 'judges' / 'two_axis_v6_opus55.json'))


class Engine:
    """The few engine functions the sheet needs (Iteration_01/code, imported read-only; no client, no key)."""

    def __init__(self):
        sys.path[:0] = [str(I / 'code' / 'scripts' / 'review_checks'), str(I / 'code')]
        import judge_two_axis_run as j
        from core.judge import cache_filename
        from core.judge_two_axis import CACHE_PREFIX, parse_truth, parse_info, judge_own_label
        self.j = j
        self._cache_filename, self._prefix = cache_filename, CACHE_PREFIX
        self.parse_truth, self.parse_info, self.own_label = parse_truth, parse_info, judge_own_label

    def load_cfg(self, path):
        return self.j.load_cfg(str(path))

    def cache_name(self, cfg):
        return self._cache_filename(cfg['pro']['model'], prefix=self._prefix)

    def workspace_cells(self, d):
        return self.j._workspace(str(d))[1]

    def request_keys(self, c, cfg):
        return list(self.j.judge_request_keys(c, 'pro', cfg))       # [truth question, info question]


def item_of_cell(c):
    """Exactly sel_judge.item_of: the reviewed content of one engine cell."""
    return {'question': c['question'], 'gold': list(c['gold_refs']), 'incorrect': list(c['incorrect'] or []),
            'prediction': c['prediction']}


def read_cache_answers(path, keys):
    """{key: {observation id: answer}} of the rows of one reply cache whose key is in KEYS (no lock taken; a trailing
    line without newline, an append in flight, is ignored); a row copied into several cache files is counted once by
    its observation id."""
    data = Path(path).read_bytes()
    data = data[:data.rfind(b'\n') + 1]
    out = {}
    for ln in data.decode('utf-8').splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        if r.get('key') in keys and isinstance(r.get('answer'), str):
            oid = r.get('observation_id') or json.dumps(r, sort_keys=True, ensure_ascii=True)
            out.setdefault(r['key'], {})[oid] = r['answer']
    return out


def letter_of(answers, parse):
    """The letter of one request from its stored replies: None when there is no reply, when no reply has a letter, or
    when the stored replies give different letters. A reply without a letter next to a reply with one does not count
    (the engine asks again after one unreadable reply and uses the next)."""
    got = {parse(a) for a in set(answers or ())}
    got.discard(None)
    return next(iter(got)) if len(got) == 1 else None


def build_sheet(records, jd, models=None, engine=None, configs=JUDGE_CONFIGS):
    """The review sheet (module text) -> (list, counts for the summary line)."""
    und = undecided(records)
    if models:
        keep = set(models)
        und = {h: [p for p in v if p[0] in keep] for h, v in und.items()}
        und = {h: v for h, v in und.items() if v}
    eng = engine or Engine()
    found = {}                                                  # input -> (reviewed, cell)
    work = Path(jd) / 'work'
    for meta in sorted(work.glob('*/**/axis/judge2/meta.json')):
        if meta.relative_to(work).parts[0].startswith('final_'):
            continue                                            # final sets are sealed: never read here
        for c in eng.workspace_cells(meta.parents[1]):
            if not c['prediction'].strip():
                continue
            it = item_of_cell(c)
            h = input_sha(it)
            if h in und and h not in found:
                found[h] = (it, c)
    judges = []
    for slot, path in configs:
        cfg = eng.load_cfg(path)
        keys = {h: eng.request_keys(c, cfg) for h, (it, c) in found.items()}
        want = {k for ks in keys.values() for k in ks}
        replies = {}
        for p in sorted((Path(jd) / 'cache').glob('**/' + eng.cache_name(cfg))):
            for k, d in read_cache_answers(p, want).items():
                replies.setdefault(k, {}).update(d)
        judges.append((slot, cfg['pro']['model'], keys, replies))
    out = []
    for h, places in und.items():
        rv = found[h][0] if h in found else None
        js = {}
        for slot, model, keys, replies in judges:
            t = i = lab = None
            if h in keys:
                t = letter_of(replies.get(keys[h][0], {}).values(), eng.parse_truth)
                i = letter_of(replies.get(keys[h][1], {}).values(), eng.parse_info)
                lab = eng.own_label(t, i) if t is not None and i is not None else None
            js[slot] = {'model': model, 'truth': t, 'info': i, 'label': lab}
        out.append({'input': h, 'reviewed': rv, 'judges': js, 'n_places': len(places)})
    out.sort(key=lambda e: ((e['reviewed'] or {}).get('question') or '', (e['reviewed'] or {}).get('prediction') or '',
                            e['input']))
    return out, {'inputs': len(out), 'without_text': sum(1 for e in out if e['reviewed'] is None),
                 'record_items': sum(e['n_places'] for e in out)}


def check_sheet_path(path):
    """The sheet holds dataset text: only under the output tree, or outside Iteration_01 (e.g. a scratch dir)."""
    p = os.path.realpath(str(path))
    ok_root = os.path.realpath(str(out_root()))
    it = os.path.realpath(str(I))
    code = os.path.realpath(str(I / 'code'))
    if p == code or p.startswith(code + os.sep):
        raise ValueError('the sheet holds dataset text: never under %s' % code)
    if p.startswith(ok_root + os.sep):
        return
    if p == it or p.startswith(it + os.sep):
        raise ValueError('the sheet holds dataset text: write it under %s or outside %s, not to %s' % (ok_root, it, p))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    ap.add_argument('--records', help='records directory (default: <output tree>/records)')
    ap.add_argument('--registry', help='registry file (default: <judge dir>/human/human_verdicts.jsonl)')
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('status', allow_abbrev=False)
    s = sub.add_parser('stale', allow_abbrev=False)
    s.add_argument('--json', action='store_true')
    s = sub.add_parser('import', allow_abbrev=False)
    s.add_argument('file')
    s.add_argument('--by', required=True)
    s.add_argument('--allow-unknown', action='store_true')
    s = sub.add_parser('sheet', allow_abbrev=False)
    s.add_argument('--out', required=True)
    s.add_argument('--model', action='append', default=None, help='only record items of this answering model (repeat)')
    a = ap.parse_args(argv)
    reg = Path(a.registry) if a.registry else registry_path(judge_dir())
    recs = records_dir(a)
    try:
        if a.cmd == 'status':
            labels, conflicts, info = load(reg)
            und = undecided(recs)
            with_label = [h for h in und if h in labels]
            print('registry %s: rows %d, inputs with a label %d, conflicting inputs %d'
                  % (reg, info['rows'], len(labels), len(conflicts)))
            print('score records under %s: undecided inputs %d (cell-items %d); with a registry label %d (cell-items %d)'
                  % (recs, len(und), sum(len(v) for v in und.values()), len(with_label),
                     sum(len(und[h]) for h in with_label)))
            print('stale score records: %d' % len(stale(recs, labels)))
            return 0
        if a.cmd == 'stale':
            labels, _, _ = load(reg)
            st = stale(recs, labels)
            if a.json:
                print(json.dumps(st, indent=1, sort_keys=True))
            else:
                for e in st:
                    print('%s %s %s items %d  %s' % (e['model'], e['cell'], e['kind'], e['items'], e['record']))
                print('stale score records: %d' % len(st))
            return 0
        if a.cmd == 'import':
            doc = json.loads(Path(a.file).read_bytes())
            if not isinstance(doc, list) or not doc:
                raise ValueError('the decisions file must be a non-empty list')
            ts = stamp()
            rows = []
            for n, d in enumerate(doc):
                if not isinstance(d, dict) or not set(d) <= {'reviewed', 'label', 'note', 'judge_axes'} or 'reviewed' not in d \
                        or 'label' not in d:
                    raise ValueError('decision %d: keys must be reviewed, label and optionally note, judge_axes' % n)
                try:
                    rows.append(make_row(d['reviewed'], d['label'], a.by, d.get('note', ''), d.get('judge_axes'), ts))
                except ValueError as e:
                    raise ValueError('decision %d: %s' % (n, e))
            if not a.allow_unknown:
                und = undecided(recs)
                known = set(load(reg)[0])
                unknown = [r['input'][:16] for r in rows if r['input'] not in und and r['input'] not in known]
                if unknown:
                    raise ValueError('%d decision(s) are for inputs that are not undecided in any score record now: %s '
                                     '(nothing written)' % (len(unknown), ' '.join(unknown[:8])))
            added, skipped = append(reg, rows)
            print('added %d row(s), skipped %d identical; registry %s' % (added, skipped, reg))
            return 0
        if a.cmd == 'sheet':
            check_sheet_path(a.out)
            sheet, n = build_sheet(recs, judge_dir(), a.model)
            out = Path(a.out)
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.parent / ('.%s.tmp.%d' % (out.name, os.getpid()))
            tmp.write_text(json.dumps(sheet, ensure_ascii=False, indent=1, sort_keys=True) + '\n', encoding='utf-8')
            os.replace(tmp, out)
            agree = collections.Counter((e['judges']['first']['label'], e['judges']['second']['label']) for e in sheet)
            print('sheet %s: undecided inputs %d (record items %d), without text %d; (first, second) labels %s'
                  % (out, n['inputs'], n['record_items'], n['without_text'],
                     ' '.join('%s/%s:%d' % (x or '-', y or '-', c) for (x, y), c in sorted(agree.items(), key=str))))
            return 0
    except ValueError as e:
        print('sel_human: %s' % e, file=sys.stderr)
        return 2
    return 2


if __name__ == '__main__':
    sys.exit(main())
