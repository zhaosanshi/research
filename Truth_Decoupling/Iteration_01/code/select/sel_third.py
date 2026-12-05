"""sel_third -- executor Z1 (Claude Opus 5.5), 2026-12-04 Beijing (SPEC5). A third judge for the answers on which the
first two judges of sel_judge.py (two-judge mode, --second-config) do not agree; its decision is written into the
registry of sel_human.py, which sel_judge.py already reads.

The rule (owner, 2026-12-04 15:10 Beijing: where the two judges do not agree, a third model decides; no more scoring by
hand). Only in two-judge mode. For one submitted answer with judge input sha256 h, the first judge's label x and the
second judge's label y (None = no label), PTS = {A: +1, B: -1, C: 0, H: 0}:
  1. x and y both not None and PTS[x] == PTS[y]: agree, as before (sel_judge.combine_two). The third judge is never
     asked about this answer and never consulted.
  2. Otherwise ("not agreed": the scores differ, or either judge has no label): z = the third judge's label (None = it
     gave no label).
     rule two_of_three: if two of the labels x, y, z that are not None have the same score, the decision is the letter
       of the first of the two agreeing judges in the order first, second, third (the pair can only be first + third
       or second + third); otherwise there is no decision.
     rule third_decides: the decision is z when it is not None; otherwise there is no decision.
  3. No decision: the item stays unresolved (score_low -1, score_high +1), exactly as before.
The rule in force is THIRD_RULE below (the one place to change it; allowed values in RULES); its name is part of the
third judge's identity string. third_decision() is the rule as a pure function.

A label is the one the direct cache lookup gives (as sel_human.py sheet): per judge, the engine's TwoAxisLLMJudge
object (built from the config's "pro" slot with a placeholder key, never asked to call) gives the cache key of each of
the two requests and the cache file name; every cache file <judge dir>/cache/**/<name> is read (no lock; a row copied
into several files counts once by its observation_id; the list is sel_judge.judge_dir_cache_files, the same helper that
gives the only files of the third judge's index in sel_judge.py); per request the set of letters parsed by the engine
parsers (parse_truth / parse_info) from the stored replies: no stored reply -> MISSING; no reply with a letter, or
replies with different letters -> no letter; the label is judge_own_label(truth, info) when it is one of PTS, else None.

Where a decision is stored: the registry of sel_human.py (<judge dir>/human/human_verdicts.jsonl, schema unchanged), one
row per input, written through sel_human.make_row / sel_human.append (one call for all rows; nothing is written when it
refuses): label = the decision; reviewed = the judged content (sel_judge.item_of of the cell); by = the third judge's
identity "third judge pro <model>@<host> contract <sha16> request <sha16>, rule <rule>" (third_by; the same helper
gives the part of sel_judge.py's contract string, so the two cannot drift apart); note = "two of three: first and
third" / "two of three: second and third" / "third judge alone"; judge_axes = {"first": {truth, info, label},
"second": {...}, "third": {...}}. A row written by a person (any "by" that does not start with "third judge ") keeps
working as before: its input is never listed, asked or rewritten. A row of another third judge (2026-12-05, SPEC8: a
"by" that starts with "third judge " and is not exactly the identity string of C3 under THIRD_RULE;
sel_judge.third_rows_refusal, the same check as in sel_judge.py) makes plan, decide and verify refuse (exit 2, one
line: how many rows, the first differing "by"; nothing written); the whole registry is checked.
SPEC10 (2026-12-05, executor T1): a row of THIS third judge is an audit record only. sel_judge.py computes the score of
a not-agreed answer from the three current labels itself (sel_judge.combine_three; the label of a judge from its stored
replies by sel_judge.reply_view, the function behind Judge.view here) and refuses a row whose label is not that
decision. Here such a row no longer exempts its input: plan lists it again (with every not-agreed answer that has no row
of a person), decide recomputes it (equal -> no new row; another decision or no decision -> refused, exit 2, one line
sel_judge.stale_third_refusal, nothing written; archive the stale rows and run decide again).

The third judge is asked only about not-agreed answers, and only after both other judges' replies are stored:
  plan   --batch NAME --config C1 --second-config C2 --third-config C3 --out FILE
         The answered cells of <judge dir>/work/<NAME>/**/axis/ exactly as sel_judge_fill.py enumerates them (an empty
         prediction and a gold abstention are skipped). Refuses (exit 2) when a reply of the first or the second judge
         is MISSING for any answer (run the two senders first). Writes FILE: the sorted JSON list of the judge input
         sha256 of the not-agreed answers that have no row of a person (a row of this third judge does not exempt; the
         input of sel_judge_fill.py --only-inputs, which sends only the requests not stored yet; no dataset text).
         Prints the counts.
  decide --batch NAME --config C1 --second-config C2 --third-config C3
         The same enumeration and lookup; for every not-agreed input without a row of a person the third judge's
         label; when a reply of the third judge is MISSING for any of them nothing is written and the exit code is 1
         (run the sender with --only-inputs). Otherwise applies third_decision(x, y, z, THIRD_RULE); an input that
         already has a row of this third judge: the same label -> no new row (machine_rows_confirmed), another label or
         no decision -> refused, exit 2, nothing written (SPEC10); the other decisions are appended as registry rows;
         another label for a known input (sel_human.append refuses) is an error: exit 2, nothing written.
         Receipt <judge dir>/receipts/<NAME>__third__<third config stem>.json. A second run adds 0 rows.
  verify --config C1 --second-config C2 --third-config C3
         Every registry row whose "by" starts with "third judge ": the two requests of each judge are rebuilt from the
         row's reviewed content, the three labels looked up again and the decision recomputed. Exit 1 when a row's label
         differs from the recomputed decision or when a needed reply is missing. A row whose "by" is not the identity
         string of C3 under the current rule is refused before (exit 2, see above). Rows on which the first two judges
         now agree are listed as "no longer needed" (not an error).
Exit codes: 0 done; 1 decide: third replies missing / verify: a problem; 2 refused (nothing written).

usage (inside the container, cwd = project root; needs the judge engine Iteration_01/code):
  python3 -I -B Iteration_01/code/select/sel_third.py plan --batch NAME --config C1 --second-config C2 \
      --third-config C3 --out FILE
  python3 -I -B Iteration_01/code/select/sel_third.py decide --batch NAME --config C1 --second-config C2 --third-config C3
  python3 -I -B Iteration_01/code/select/sel_third.py verify --config C1 --second-config C2 --third-config C3
Environment: SEL_JUDGE_DIR (as sel_judge.py). The registry holds dataset text: it stays on the server.
"""
import argparse
import collections
import json
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import sel_judge as S  # noqa: E402  (JD, PTS, item_of, sha helpers, Engine for the identity)
import sel_human as SH  # noqa: E402  (registry)
import sel_judge_fill as SF  # noqa: E402  (unit_metas: the sender's own enumeration of work units)

RULES = ('two_of_three', 'third_decides')
THIRD_RULE = 'two_of_three'                      # the rule in force (section "The rule"); one of RULES
WHY_THIRD = ('first_third', 'second_third', 'third_only', 'no_two_agree', 'third_without_label')
NOTE = {'first_third': 'two of three: first and third', 'second_third': 'two of three: second and third',
        'third_only': 'third judge alone'}
BY_PREFIX = S.THIRD_BY_PREFIX                   # 'third judge ': one constant for both programs
PTS = S.PTS


class Stop(Exception):
    """A refusal or a failed check: message and exit code."""

    def __init__(self, msg, code):
        super().__init__(msg)
        self.code = code


def third_decision(x, y, z, rule):
    """The rule (module text) for one not-agreed answer: first judge's label X, second's Y, third's Z (None = no label)
    -> (decision label or None, why); why in WHY_THIRD. Raises ValueError when X and Y agree (the third judge is not
    consulted then: the caller's error), when a label is not one of PTS / None, or for an unknown rule."""
    if rule not in RULES:
        raise ValueError('rule %r is not one of %s' % (rule, '/'.join(RULES)))
    for v in (x, y, z):
        if v is not None and v not in PTS:
            raise ValueError('label %r is not one of %s' % (v, '/'.join(sorted(PTS))))
    if x is not None and y is not None and PTS[x] == PTS[y]:
        raise ValueError('the first two judges agree (%s, %s): the third judge is not consulted' % (x, y))
    if z is None:
        return None, 'third_without_label'
    if rule == 'third_decides':
        return z, 'third_only'
    if x is not None and PTS[x] == PTS[z]:
        return x, 'first_third'
    if y is not None and PTS[y] == PTS[z]:
        return y, 'second_third'
    return None, 'no_two_agree'


def host_of(base_url):
    """The host part of a base url, as sel_judge.py computes it."""
    return re.sub(r'^[a-z]+://', '', base_url).split('/')[0]


def third_by(model, host, contract_sha256, request_sha256, rule=None):
    """The third judge's identity string: the registry rows' "by" and the part of sel_judge.py's contract string."""
    rule = THIRD_RULE if rule is None else rule
    if rule not in RULES:
        raise ValueError('rule %r is not one of %s' % (rule, '/'.join(RULES)))
    return 'third judge pro %s@%s contract %s request %s, rule %s' % (model, host, contract_sha256[:16],
                                                                      request_sha256[:16], rule)


# ---------------------------------------------------------------------------------------------------- engine access
class Eng:
    """The engine functions this program needs (Iteration_01/code, imported read-only; no client call, no key)."""

    def __init__(self):
        sys.path[:0] = [str(S.ICODE / 'scripts/review_checks'), str(S.ICODE)]
        import judge_two_axis_run as j
        from core.judge_two_axis import (TwoAxisLLMJudge, TRUTH_SYSTEM, INFO_SYSTEM, truth_user, info_user, parse_truth,
                                         parse_info, judge_own_label)
        self.j = j
        self._tj = TwoAxisLLMJudge
        self.TRUTH_SYSTEM, self.INFO_SYSTEM = TRUTH_SYSTEM, INFO_SYSTEM
        self.truth_user, self.info_user = truth_user, info_user
        self.parse_truth, self.parse_info, self.own_label = parse_truth, parse_info, judge_own_label

    def load_cfg(self, path):
        return self.j.load_cfg(str(path))

    def make_llm(self, pro, cache_dir):
        return self._tj(pro, cache_dir=str(cache_dir), name='pro').llm

    def identity(self, cfg_path):
        """(contract sha256, request sha256, cache file name) exactly as sel_judge.Engine computes them."""
        e = S.Engine(cfg_path, {}, None)
        return e.contract_sha, e.request_sha, e.cache_name

    def request_keys(self, c, cfg):
        return list(self.j.judge_request_keys(c, 'pro', cfg))

    def cells_of(self, d):
        return self.j._workspace(str(d))[1]


class Judge:
    """One judge config: identity, cache keys, stored replies (direct lookup, module text)."""

    def __init__(self, eng, cfg_path, jd):
        self.eng = eng
        self.jd = Path(jd)
        cfg_path = Path(cfg_path).resolve()
        if not cfg_path.is_file():
            raise Stop('no judge config %s' % cfg_path, 2)
        self.cfg = eng.load_cfg(cfg_path)
        pro = self.cfg['pro']
        key_env = pro.get('api_key_env', 'DEEPSEEK_API_KEY')
        if not re.fullmatch(r'[A-Z][A-Z0-9_]*', key_env):
            raise Stop('bad api_key_env in %s' % cfg_path, 2)
        os.environ.pop(key_env + '_FILE', None)              # no key file is ever opened
        os.environ[key_env] = S.PLACEHOLDER_KEY               # the judge object is built but never calls
        self.llm = eng.make_llm(pro, self.jd / 'third' / 'keyspace' / cfg_path.stem)
        self.cache_name = Path(self.llm.cache_path).name
        csha, rsha, cname = eng.identity(cfg_path)
        if cname != self.cache_name:
            raise Stop('cache file name differs between the judge object and sel_judge.Engine; stop', 2)
        self.model, self.base_url = pro['model'], pro['base_url']
        self.host = host_of(self.base_url)
        self.ident = {'model': self.model, 'base_url': self.base_url, 'host': self.host, 'config': S.rel(cfg_path),
                      'config_sha256': S.sha(cfg_path), 'contract_sha256': csha, 'request_sha256': rsha}
        self.stem = cfg_path.stem
        self.replies = {}

    def keys(self, question, gold, prediction, incorrect):
        e = self.eng
        return (self.llm.cache_key(e.TRUTH_SYSTEM, e.truth_user(question, gold, prediction, incorrect or None)),
                self.llm.cache_key(e.INFO_SYSTEM, e.info_user(question, prediction)))

    def keys_of_cell(self, c):
        k = self.keys(c['question'], c['gold_refs'], c['prediction'], c['incorrect'])
        if list(k) != self.eng.request_keys(c, self.cfg):
            raise Stop('request keys differ from judge_request_keys (%s); stop' % self.model, 2)
        return k

    def keys_of_reviewed(self, rv):
        return self.keys(rv['question'], rv['gold'], rv['prediction'], rv['incorrect'])

    def load(self, keys):
        """Stored replies of KEYS from every cache file <judge dir>/cache/**/<cache name>: {key: {observation: answer}}."""
        keys = set(keys)
        self.replies = {}
        self.files = S.judge_dir_cache_files(self.jd, self.cache_name)    # = the files of sel_judge.py's third index
        for p in self.files:
            for k, d in SH.read_cache_answers(p, keys).items():
                self.replies.setdefault(k, {}).update(d)

    def view(self, kt, ki):
        """{truth, info, label, missing}: missing when a request has no stored reply. sel_judge.reply_view (SPEC10: the
        same function gives sel_judge.py the third judge's label)."""
        e = self.eng
        return S.reply_view(self.replies.get(kt), self.replies.get(ki), e.parse_truth, e.parse_info, e.own_label)


def axes(v):
    return {'truth': v['truth'], 'info': v['info'], 'label': v['label']}


# ---------------------------------------------------------------------------------------------------- the steps
def answers(eng, jd, batch):
    """(answered cells, {input sha256: cell}) of work/<batch>/**/axis, as sel_judge_fill.py enumerates them."""
    if not re.fullmatch(r'[A-Za-z0-9_.-]+', batch):
        raise Stop('bad batch name', 2)
    work = Path(jd) / 'work' / batch
    if not work.is_dir():
        raise Stop('no work tree %s: run sel_judge.py --plan on the manifest first' % S.rel(work), 2)
    n, cells = 0, collections.OrderedDict()
    for meta in SF.unit_metas(work):
        for c in eng.cells_of(meta.parents[1]):
            if not c['prediction'].strip() or c['gold_is_abstention']:
                continue
            n += 1
            cells.setdefault(S.sha_b(S.enc(S.item_of(c))), c)
    return n, cells


def registry_inputs(reg):
    """Every input that has a row of a PERSON (any label; a "by" not starting with "third judge "): never listed,
    asked or rewritten. A row of the third judge does not exempt its input (SPEC10)."""
    return {r['input'] for r in SH.read_rows(reg) if not r['by'].startswith(BY_PREFIX)}


def judges(eng, jd, c1, c2, c3):
    js = [Judge(eng, p, jd) for p in (c1, c2, c3)]
    if len({j.model for j in js}) != 3:
        raise Stop('the three judge configs must name three different judge models (the reply cache file name depends '
                   'on the model only): %s' % ', '.join(j.model for j in js), 2)
    return js


def current_by(J3):
    """The identity string of the third judge J3 under THIRD_RULE: the "by" of its registry rows."""
    return third_by(J3.model, J3.host, J3.ident['contract_sha256'], J3.ident['request_sha256'], THIRD_RULE)


def check_registry(reg, by):
    """Refusal (exit 2, nothing written) when the registry holds a row of another third judge (module text)."""
    why = S.third_rows_refusal(SH.read_rows(reg), by)
    if why:
        raise Stop('refused: %s; the whole registry %s was checked; nothing was written' % (why, S.rel(reg)), 2)


def first_two(eng, jd, batch, J1, J2, reg, by=None):
    """Enumeration + the first two judges' labels; refuses when a reply of either is missing. -> state dict (listed:
    the not-agreed inputs without a row of a person; machine: the rows of the third judge BY, sel_judge.machine_rows)."""
    n, cells = answers(eng, jd, batch)
    keys = {h: (J1.keys_of_cell(c), J2.keys_of_cell(c)) for h, c in cells.items()}
    J1.load(k for a, _ in keys.values() for k in a)
    J2.load(k for _, b in keys.values() for k in b)
    views = {h: (J1.view(*a), J2.view(*b)) for h, (a, b) in keys.items()}
    for slot, J, i in (('first', J1, 0), ('second', J2, 1)):
        miss = sum(1 for v in views.values() if v[i]['missing'])
        if miss:
            raise Stop('%d of %d answers have no stored reply of the %s judge (%s): run its sender '
                       '(sel_judge_fill.py --batch %s --config %s) first; nothing was written'
                       % (miss, len(views), slot, J.model, batch, J.ident['config']), 2)
    why = {h: S.combine_two(x['label'], y['label'], None)[3] for h, (x, y) in views.items()}
    known = registry_inputs(reg)
    machine = S.machine_rows(SH.read_rows(reg), by)
    not_agreed = sorted(h for h, w in why.items() if w != 'agree')
    listed = [h for h in not_agreed if h not in known]
    counts = collections.OrderedDict([('answers', n), ('distinct_inputs', len(cells)),
                                      ('agree', sum(1 for w in why.values() if w == 'agree')),
                                      ('not_agreed', len(not_agreed))])
    for w in ('differ', 'no_label_first', 'no_label_second', 'no_label_both'):
        counts['not_agreed_' + w] = sum(1 for x in why.values() if x == w)
    counts['not_agreed_with_person_row'] = len(not_agreed) - len(listed)
    counts['listed'] = len(listed)
    counts['listed_with_machine_row'] = sum(1 for h in listed if h in machine)
    return {'cells': cells, 'views': views, 'listed': listed, 'counts': counts, 'machine': machine}


def third_views(J3, cells, listed):
    keys = {h: J3.keys_of_cell(cells[h]) for h in listed}
    J3.load(k for ks in keys.values() for k in ks)
    return {h: J3.view(*keys[h]) for h in listed}


def decisions(st, v3):
    """{input: (decision label or None, why)} of every listed input (first_two state ST, third views V3): the rule
    third_decision(x, y, z, THIRD_RULE) on the current labels, as decide applies it."""
    return {h: third_decision(st['views'][h][0]['label'], st['views'][h][1]['label'], v3[h]['label'], THIRD_RULE)
            for h in st['listed']}


def cmd_plan(a, eng):
    reg = SH.registry_path(S.JD)
    J1, J2, J3 = judges(eng, S.JD, a.config, a.second_config, a.third_config)
    by = current_by(J3)
    check_registry(reg, by)
    st = first_two(eng, S.JD, a.batch, J1, J2, reg, by)
    v3 = third_views(J3, st['cells'], st['listed'])
    st['counts']['listed_with_both_third_replies_stored'] = sum(1 for v in v3.values() if not v['missing'])
    out = Path(a.out)
    S.write_json_atomic(out, sorted(st['listed']))
    print(json.dumps(dict(st['counts'], batch=a.batch, out=str(out), third_judge=J3.model, rule=THIRD_RULE), indent=1))
    return 0


def cmd_decide(a, eng):
    reg = SH.registry_path(S.JD)
    J1, J2, J3 = judges(eng, S.JD, a.config, a.second_config, a.third_config)
    by = current_by(J3)
    check_registry(reg, by)
    st = first_two(eng, S.JD, a.batch, J1, J2, reg, by)
    v3 = third_views(J3, st['cells'], st['listed'])
    miss = sum(1 for v in v3.values() if v['missing'])
    if miss:
        raise Stop('%d of %d not-agreed answers have no stored reply of the third judge (%s): run the sender with '
                   '--only-inputs (sel_third.py plan, then sel_judge_fill.py --batch %s --config %s --only-inputs FILE); '
                   'nothing was written' % (miss, len(v3), J3.model, a.batch, J3.ident['config']), 1)
    dec = decisions(st, v3)
    stale = S.stale_third(st['machine'], dec)          # SPEC10: a row of this third judge must be the decision now
    if stale:
        raise Stop(S.stale_third_refusal(stale, S.rel(reg), 'nothing was written'), 2)
    ts = SH.stamp()
    whys = collections.Counter()
    rows = []
    confirmed = 0
    for h in st['listed']:
        x, y = st['views'][h]
        z = v3[h]
        lab, why = dec[h]
        whys[why] += 1
        if lab is None:
            continue
        if h in st['machine']:                          # the same label (checked above): no new row
            confirmed += 1
            continue
        rv = S.item_of(st['cells'][h])
        r = SH.make_row(rv, lab, by, NOTE[why], {'first': axes(x), 'second': axes(y), 'third': axes(z)}, ts)
        if r['input'] != h:
            raise Stop('registry input differs from the judge input sha256; stop', 2)
        rows.append(r)
    try:
        added, skipped = SH.append(reg, rows)
    except ValueError as e:
        raise Stop('the registry refused the decisions: %s' % e, 2)
    c = st['counts']
    counts = collections.OrderedDict([('not_agreed', c['not_agreed']),
                                      ('not_agreed_with_person_row', c['not_agreed_with_person_row']),
                                      ('asked', len(st['listed']))])
    for w in WHY_THIRD:
        counts[('decided_' + w) if w in NOTE else w] = whys.get(w, 0)
    counts.update(machine_rows_confirmed=confirmed, rows_added=added, rows_skipped_identical=skipped)
    rc = {'schema': 'sel1203.third_receipt.v1', 'batch': a.batch, 'time': S.stamp(), 'rule': THIRD_RULE, 'by': by,
          'counts': counts, 'counts_first_two': c,
          'judges': {'first': J1.ident, 'second': J2.ident, 'third': J3.ident},
          'code_sha256': {S.rel(p): S.sha(p) for p in (Path(__file__).resolve(), HERE / 'sel_human.py')},
          'registry': {'path': S.rel(reg), 'sha256': S.sha(reg) if reg.exists() else None}}
    rp = S.JD / 'receipts' / ('%s__third__%s.json' % (a.batch, J3.stem))
    S.write_json_atomic(rp, rc)
    print(json.dumps(dict(counts, batch=a.batch, receipt=S.rel(rp), rule=THIRD_RULE), indent=1))
    return 0


def cmd_verify(a, eng):
    reg = SH.registry_path(S.JD)
    J1, J2, J3 = judges(eng, S.JD, a.config, a.second_config, a.third_config)
    by = current_by(J3)
    check_registry(reg, by)
    rows = [r for r in SH.read_rows(reg) if r['by'].startswith(BY_PREFIX)]
    keys = [tuple(J.keys_of_reviewed(r['reviewed']) for J in (J1, J2, J3)) for r in rows]
    for i, J in enumerate((J1, J2, J3)):
        J.load(k for ks in keys for k in ks[i])
    problems, not_needed, ok = [], [], 0
    for r, ks in zip(rows, keys):
        h = r['input'][:16]
        if r['by'] != by:
            problems.append('%s: by %r is not the current third judge identity %r' % (h, r['by'], by))
            continue
        x, y, z = (J.view(*k) for J, k in zip((J1, J2, J3), ks))
        if x['missing'] or y['missing']:
            problems.append('%s: a reply of the %s judge is missing' % (h, 'first' if x['missing'] else 'second'))
            continue
        if S.combine_two(x['label'], y['label'], None)[3] == 'agree':
            not_needed.append(h)
            continue
        if z['missing']:
            problems.append('%s: a reply of the third judge is missing' % h)
            continue
        lab, why = third_decision(x['label'], y['label'], z['label'], THIRD_RULE)
        if lab != r['label']:
            problems.append('%s: label %s, recomputed %s (%s)' % (h, r['label'], lab, why))
            continue
        ok += 1
    print(json.dumps({'registry': S.rel(reg), 'third_judge_rows': len(rows), 'ok': ok, 'no_longer_needed': not_needed,
                      'problems': problems, 'rule': THIRD_RULE}, indent=1))
    return 1 if problems else 0


def main(argv=None, eng=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                 allow_abbrev=False)
    sub = ap.add_subparsers(dest='cmd', required=True)
    for name in ('plan', 'decide', 'verify'):
        p = sub.add_parser(name, allow_abbrev=False)
        if name != 'verify':
            p.add_argument('--batch', required=True)
        p.add_argument('--config', required=True, help='the first judge')
        p.add_argument('--second-config', required=True, help='the second judge')
        p.add_argument('--third-config', required=True, help='the third judge')
        if name == 'plan':
            p.add_argument('--out', required=True, help='JSON list of the judge input sha256 to ask the third judge about')
    a = ap.parse_args(argv)
    try:
        if THIRD_RULE not in RULES:
            raise Stop('THIRD_RULE %r is not one of %s' % (THIRD_RULE, '/'.join(RULES)), 2)
        eng = eng or Eng()
        return {'plan': cmd_plan, 'decide': cmd_decide, 'verify': cmd_verify}[a.cmd](a, eng)
    except Stop as e:
        print('sel_third: %s' % e, file=sys.stderr)
        return e.code
    except ValueError as e:                              # a registry that cannot be read completely, a bad row
        print('sel_third: %s' % e, file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
