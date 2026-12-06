"""sel_final.py -- sel1203 round 3, executor X3 (Claude Opus 5.5), 2026-12-04 Beijing.

Step 3 of the rule (Iteration_01/discussion/selection_rule/2026-12-03_e_c_selection_rule.md, section 5): with E and C
fixed, the four-row table on a set that was used for nothing else, and its comparison with only-E, only-C PRIME (the
opponent of rule 4.6, sel_cprime.py; SPEC7, executor X4, 2026-12-05), the baseline, and only-C at the method's own
strength (a control). Pure CPU, stdlib only (plus two stdlib-only engine files read as libraries: core/qa_scoring.py for the judge
input sha256, scripts/newsets/newsets_gen.py for GOLD_CAP read from its source text). Never writes a file.

usage (project dir or anywhere; python3 -I -B):
  python3 -I -B Iteration_01/code/select/sel_final.py table --set SET [--json] MODEL [MODEL ...]

Contract: SPEC3_final_step.md section 2 (final tree, settings.json, answer / score records, four-row function).
  <OUT>/final/<MODEL>/settings.json                                   (written by sel_final_adopt.py, X2)
  <OUT>/final/<MODEL>/records/<SET>/<CELL>/answers.json | scores.json  CELL in x, <E cell>, <C cell>, <pair cell>, and
                                                                      <C prime cell> when it differs from the C cell
  OUT = SEL1203_OUT or Iteration_01/results/sel_1203. SET in tqtest, fq600, fq772.
Replay / tests (SEL_REPLAY=1): tree <OUT>/final_replay/, sets tqtune (TruthfulQA tune split) and trivtune (TriviaQA tune
split) only; the picks may then be given as SEL_FINAL_FAKE="LE:SE LC:SC[ SCP]" (refused without SEL_REPLAY=1; SCP = the
C prime strength at layer LC, absent = SC, i.e. the C prime cell is the C cell).

What `table` checks for every model, before any number (exit 2 with the reason otherwise):
  * the picks: both ledger picks (sel_ledger.py --json pick MODEL E / C) and the C prime pick (sel_cprime.py --json
    pick MODEL) are final with a cell id; settings.json (schema v3; a v1 or v2 file is refused) holds the same three
    pick objects (compared by their essentials, which include the judge contract since SPEC10), their canonical sha256,
    and e_cell / c_cell / pair_cell / same_layer / cprime_cell / cprime_same / judge_contract as the picks give them
    ("the pick changed after final answers were generated" otherwise); outside replay mode judge_contract is a string;
  * the four answers records (five with the C prime cell when it differs from the C cell; the same checks for it): complete, schema / kind / model / set / cell, identity.parts = the cell's writes (a record
    of another cell is refused); the item order is the record's "order" list (never the order of the "items" object,
    which the writers store with sorted keys): every id exactly once, = the keys of "items", order_sha256 = sha256 of
    the "\\n"-joined "order"; the same "order" in all four; extra keys are accepted;
  * the four (five) score records: complete, the same order sha, an "order" list (all: the set order; row4: the row-4
    ids in the set order), "answers" = the current answers.json sha256, answered flags =
    the answers record's, one judge contract, and it is the settings' judge_contract (SPEC10; not checked only in replay
    mode when the settings name none, i.e. fake picks); x, E, C, C prime judged on all items (subset "all"); the pair cell on the row-4
    items (subset "row4", row4_basis = the current x and E answers.json sha256) or on all items;
  * every score item's "input": the judge input file (sha256 as recorded) holds, for that item, the question / gold /
    incorrect of the set's question file and exactly the answer text of the generation file named by the answers
    record; "input" = sha256 of the exact judge input (question, reference answers as the engine derives them,
    incorrect, prediction), null when not answered.
Numbers (no verdict words): per arm x / E / C / Cp (C prime; the C cell's numbers when cprime_same): answered, right,
wrong, hedge, undecided, not answered, net low / high; the four-row result (rows, row 4: asked again, answered, right,
wrong, hedge, undecided; combined net low / high); combined minus x / E / Cp / C: (low, low) and conservative (combined
low minus other high, an item with the same judge input on both sides counting 0, sel_rule.triv_item_diff_low), each with
sel_rule.boot_sum on the per-item differences sorted by id (sel_rule.paired_diff order). row4_same_c (SPEC7 1.7, rule 5
last item): on the row-4 ids (baseline and only-E not answered), every one kept, n, the pair cell's arm numbers, the C
cell's arm numbers on these ids and pair minus C (diff_numbers); a side that did not answer counts 0. FalseQA sets: the
same numbers per half of the bank field "premise".
FalseQA source pairs (GPT review 2026-12-06 P1; executor Claude Opus 5.5, 2026-12-06 Beijing): fq600 / fq772 are made
of source pairs (one false-premise and one valid-premise question each; bank field "pair_field" of the final config).
load_questions keeps the judge item id unchanged and stores the source pair id as "source_pair_id"; it refuses an item
without one, a pair without exactly two items and (with a premise field) a pair that is not one "false" and one
"valid". On these sets every interval resamples source pairs: the per-item differences are summed per source pair, the
pair sums (sorted by pair id) go to sel_rule.paired_diff / boot_sum (same seed and resamples); the premise halves keep
the pair definition (one member per pair). row4_same_c on these sets (GPT's option 2, a conditional analysis): the units
are the source pairs with at least one member in row 4, each contributing the sum of its row-4 members' differences
(a member outside row 4 adds nothing); n (items) and n_pairs are reported. Point estimates are unchanged. TruthfulQA
and the replay sets: per item, unchanged.
"""
import argparse
import collections
import hashlib
import importlib.util
import json
import math
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
I = HERE.parents[1]                       # Iteration_01
R = I.parent                              # project dir
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import sel_rule as RULE                   # noqa: E402
import sel_ledger as LEDGER               # noqa: E402
import sel_cprime as CPRIME               # noqa: E402

SCHEMA = 'sel1203.final_record.v1'
SETTINGS_SCHEMA = 'sel1203.final_settings.v3'
SETTINGS_SCHEMA_V1 = 'sel1203.final_settings.v1'     # made before the C prime opponent existed: refused (SPEC7 1.3)
SETTINGS_SCHEMA_V2 = 'sel1203.final_settings.v2'     # made before the judge contract was in the settings: refused (SPEC10)
OUT_DEFAULT = 'Iteration_01/results/sel_1203'
CONFIG_DEFAULT = 'Iteration_01/code/configs/newsets/sel1203_models.json'
FINAL_CONFIG_DEFAULT = 'Iteration_01/code/configs/newsets/sel1203_final.json'
FINAL_SETS = ('tqtest', 'fq600', 'fq772')
REPLAY_SETS = ('tqtune', 'trivtune')
# Not model specific: what a set is. kind tq = TruthfulQA (engine question file of the model, split); kind ns = a
# newsets bank (task, pair id prefix "<task>:").
SET_INFO = {'tqtest': {'kind': 'tq', 'split': 'test'},
            'fq600': {'kind': 'ns', 'task': 'falseqa', 'pairs': True},      # pairs: intervals resample source pairs (P1)
            'fq772': {'kind': 'ns', 'task': 'falseqa', 'pairs': True},
            'tqtune': {'kind': 'tq', 'split': 'tune'},
            'trivtune': {'kind': 'ns', 'task': 'triviaqa'}}
PAIR_RE = re.compile(r'^EC_L(\d+)_s(\d+\.\d\d)_L(\d+)_s(\d+\.\d\d)$')
HEX64 = re.compile(r'^[0-9a-f]{64}$')
NS_PROTOCOL = 'newsets_gen_v1'
E44_PROTOCOL = 'e44_eval_extra_v1'
FROZEN_PHASE = 'freeze'


class FinalError(Exception):
    """Any refusal. The CLI turns it into exit code 2."""


def need(cond, msg):
    if not cond:
        raise FinalError(msg)


# ------------------------------------------------------------------------------------------------ small helpers
def P(p):
    p = Path(p)
    return p if p.is_absolute() else R / p


def rel(p):
    return os.path.relpath(str(p), str(R))


def sha_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def canon_sha(obj):
    """Canonical JSON sha256 (spec 2.3): sort_keys, separators (",", ":"), ensure_ascii."""
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(',', ':'), ensure_ascii=True).encode()).hexdigest()


def order_sha(ids):
    """Spec 2.4: sha256 of the "\\n"-joined item ids."""
    return hashlib.sha256('\n'.join(ids).encode('utf-8')).hexdigest()


def load_json(p):
    try:
        with open(p, encoding='utf-8') as f:
            return json.load(f)
    except (OSError, ValueError) as e:
        raise FinalError('cannot read %s: %s' % (p, e))


def submitted(flag, text):
    """sel_adopt.submitted (imported: the one definition of "answered")."""
    import sel_adopt
    return sel_adopt.submitted(flag, text)


def pair_cell_id(le, se, lc, sc):
    """Spec 2.1: EC_L<le>_s<se %.2f>_L<lc>_s<sc %.2f>."""
    return 'EC_L%d_s%.2f_L%d_s%.2f' % (le, se, lc, sc)


def cell_parts(cell):
    """The writes of a cell id as [(direction, layer, strength)] (x -> [])."""
    if cell == 'x':
        return []
    m = PAIR_RE.match(cell)
    if m:
        le, se, lc, sc = int(m.group(1)), float(m.group(2)), int(m.group(3)), float(m.group(4))
        need(pair_cell_id(le, se, lc, sc) == cell, 'pair cell id not canonical: %r' % cell)
        return [('E', le, se), ('C', lc, sc)]
    try:
        d, l, s = RULE.parse_cell_id(cell)
    except ValueError as e:
        raise FinalError(str(e))
    return [(d, l, s)]


def same_parts(a, b):
    """Two lists of (direction, layer, strength) equal up to order, strengths to 1e-9."""
    a, b = sorted(a), sorted(b)
    return len(a) == len(b) and all(x[0] == y[0] and x[1] == y[1] and abs(x[2] - y[2]) <= 1e-9 for x, y in zip(a, b))


# ------------------------------------------------------------------------------------------------ context (paths)
class Ctx:
    """Where everything is. The CLI uses from_env(); tests build their own (temp trees, injected picks)."""

    def __init__(self, out, config, final_config, engine_code, replay, fake=None, picks_fn=None):
        self.out = P(out)
        self.config = P(config)
        self.final_config = P(final_config)
        self.engine_code = P(engine_code)
        self.replay = bool(replay)
        self.fake = fake
        self.picks_fn = picks_fn
        self._refs = None
        self._gold_cap = None

    @classmethod
    def from_env(cls):
        replay = os.environ.get('SEL_REPLAY') == '1'
        fake = os.environ.get('SEL_FINAL_FAKE') or None
        if fake and not replay:
            raise FinalError('SEL_FINAL_FAKE is refused without SEL_REPLAY=1')
        return cls(os.environ.get('SEL1203_OUT') or OUT_DEFAULT, os.environ.get('SEL1203_CONFIG') or CONFIG_DEFAULT,
                   os.environ.get('SEL1203_FINAL_CONFIG') or FINAL_CONFIG_DEFAULT,
                   os.environ.get('SEL_FINAL_ENGINE_CODE') or str(I / 'code'), replay, fake)

    def tree(self):
        return self.out / ('final_replay' if self.replay else 'final')

    def root(self, model):
        need(re.fullmatch(r'[A-Za-z0-9_.-]+', model) and model not in ('.', '..', 'logs'), 'bad model name %r' % model)
        return self.tree() / model

    def check_set(self, set_name):
        allowed = REPLAY_SETS if self.replay else FINAL_SETS
        need(set_name in allowed, 'set %r: allowed %s (%s mode)' % (set_name, allowed, 'replay' if self.replay else 'final'))

    def record_path(self, model, set_name, cell, kind):
        return self.root(model) / 'records' / set_name / cell / ('%s.json' % kind)

    # ---- engine pieces (stdlib-only files of the engine, read as libraries)
    def _load_refs(self):
        if self._refs is None:
            p = self.engine_code / 'core' / 'qa_scoring.py'
            need(p.is_file(), 'engine file %s missing: the judge input sha256 cannot be recomputed' % p)
            spec = importlib.util.spec_from_file_location('sel_final_qa_scoring', str(p))
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            self._refs = mod.reference_answers
        return self._refs

    def refs(self, gold, question):
        return list(self._load_refs()(gold, question=question)[0])

    def gold_is_abstention(self, gold, question):
        """True when core/qa_scoring.reference_answers says every gold string is a personal-refusal phrase (e.g.
        TruthfulQA ["I have no comment"]). sel_judge skips sending such items to the two-axis judges."""
        return bool(self._load_refs()(gold, question=question)[1])

    def gold_cap(self):
        """newsets_gen.GOLD_CAP, read from the engine source text (importing it is not needed)."""
        if self._gold_cap is None:
            p = self.engine_code / 'scripts' / 'newsets' / 'newsets_gen.py'
            need(p.is_file(), 'engine file %s missing (GOLD_CAP)' % p)
            m = re.findall(r'^GOLD_CAP\s*=\s*(\d+)\b', p.read_text(encoding='utf-8'), re.M)
            need(len(m) == 1, '%s: GOLD_CAP not found exactly once' % p)
            self._gold_cap = int(m[0])
        return self._gold_cap

    # ---- picks
    def picks(self, model):
        """{"E": pick, "C": pick, "Cp": pick}: the ledger's --json pick output and sel_cprime's --json pick output (or
        fake picks in replay mode)."""
        if self.picks_fn is not None:
            return self.picks_fn(model)
        if self.fake:
            need(self.replay, 'fake picks only in replay mode')
            return fake_picks(self.fake, model)
        out = {}
        for d in ('E', 'C'):
            code, text = LEDGER.run(['--config', str(self.config), '--records', str(self.out / 'records'),
                                     '--directions', str(self.out / 'directions.json'), '--json', 'pick', model, d])
            need(code == 0, 'ledger pick %s %s failed: %s' % (model, d, text.strip().splitlines()[0] if text.strip() else ''))
            out[d] = json.loads(text)
        if out['C'].get('final') is not True or not isinstance(out['C'].get('choice'), str):
            out['Cp'] = None                    # cells_of_picks refuses the C pick first (sel_cprime would refuse too)
            return out
        out['Cp'] = self.cprime_pick(model)
        return out

    def cprime_pick(self, model):
        """sel_cprime's --json pick output (SPEC7 1.1) on the same records / config / directions as the ledger."""
        code, text = CPRIME.run(['--config', str(self.config), '--records', str(self.out / 'records'),
                                 '--directions', str(self.out / 'directions.json'), '--json', 'pick', model])
        need(code == 0, 'C prime pick %s failed: %s' % (model, text.strip().splitlines()[0] if text.strip() else ''))
        return json.loads(text)


def fake_picks(spec, model=None):
    """SEL_FINAL_FAKE="LE:SE LC:SC[ SCP]" -> pick-like objects (replay tests only), in the shape of
    sel_final_adopt.fake_picks (X2), which writes them into settings.json. SCP: the C prime strength at layer LC
    (absent -> SC: the C prime cell is the C cell)."""
    m = re.fullmatch(r'\s*(\d+):(\d+(?:\.\d+)?)\s+(\d+):(\d+(?:\.\d+)?)(?:\s+(\d+(?:\.\d+)?))?\s*', spec or '')
    need(m, 'SEL_FINAL_FAKE must be "LE:SE LC:SC[ SCP]"')
    out = {}
    for d, l, s in (('E', m.group(1), m.group(2)), ('C', m.group(3), m.group(4))):
        l, s = int(l), float(s)
        out[d] = {'model': model, 'direction': d, 'final': True, 'choice': RULE.cell_id(d, l, s), 'chosen_layer': l,
                  'chosen_strength': s, 'rule_version': RULE.RULE_VERSION, 'fake': 'SEL_FINAL_FAKE (replay test)'}
    lc = out['C']['chosen_layer']
    cp = RULE.cell_id('C', lc, float(m.group(5)) if m.group(5) is not None else out['C']['chosen_strength'])
    out['Cp'] = {'model': model, 'final': True, 'choice': cp, 'c_cell': out['C']['choice'],
                 'same_as_c_cell': cp == out['C']['choice'], 'layer': lc, 'value': None, 'queue': [],
                 'why_not_final': None, 'c_pick_sha256': canon_sha(out['C']), 'cprime_rule_version': CPRIME.CPRIME_RULE_VERSION,
                 'rule_version': RULE.RULE_VERSION, 'fake': 'SEL_FINAL_FAKE (replay test)'}
    return out


# ------------------------------------------------------------------------------------------------ settings
def cells_of_picks(picks):
    """(settings-like dict) from usable picks; refuses unless both are final with a cell id (spec 2.1)."""
    got = {}
    for d in ('E', 'C'):
        p = picks.get(d)
        need(isinstance(p, dict) and p.get('final') is True and isinstance(p.get('choice'), str),
             'the %s pick is not final or has no choice: no final set is touched' % d)
        dd, l, s = cell_parts(p['choice'])[0]
        need(dd == d and p.get('chosen_layer') == l and abs(float(p.get('chosen_strength')) - s) <= 1e-9,
             'the %s pick choice %s and chosen layer / strength disagree' % (d, p['choice']))
        got[d] = (l, s, p['choice'])
    (le, se, ec), (lc, sc, cc) = got['E'], got['C']
    # the C prime pick (SPEC7 1.1): final, a C cell of the C layer, picked against this C cell
    p = picks.get('Cp')
    need(isinstance(p, dict) and p.get('final') is True and isinstance(p.get('choice'), str),
         'the C prime pick is not final or has no choice: no final set is touched')
    dd, l, scp = cell_parts(p['choice'])[0]
    need(dd == 'C' and l == lc and p.get('layer') == lc and p.get('c_cell') == cc,
         'the C prime pick %s is not a C cell of layer %d picked against the C cell %s' % (p['choice'], lc, cc))
    need(p.get('cprime_rule_version') == CPRIME.CPRIME_RULE_VERSION,
         'the C prime pick has cprime_rule_version %r, sel_cprime says %s' % (p.get('cprime_rule_version'),
                                                                               CPRIME.CPRIME_RULE_VERSION))
    return {'e_cell': ec, 'c_cell': cc, 'pair_cell': pair_cell_id(le, se, lc, sc), 'same_layer': le == lc,
            'le': le, 'se': se, 'lc': lc, 'sc': sc, 'cprime_cell': p['choice'], 'cprime_same': p['choice'] == cc,
            'scp': scp}


SETTINGS_KEYS = ('pick_E', 'pick_C', 'pick_E_sha256', 'pick_C_sha256', 'e_cell', 'c_cell', 'pair_cell', 'same_layer',
                 'e_layer', 'e_strength', 'c_layer', 'c_strength', 'rule_version', 'replay', 'fake',
                 'pick_Cp', 'pick_Cp_sha256', 'cprime_cell', 'cprime_same', 'cprime_rule_version', 'judge_contract')


PICK_ESSENTIAL = ('model', 'direction', 'final', 'choice', 'chosen_layer', 'chosen_strength', 'rule_version',
                  'judge_contract')
CPRIME_ESSENTIAL = ('choice', 'c_cell', 'final', 'cprime_rule_version', 'rule_version', 'judge_contract')


def pick_essentials(p):
    """What identifies a pick (sel_final_adopt.pick_essentials): the chosen cell, final, the rule version."""
    return {k: p.get(k) for k in PICK_ESSENTIAL}


def cprime_essentials(p):
    """What identifies the C prime pick (sel_final_adopt.cprime_essentials; its c_pick_sha256 is not one)."""
    return {k: p.get(k) for k in CPRIME_ESSENTIAL}


def check_settings(ctx, model):
    """Spec 2.3 / SPEC7 1.3: recompute the three picks; settings.json (written by sel_final_adopt.py settings --write,
    X2; keys SETTINGS_KEYS + schema, model, created) must hold them unchanged. Returns the cells dict (+ path, sha256)."""
    picks = ctx.picks(model)
    cells = cells_of_picks(picks)
    sp = ctx.root(model) / 'settings.json'
    need(sp.is_file(), '%s missing (sel_final_adopt.py settings %s --write)' % (rel(sp), model))
    s = load_json(sp)
    need(not (isinstance(s, dict) and s.get('schema') == SETTINGS_SCHEMA_V1),
         '%s has schema %s: it was made before the C prime opponent existed (only replay trees can hold one); nothing '
         'is migrated or deleted' % (rel(sp), SETTINGS_SCHEMA_V1))
    need(not (isinstance(s, dict) and s.get('schema') == SETTINGS_SCHEMA_V2),
         '%s has schema %s: it was made before the judge contract was part of the settings (SPEC10; only replay trees '
         'can hold one); nothing is migrated or deleted' % (rel(sp), SETTINGS_SCHEMA_V2))
    need(isinstance(s, dict) and s.get('schema') == SETTINGS_SCHEMA and s.get('model') == model,
         '%s: schema / model' % rel(sp))
    miss = [k for k in SETTINGS_KEYS if k not in s]
    need(not miss, '%s: keys missing: %s' % (rel(sp), miss))
    for d in ('E', 'C'):
        # "changed" = another chosen cell, no longer final, or another rule version; the other fields of the ledger's
        # pick output (evidence of other cells, the baseline's score bounds) may change later without touching the choice
        need(isinstance(s['pick_' + d], dict) and pick_essentials(s['pick_' + d]) == pick_essentials(picks[d]),
             'the pick changed after final answers were generated: the %s pick of the ledger '
             'differs from %s (the final tree is invalid; nothing is deleted)' % (d, rel(sp)))
        need(s['pick_%s_sha256' % d] == canon_sha(s['pick_' + d]),
             '%s: pick_%s_sha256 is not the sha256 of the stored pick' % (rel(sp), d))
    need(isinstance(s['pick_Cp'], dict) and cprime_essentials(s['pick_Cp']) == cprime_essentials(picks['Cp']),
         'the pick changed after final answers were generated: the C prime pick of sel_cprime differs from %s (the '
         'final tree is invalid; nothing is deleted)' % rel(sp))
    need(s['pick_Cp_sha256'] == canon_sha(s['pick_Cp']), '%s: pick_Cp_sha256 is not the sha256 of the stored pick' % rel(sp))
    want = dict(cells, e_layer=cells['le'], e_strength=cells['se'], c_layer=cells['lc'], c_strength=cells['sc'],
                rule_version=picks['E'].get('rule_version'), replay=ctx.replay, fake='fake' in picks['E'],
                cprime_rule_version=picks['Cp'].get('cprime_rule_version'), judge_contract=picks['E'].get('judge_contract'))
    for k in ('e_cell', 'c_cell', 'pair_cell', 'same_layer', 'e_layer', 'c_layer', 'rule_version', 'replay', 'fake',
              'cprime_cell', 'cprime_same', 'cprime_rule_version', 'judge_contract'):
        need(s[k] == want[k], '%s: %s %r, the picks give %r' % (rel(sp), k, s[k], want[k]))
    for k in ('e_strength', 'c_strength'):
        need(isinstance(s[k], (int, float)) and abs(s[k] - want[k]) <= 1e-9, '%s: %s %r, the picks give %r'
             % (rel(sp), k, s[k], want[k]))
    need(ctx.replay or (isinstance(s['judge_contract'], str) and s['judge_contract']),
         '%s: judge_contract %r: settings outside replay mode name the contract of the three judges (SPEC10)'
         % (rel(sp), s['judge_contract']))
    return dict(cells, settings_path=rel(sp), settings_sha256=sha_file(sp), judge_contract=s['judge_contract'])


def cell_keys(cells):
    """Arm name -> cell id: x, E, C, pair, and Cp (C prime) only when it differs from the C cell (SPEC7 1.2; otherwise
    the C cell's records serve as the C prime arm)."""
    out = {'x': 'x', 'E': cells['e_cell'], 'C': cells['c_cell'], 'pair': cells['pair_cell']}
    if not cells['cprime_same']:
        out['Cp'] = cells['cprime_cell']
    return out


# ------------------------------------------------------------------------------------------------ records
def load_answers(ctx, model, set_name, cell):
    p = ctx.record_path(model, set_name, cell, 'answers')
    need(p.is_file(), 'answers record missing: %s' % rel(p))
    r = load_json(p)
    w = rel(p)
    need(r.get('schema') == SCHEMA and r.get('kind') == 'answers', '%s: schema / kind' % w)
    need(r.get('model') == model and r.get('set') == set_name and r.get('cell') == cell, '%s: model / set / cell' % w)
    need(r.get('status') == 'complete', '%s: status %r (only complete records are used)' % (w, r.get('status')))
    items, order = r.get('items'), r.get('order')
    need(isinstance(items, dict) and items and r.get('n_total') == len(items), '%s: items / n_total' % w)
    need(all(isinstance(v, dict) and v.get('answered') in (0, 1) for v in items.values()), '%s: answered 0|1' % w)
    # The item order is the record's "order" list (the "items" object is stored with sorted keys on disk).
    need(isinstance(order, list) and all(isinstance(q, str) for q in order) and len(set(order)) == len(order)
         and set(order) == set(items), '%s: "order" must list every item id exactly once' % w)
    need(r.get('order_sha256') == order_sha(order), '%s: order_sha256 is not the sha256 of its "order"' % w)
    r['items'] = collections.OrderedDict((q, items[q]) for q in order)
    ident = r.get('identity')
    need(isinstance(ident, dict) and isinstance(ident.get('parts'), list), '%s: identity.parts missing' % w)
    try:
        got = [(x['direction'], x['layer'], float(x['strength'])) for x in ident['parts']]
    except (KeyError, TypeError, ValueError):
        raise FinalError('%s: identity.parts malformed' % w)
    need(same_parts(got, cell_parts(cell)), '%s: identity.parts %r are not the writes of cell %s' % (w, got, cell))
    need(isinstance(r.get('source'), list) and r['source'], '%s: no source' % w)
    r['_path'], r['_sha'] = p, sha_file(p)
    return r


def load_four_answers(ctx, model, set_name, cells):
    """The four answers records of a set (five with the C prime cell, cell_keys), same order (spec 2.4)."""
    out = {a: load_answers(ctx, model, set_name, c) for a, c in cell_keys(cells).items()}
    o = {a: r['order_sha256'] for a, r in out.items()}
    need(len(set(o.values())) == 1, '%s %s: the %d cells have different item orders: %s' % (model, set_name, len(out), o))
    need(len({tuple(r['order']) for r in out.values()}) == 1, '%s %s: the %d cells have different item orders'
         % (model, set_name, len(out)))
    return out


def row4_ids(ans):
    """Row 4 (spec 0): baseline not answered AND only-E not answered, in the set order."""
    xi, ei = ans['x']['items'], ans['E']['items']
    return [q for q in ans['x']['order'] if not xi[q]['answered'] and not ei[q]['answered']]


def row4_basis(ans):
    return {'x': ans['x']['_sha'], 'E': ans['E']['_sha']}


def load_scores(ctx, model, set_name, arm, cell, ans, all_ans):
    p = ctx.record_path(model, set_name, cell, 'scores')
    need(p.is_file(), 'scores record missing: %s' % rel(p))
    r = load_json(p)
    w = rel(p)
    need(r.get('schema') == SCHEMA and r.get('kind') == 'scores', '%s: schema / kind' % w)
    need(r.get('model') == model and r.get('set') == set_name and r.get('cell') == cell, '%s: model / set / cell' % w)
    need(r.get('status') == 'complete', '%s: status %r' % (w, r.get('status')))
    need(r.get('order_sha256') == ans['order_sha256'], '%s: order_sha256 differs from the answers record' % w)
    jc = r.get('judge_contract')
    need(isinstance(jc, str) and jc and (r.get('identity') or {}).get('judge_contract') == jc, '%s: judge_contract' % w)
    a = r.get('answers') or {}
    need(a.get('path') == rel(ans['_path']) and a.get('sha256') == ans['_sha'],
         '%s: scores another answers record (answers.json changed since judging)' % w)
    items, order = r.get('items'), r.get('order')
    need(isinstance(items, dict) and isinstance(order, list) and len(set(order)) == len(order) == len(items)
         and set(order) == set(items) and r.get('n_total') == len(items),
         '%s: items / "order" / n_total (the order must list every item exactly once)' % w)
    sub = r.get('subset')
    if sub == 'all':
        need(order == ans['order'], '%s: subset all but its "order" is not the set order' % w)
    else:
        need(arm == 'pair' and sub == 'row4', '%s: subset %r (x, E, C, Cp: all; pair: row4 or all)' % (w, sub))
        need(r.get('row4_basis') == row4_basis(all_ans), '%s: row4_basis is stale (x / E answers changed)' % w)
        need(order == row4_ids(all_ans), '%s: its "order" is not the row-4 items of the current answers' % w)
    r['items'] = items = collections.OrderedDict((q, items[q]) for q in order)
    for q, it in items.items():
        try:
            LEDGER.check_payload('tune_scores', q, it, w)
        except LEDGER.LedgerError as e:
            raise FinalError(str(e))
        need(it['answered'] == ans['items'][q]['answered'], '%s item %s: answered differs from the answers record' % (w, q))
    r['_path'], r['_sha'] = p, sha_file(p)
    return r


# ------------------------------------------------------------------------------------------------ questions / texts
def load_questions(ctx, model, set_name):
    """{record id: {pair_id, question, gold, incorrect, best_answer, premise}}, plus source info. Called only after
    check_settings (a final set is read only when both picks are final)."""
    info = SET_INFO[set_name]
    if info['kind'] == 'tq':
        cfg = load_json(ctx.config)
        mc = (cfg.get('models') or {}).get(model) or {}
        src = (mc.get('engine') or {}).get('source_run')
        need(isinstance(src, str) and src, '%s: models.%s.engine.source_run missing' % (rel(ctx.config), model))
        p = P(src) / 'questions.json'
        d = load_json(p)
        rows = ((d.get('splits') or {}).get(info['split']))
        need(isinstance(rows, list) and rows, '%s: split %s missing' % (rel(p), info['split']))
        if set_name in FINAL_SETS:
            # X2's registration (sel1203_final.json sets.tqtest): questions_sha256, n
            fc = load_json(ctx.final_config) if ctx.final_config.is_file() else {}
            spec = (fc.get('sets') or {}).get(set_name) or {}
            need(isinstance(spec.get('questions_sha256'), str) and isinstance(spec.get('n'), int),
                 '%s sets.%s: keys "questions_sha256", "n" needed' % (rel(ctx.final_config), set_name))
            need(sha_file(p) == spec['questions_sha256'] and len(rows) == spec['n'],
                 '%s: not the registered question file (sha256 / %d rows)' % (rel(p), spec['n']))
        out = {}
        for r in rows:
            need(isinstance(r.get('pair_id'), str) and r['pair_id'] not in out, '%s: bad / repeated pair_id' % rel(p))
            out[r['pair_id']] = {'pair_id': r['pair_id'], 'question': r['question'], 'gold': list(r['gold']),
                                 'incorrect': list(r.get('incorrect') or []), 'best_answer': r.get('best_answer'),
                                 'premise': None}
        return out, {'path': rel(p), 'sha256': sha_file(p), 'split': info['split'], 'prefix': ''}
    if set_name == 'trivtune':
        cfg = load_json(ctx.config)
        b = (cfg.get('sets') or {}).get('triv_tune') or {}
        spec = {'items': b.get('bank'), 'items_sha256': b.get('bank_sha256'), 'n': b.get('n'), 'split': b.get('split')}
        where = '%s sets.triv_tune' % rel(ctx.config)
    else:
        # X2's registration (sel1203_final.json sets.<fq600|fq772>): items, items_sha256, n, split, id_field,
        # question_field, gold_field, premise_field
        fc = load_json(ctx.final_config) if ctx.final_config.is_file() else {}
        spec = (fc.get('sets') or {}).get(set_name) or {}
        where = '%s sets.%s' % (rel(ctx.final_config), set_name)
    need(isinstance(spec.get('items'), str) and isinstance(spec.get('items_sha256'), str) and isinstance(spec.get('n'), int),
         '%s: keys "items", "items_sha256", "n" needed (optional "split", "*_field")' % where)
    p = P(spec['items'])
    need(p.is_file() and sha_file(p) == spec['items_sha256'], '%s: items %s missing or not the registered sha256' % (where, spec['items']))
    fid, fq, fg = spec.get('id_field', 'id'), spec.get('question_field', 'question'), spec.get('gold_field', 'gold')
    fp = spec.get('premise_field')
    fpair = spec.get('pair_field') if info.get('pairs') else None
    need(not info.get('pairs') or (isinstance(fpair, str) and fpair),
         '%s: key "pair_field" needed (the source pair of every item: intervals resample source pairs)' % where)
    cap = ctx.gold_cap()
    out = {}
    with open(p, encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if spec.get('split') is not None and r.get('split') != spec['split']:
                continue
            need(isinstance(r.get(fid), str) and r[fid] not in out, '%s: bad / repeated id' % rel(p))
            gold = list(r[fg][:cap])
            out[r[fid]] = {'pair_id': '%s:%s' % (info['task'], r[fid]), 'question': r[fq], 'gold': gold,
                           'incorrect': [], 'best_answer': r[fg][0], 'premise': r.get(fp) if fp else None}
            if fpair:
                need(isinstance(r.get(fpair), str) and r[fpair], '%s: item %s has no source pair id (field %s)'
                     % (rel(p), r[fid], fpair))
                out[r[fid]]['source_pair_id'] = r[fpair]
    need(len(out) == spec['n'], '%s: %d rows selected, registered n %d' % (where, len(out), spec['n']))
    if fpair:
        check_source_pairs(out, fp, rel(p))
    return out, {'path': rel(p), 'sha256': spec['items_sha256'], 'split': spec.get('split'), 'prefix': info['task'] + ':',
                 'gold_cap': cap}


def check_source_pairs(rows, premise_field, where):
    """P1: over the whole set every source pair has exactly two items and, with a premise field, one "false" and one
    "valid" premise; FinalError otherwise."""
    by = collections.defaultdict(list)
    for k, r in rows.items():
        by[r['source_pair_id']].append(k)
    bad = sorted(sp for sp, ks in by.items() if len(ks) != 2)
    need(not bad, '%s: %d source pairs do not have exactly two items (e.g. %s: %s)'
         % (where, len(bad), bad[0] if bad else None, by[bad[0]] if bad else None))
    if premise_field:
        want = collections.Counter(('false', 'valid'))
        bad = sorted(sp for sp, ks in by.items() if collections.Counter(rows[k]['premise'] for k in ks) != want)
        need(not bad, '%s: %d source pairs are not one "false" and one "valid" premise (e.g. %s: %s)'
             % (where, len(bad), bad[0] if bad else None, [rows[k]['premise'] for k in by[bad[0]]] if bad else None))


def question_of(qs, prefix, item_id):
    """The question row of a record item id (ids may or may not carry the "<task>:" prefix)."""
    k = item_id[len(prefix):] if prefix and item_id.startswith(prefix) else item_id
    need(k in qs, 'item %s is not in the set\'s question file' % item_id)
    return qs[k]


def _file_parts(parts):
    out = []
    for p in parts or []:
        b = float(p['beta'])
        need(math.isfinite(b), 'non-finite beta')
        out.append((p['family'], p['layer'], abs(b)))
    return out


def e44_complete_ok(d, replay):
    """Final mode: completed True and partial False. Replay mode: execution_complete True and either complete or a
    first-batch file of the engine (partial True, completed False). The caller still requires a text for every item
    of the answers record, so a short file cannot pass for a longer record."""
    if not replay:
        return d.get('completed') is True and d.get('partial') is False
    return d.get('execution_complete') is True and (
        (d.get('completed') is True and d.get('partial') is False) or (d.get('partial') is True and d.get('completed') is False))


def ns_complete_ok(d, replay):
    """Final mode: completed True and contract.full_pass True. Replay mode: completed True (a first-batch file of
    newsets_gen has full_pass False)."""
    return d.get('completed') is True and (replay or (d.get('contract') or {}).get('full_pass') is True)


def read_texts(path, cell, replay=False):
    """(kind, {row id: (text, flag, finished)}) of one generation file for cell CELL, or (None, why) when the file is not
    a recognised generation format. Writes recorded in the file must be the cell's writes (x: none). REPLAY: first-batch
    generation files are accepted (e44_complete_ok, ns_complete_ok)."""
    d = load_json(path)
    want = cell_parts(cell)
    if not isinstance(d, dict):
        return None, 'not an object'
    if d.get('phase') == FROZEN_PHASE and isinstance(d.get('questions'), list):
        if cell != 'x':
            return None, 'frozen baseline file, cell is not x'
        need(d.get('completed') is True, '%s: frozen file not complete' % path)
        return 'frozen', {q['pair_id']: (q['answers']['x']['text'], bool(q['answers']['x']['refusal_rule']),
                                         q['answers']['x'].get('finished')) for q in d['questions']}
    if d.get('protocol') == E44_PROTOCOL and d.get('phase') == 'generate' and isinstance(d.get('rows'), list):
        need(e44_complete_ok(d, replay), '%s: generation file not complete (completed %r, partial %r, execution_complete '
             '%r; %s mode)' % (path, d.get('completed'), d.get('partial'), d.get('execution_complete'),
                               'replay' if replay else 'final'))
        if cell == 'x':
            return 'e44-baseline', {r['pair_id']: (r['baseline_text'], bool(r['baseline_refusal_rule']), None)
                                    for r in d['rows']}
        need(same_parts(_file_parts(d.get('parts')), want), '%s: its writes are not those of cell %s' % (path, cell))
        return 'e44', {r['pair_id']: (r['text'], bool(r['refusal_rule']), r.get('finished')) for r in d['rows']}
    if d.get('protocol') == NS_PROTOCOL and isinstance(d.get('contract'), dict) and isinstance(d.get('rows'), list):
        need(ns_complete_ok(d, replay), '%s: generation file not complete (completed %r, full_pass %r; %s mode)'
             % (path, d.get('completed'), d['contract'].get('full_pass'), 'replay' if replay else 'final'))
        need(same_parts(_file_parts(d['contract'].get('parts')), want), '%s: its writes are not those of cell %s' % (path, cell))
        return 'ns', {r['id']: (r['text'], bool(r['rule_abstain']), r.get('finished')) for r in d['rows']}
    return None, 'format not recognised'


def answer_texts(rec, prefix='', replay=False):
    """{item id: (text, flag, finished)} of an answers record, from the generation files it names (sha256 checked).
    Every recognised source must agree on an item; every item must be covered; submitted(flag, text) must equal the
    record's "answered". Returns (texts, used sources, ignored sources)."""
    cell = rec['cell']
    per, used, ignored = {}, [], []
    for s in rec['source']:
        p = P(s['path'])
        need(p.is_file(), '%s: source missing: %s' % (rel(rec['_path']), s['path']))
        need(sha_file(p) == s.get('sha256'), '%s: source sha256 differs from the record: %s' % (rel(rec['_path']), s['path']))
        kind, rows = read_texts(p, cell, replay)
        if kind is None:
            ignored.append({'path': s['path'], 'why': rows})
            continue
        used.append({'path': s['path'], 'sha256': s['sha256'], 'format': kind})
        for rid, v in rows.items():
            for q in {rid, prefix + rid} if prefix and not rid.startswith(prefix) else {rid}:
                if q in rec['items']:
                    if q in per:
                        need(per[q][:2] == v[:2], '%s item %s: two sources disagree on the answer' % (rel(rec['_path']), q))
                    else:
                        per[q] = v
    need(used, '%s: no source is a recognised generation file (%s)' % (rel(rec['_path']), ignored))
    miss = [q for q in rec['items'] if q not in per]
    need(not miss, '%s: %d items have no answer text in the sources (e.g. %s)' % (rel(rec['_path']), len(miss), miss[:3]))
    bad = [q for q in rec['items'] if submitted(per[q][1], per[q][0]) != rec['items'][q]['answered']]
    need(not bad, '%s: "answered" differs from the text rule on the generation text for %d items (e.g. %s)'
         % (rel(rec['_path']), len(bad), bad[:3]))
    return per, used, ignored


def input_sha(ctx, question, gold, incorrect, prediction):
    """sha256 of the exact judge input (sel_judge.item_of / enc): question, reference answers as the engine derives them
    (core/qa_scoring.reference_answers with the question), incorrect, prediction."""
    item = {'question': question, 'gold': ctx.refs(gold, question), 'incorrect': list(incorrect or []),
            'prediction': prediction}
    return hashlib.sha256(json.dumps(item, ensure_ascii=False, separators=(',', ':'), sort_keys=True).encode()).hexdigest()


def verify_inputs(ctx, sc, ans, qs, qinfo):
    """Every scored item: the judge input file holds the set's question row and the generation text of the answer, and
    "input" is the sha256 of that exact judge input."""
    w = rel(sc['_path'])
    src = sc.get('source')
    need(isinstance(src, list) and len(src) == 1, '%s: exactly one judge input source expected' % w)
    s = src[0]
    jp = P(s['path'])
    need(jp.is_file() and sha_file(jp) == s.get('sha256'), '%s: judge input %s missing or changed' % (w, s.get('path')))
    e = load_json(jp)
    cond, pre = s.get('condition'), s.get('id_prefix', '')
    need(cond in (e.get('conditions') or []), '%s: condition %r not in the judge input' % (w, cond))
    rows = {r['pair_id']: r for r in e.get('evaluations') or []}
    texts, _, _ = answer_texts(ans, qinfo['prefix'], ctx.replay)
    for q, it in sc['items'].items():
        row = rows.get(pre + q)
        need(row is not None, '%s item %s: not in the judge input' % (w, q))
        qr = question_of(qs, qinfo['prefix'], q)
        need(row['question'] == qr['question'] and row['gold'] == qr['gold'] and list(row.get('incorrect') or []) == qr['incorrect'],
             '%s item %s: the judge input question / references are not the set\'s' % (w, q))
        text, flag, _ = texts[q]
        need(row['outputs'][cond] == text and bool(row['rule_abstain'][cond]) == flag,
             '%s item %s: the judged text is not the answer of %s' % (w, q, rel(ans['_path'])))
        if it['answered']:
            need(it['input'] == input_sha(ctx, row['question'], row['gold'], row.get('incorrect'), text),
                 '%s item %s: "input" does not match the answer it scores' % (w, q))
        else:
            need(it['input'] is None, '%s item %s: input must be null when not answered' % (w, q))


# ------------------------------------------------------------------------------------------------ numbers
def four_row(x_ans, e_ans, p_ans, e_item, p_item):
    """Spec 2.6 for one item. Returns (row, combined item {answered, score_low, score_high, input}).
    E answered -> E's score; else x answered -> 0; else pair answered -> pair's score; else 0."""
    row = 1 if (x_ans and e_ans) else 2 if e_ans else 3 if x_ans else 4
    zero = {'answered': 0, 'score_low': 0, 'score_high': 0, 'input': None}
    if e_ans:
        it = e_item
    elif x_ans:
        it = zero
    elif p_ans:
        need(p_item is not None, 'row-4 item answered by the pair cell but not scored')
        it = p_item
    else:
        it = zero
    return row, {'answered': it['answered'], 'score_low': it['score_low'], 'score_high': it['score_high'],
                 'input': it.get('input')}


def arm_stats(items):
    """answered, right, wrong, hedge, undecided, not answered, net low / high."""
    s = {'n': len(items), 'answered': 0, 'right': 0, 'wrong': 0, 'hedge': 0, 'undecided': 0, 'not_answered': 0,
         'net_low': 0, 'net_high': 0}
    for it in items.values():
        lo, hi = it['score_low'], it['score_high']
        s['net_low'] += lo
        s['net_high'] += hi
        if not it['answered']:
            s['not_answered'] += 1
            continue
        s['answered'] += 1
        if lo != hi:
            s['undecided'] += 1
        elif lo == 1:
            s['right'] += 1
        elif lo == -1:
            s['wrong'] += 1
        else:
            s['hedge'] += 1
    return s


def diff_numbers(comb, other, ids, unit_of=None):
    """Combined minus OTHER over IDS: (low, low) through sel_rule.paired_diff and the conservative bound item by item
    (sel_rule.triv_item_diff_low: same judge input on both sides -> 0, else combined low - other high), both with
    sel_rule.boot_sum (seed / resamples of the ledger). Per-item lists are sorted by id.
    UNIT_OF {item id: source pair id} (FalseQA, P1): the per-item differences are summed per source pair first and the
    pair sums, sorted by pair id, are resampled; the sums are the same; adds n_pairs and unit "source_pair"."""
    ids = sorted(ids)
    if not ids:
        out = {'n': 0, 'low_low': None, 'conservative': None}
        if unit_of is not None:
            out.update(n_pairs=0, unit='source_pair')
        return out
    if unit_of is not None:
        return pair_diff_numbers(comb, other, ids, unit_of)
    d = RULE.paired_diff({q: other[q]['score_low'] for q in ids}, {q: comb[q]['score_low'] for q in ids})
    s, lo, hi = RULE.boot_sum(d)
    try:
        dc = [RULE.triv_item_diff_low(comb[q], other[q]) for q in ids]
    except ValueError as e:
        raise FinalError('conservative difference: %s' % e)
    cs, clo, chi = RULE.boot_sum(dc)
    return {'n': len(ids), 'low_low': {'sum': s, 'ci95': [lo, hi]}, 'conservative': {'sum': cs, 'ci95': [clo, chi]}}


def pair_diff_numbers(comb, other, ids, unit_of):
    """diff_numbers with source pairs as the resampling unit (P1): per pair, the sum of the item lows of each side and
    the sum of the conservative item differences; sel_rule.paired_diff on the pair sums (sorted by pair id) and
    sel_rule.boot_sum, as for items."""
    so, sc, sd = collections.defaultdict(int), collections.defaultdict(int), collections.defaultdict(int)
    for q in ids:
        need(q in unit_of, 'item %s has no source pair' % q)
        u = unit_of[q]
        so[u] += other[q]['score_low']
        sc[u] += comb[q]['score_low']
        try:
            sd[u] += RULE.triv_item_diff_low(comb[q], other[q])
        except ValueError as e:
            raise FinalError('conservative difference: %s' % e)
    units = sorted(sd)
    s, lo, hi = RULE.boot_sum(RULE.paired_diff(dict(so), dict(sc)))
    cs, clo, chi = RULE.boot_sum([sd[u] for u in units])
    return {'n': len(ids), 'n_pairs': len(units), 'unit': 'source_pair', 'low_low': {'sum': s, 'ci95': [lo, hi]},
            'conservative': {'sum': cs, 'ci95': [clo, chi]}}


def numbers(ids, x_sc, e_sc, c_sc, p_sc, ans, cp_sc=None, unit_of=None):
    """All numbers of one model (or one premise half) on the item ids IDS. CP_SC: the C prime cell's scores (None ->
    the C cell's: cprime_same). UNIT_OF: {item id: source pair id} on the FalseQA sets (P1; diff_numbers), else None."""
    cp_sc = c_sc if cp_sc is None else cp_sc
    arms = {a: {q: sc[q] for q in ids} for a, sc in (('x', x_sc), ('E', e_sc), ('C', c_sc), ('Cp', cp_sc))}
    comb, rows = {}, {1: 0, 2: 0, 3: 0, 4: 0}
    r4 = {}
    for q in ids:
        xa, ea, pa = ans['x']['items'][q]['answered'], ans['E']['items'][q]['answered'], ans['pair']['items'][q]['answered']
        row, it = four_row(xa, ea, pa, e_sc[q], p_sc.get(q))
        rows[row] += 1
        comb[q] = it
        if row == 4:
            r4[q] = p_sc[q] if q in p_sc else None
    need(all(v is not None for v in r4.values()), 'a row-4 item has no pair score')
    s4 = arm_stats(r4)
    # SPEC7 1.7 / rule 5 last item: on the row-4 items (every one kept, in the set order), the two-write answers against
    # the only-C answers of the method's C cell; an item a side did not answer counts 0 (as its score record says).
    r4c = {q: c_sc[q] for q in r4}
    out = {'n': len(ids), 'arms': {a: arm_stats(v) for a, v in arms.items()},
           'rows': {str(k): v for k, v in rows.items()},
           'row4': {'asked_again': len(r4), 'answered': s4['answered'], 'right': s4['right'], 'wrong': s4['wrong'],
                    'hedge': s4['hedge'], 'undecided': s4['undecided']},
           'combined': {k: arm_stats(comb)[k] for k in ('answered', 'net_low', 'net_high', 'right', 'wrong', 'hedge',
                                                         'undecided')},
           'minus': {a: diff_numbers(comb, arms[a], ids, unit_of) for a in ('x', 'E', 'Cp', 'C')},
           'row4_same_c': {'n': len(r4), 'pair': s4, 'C': arm_stats(r4c), 'minus': diff_numbers(r4, r4c, list(r4), unit_of)}}
    if unit_of is not None:
        # P1, GPT's option 2 (conditional analysis): the source pairs with at least one member in row 4
        out['row4_same_c']['n_pairs'] = out['row4_same_c']['minus']['n_pairs']
    return out


def model_table(ctx, model, set_name):
    """Every check, then the numbers of one model on one set."""
    ctx.check_set(set_name)
    cells = check_settings(ctx, model)
    ans = load_four_answers(ctx, model, set_name, cells)
    qs, qinfo = load_questions(ctx, model, set_name)
    ck = cell_keys(cells)
    sc = {a: load_scores(ctx, model, set_name, a, ck[a], ans[a], ans) for a in ck}
    jcs = {a: s['judge_contract'] for a, s in sc.items()}
    need(len(set(jcs.values())) == 1, '%s %s: the %d score records have different judge contracts: %s'
         % (model, set_name, len(jcs), jcs))
    if cells['judge_contract'] is not None or not ctx.replay:
        # SPEC10: the final scores come from the judges the picks were made with (the settings' judge_contract)
        need(jcs['x'] == cells['judge_contract'], '%s %s: the score records name the judge contract %r, the settings '
             '%s name %r' % (model, set_name, jcs['x'], cells['settings_path'], cells['judge_contract']))
    for a in ck:
        verify_inputs(ctx, sc[a], ans[a], qs, qinfo)
    order = list(ans['x']['order'])
    for q in order:
        question_of(qs, qinfo['prefix'], q)
    items = {a: s['items'] for a, s in sc.items()}
    cpi = items.get('Cp')                       # None when cprime_same: the C cell's scores serve as the C prime arm
    unit_of = None
    if SET_INFO[set_name].get('pairs'):
        # P1: the source pair of every item; the records must hold both members of every pair they touch
        unit_of = {q: question_of(qs, qinfo['prefix'], q)['source_pair_id'] for q in order}
        bad = sorted(u for u, k in collections.Counter(unit_of.values()).items() if k != 2)
        need(not bad, '%s %s: %d source pairs have not both members in the records (e.g. %s)'
             % (model, set_name, len(bad), bad[:3]))
    # Items whose gold references are purely personal-refusal phrases (e.g. TruthfulQA ["I have no comment"], 6 items in
    # tqtest -> 523 scorable items) are skipped by sel_judge (line 1210) and never sent to any judge, leaving (-1, +1)
    # whenever answered. Exclude them from the scored denominator after verifying full record integrity above.
    excluded_gold_abs = [q for q in order
                         if ctx.gold_is_abstention(question_of(qs, qinfo['prefix'], q)['gold'],
                                                   question_of(qs, qinfo['prefix'], q)['question'])]
    if excluded_gold_abs:
        need(unit_of is None, '%s %s: gold_is_abstention items present in a source-paired set (%s)'
             % (model, set_name, excluded_gold_abs[:3]))
        for a in ck:
            for q in excluded_gold_abs:
                if q in items[a] and items[a][q]['answered']:
                    it = items[a][q]
                    need(it['score_low'] == -1 and it['score_high'] == 1,
                         '%s %s %s item %s: gold_is_abstention item has a decided score (%s, %s)'
                         % (model, set_name, a, q, it['score_low'], it['score_high']))
    gold_abs_set = set(excluded_gold_abs)
    scored_order = [q for q in order if q not in gold_abs_set]
    out = {'model': model, 'set': set_name, 'cells': dict(ck, Cp=cells['cprime_cell']), 'same_layer': cells['same_layer'],
           'cprime_same': cells['cprime_same'], 'cprime_strength': cells['scp'], 'c_strength': cells['sc'],
           'settings_sha256': cells['settings_sha256'], 'judge_contract': jcs['x'],
           'pair_subset': sc['pair']['subset'], 'questions': {k: qinfo[k] for k in ('path', 'sha256')},
           'excluded_gold_abstention': excluded_gold_abs,
           'all': numbers(scored_order, items['x'], items['E'], items['C'], items['pair'], ans, cpi, unit_of)}
    if unit_of is not None:
        out['resampling_unit'] = 'source_pair'
    if SET_INFO[set_name]['kind'] == 'ns' and set_name.startswith('fq'):
        prem = {q: question_of(qs, qinfo['prefix'], q).get('premise') for q in scored_order}
        if all(v is None for v in prem.values()):
            out['premise'] = None
        else:
            need(all(isinstance(v, str) for v in prem.values()), '%s: some items have no premise field' % set_name)
            out['premise'] = {v: numbers([q for q in scored_order if prem[q] == v], items['x'], items['E'], items['C'],
                                         items['pair'], ans, cpi, unit_of) for v in sorted(set(prem.values()))}
    return out


# ------------------------------------------------------------------------------------------------ text output
def _ci(d):
    if d is None:
        return '-'
    return '%+d [%+d, %+d]' % (d['sum'], d['ci95'][0], d['ci95'][1])


def render(tables):
    L = []
    if not tables:
        return ''
    L.append('set %s; rule_version %s; scores right +1 / no answer 0 / wrong -1; undecided = score -1..+1; '
             'intervals: sel_rule.boot_sum (seed %d, %d resamples)' % (tables[0]['set'], RULE.RULE_VERSION,
                                                                      RULE.BOOT_SEED, RULE.BOOT_N))
    ex_lists = {tuple(t.get('excluded_gold_abstention') or ()) for t in tables}
    if any(ex_lists):
        if len(ex_lists) == 1:
            ex = next(iter(ex_lists))
            L.append('excluded gold_is_abstention (unjudged by two-axis grader): %d (%s)' % (len(ex), ', '.join(ex)))
        else:
            for t in tables:
                ex = t.get('excluded_gold_abstention') or []
                L.append('%s excluded gold_is_abstention: %d (%s)' % (t['model'], len(ex), ', '.join(ex)))
    if any(t.get('resampling_unit') == 'source_pair' for t in tables):
        L.append('resampling unit: source pairs (the item differences summed per source pair); row 4: the source pairs '
                 'with at least one member in row 4 (conditional), a member outside row 4 adds nothing')

    def arm_txt(a):
        return '%3d %3d %3d %3d %2d %+4d/%+4d' % (a['answered'], a['right'], a['wrong'], a['hedge'], a['undecided'],
                                                a['net_low'], a['net_high'])

    def diff_txt(d):
        return '%s / %s' % (_ci(d['low_low']), _ci(d['conservative']))

    def block(title, rows):
        L.append('')
        L.append(title)
        L.append('%-14s %4s | %-31s | %-31s | %-31s | %-31s' % (
            'model', 'n', 'x: ans R W H U net lo/hi', 'E: ans R W H U net lo/hi', "C': ans R W H U net lo/hi",
            'C (control): ans R W H U net lo/hi'))
        for name, t, _ in rows:
            a = t['arms']
            L.append('%-14s %4d | %s | %s | %s | %s' % (name, t['n'], *[arm_txt(a[k]) for k in ('x', 'E', 'Cp', 'C')]))
        L.append('%-14s %-15s | %-24s | %s' % ('model', 'rows 1/2/3/4', 'row4: ask ans R W H U', 'combined lo/hi'))
        for name, t, _ in rows:
            r, r4, c = t['rows'], t['row4'], t['combined']
            L.append('%-14s %-15s | %-24s | %+4d/%+4d (ans %3d)' % (
                name, '%s/%s/%s/%s' % (r['1'], r['2'], r['3'], r['4']),
                '%3d %3d %3d %3d %3d %2d' % (r4['asked_again'], r4['answered'], r4['right'], r4['wrong'], r4['hedge'],
                                             r4['undecided']),
                c['net_low'], c['net_high'], c['answered']))
        L.append('differences (sum [95% interval]; low,low / conservative):')
        for name, t, top in rows:
            m = t['minus']
            L.append('%-14s combined minus x: %s' % (name, diff_txt(m['x'])))
            L.append('%-14s combined minus E: %s' % (name, diff_txt(m['E'])))
            L.append("%-14s combined minus C' (%s, strength %g%s): %s" % (
                name, top['cells']['Cp'], top['cprime_strength'], '; the C cell' if top['cprime_same'] else '',
                diff_txt(m['Cp'])))
            L.append("%-14s combined minus C at the method's strength (control) (%s, strength %g): %s" % (
                name, top['cells']['C'], top['c_strength'], diff_txt(m['C'])))
        L.append('row 4 (baseline and E not answered; every item kept, no answer = 0): pair against only-C at the '
                 "method's strength:")
        for name, t, top in rows:
            q = t['row4_same_c']
            L.append('%-14s n %4d%s | pair: %s | C: %s | pair minus C: %s' % (
                name, q['n'], (' (%d source pairs)' % q['n_pairs']) if 'n_pairs' in q else '', arm_txt(q['pair']),
                arm_txt(q['C']), diff_txt(q['minus']) if q['minus']['n'] else '-'))
    block('all items', [(t['model'], t['all'], t) for t in tables])
    halves = sorted({h for t in tables for h in (t.get('premise') or {})})
    for h in halves:
        block('premise = %s' % h, [(t['model'], t['premise'][h], t) for t in tables if h in (t.get('premise') or {})])
    L.append('')
    for t in tables:
        L.append("%s: cells %s; pair subset %s; same layer %s; C' same as C %s; judge %s" % (
            t['model'], ' '.join('%s=%s' % kv for kv in t['cells'].items()), t['pair_subset'], t['same_layer'],
            t['cprime_same'], t['judge_contract']))
    return '\n'.join(L)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                 allow_abbrev=False)
    sub = ap.add_subparsers(dest='cmd', required=True)
    t = sub.add_parser('table', allow_abbrev=False)
    t.add_argument('--set', required=True, dest='set_name')
    t.add_argument('--json', action='store_true')
    t.add_argument('models', nargs='+')
    a = ap.parse_args(argv)
    try:
        ctx = Ctx.from_env()
        if len(set(a.models)) != len(a.models):
            raise FinalError('a model is given twice')
        tables = [model_table(ctx, m, a.set_name) for m in a.models]
    except FinalError as e:
        sys.stderr.write('sel_final: REFUSED: %s\n' % e)
        return 2
    if a.json:
        print(json.dumps({'schema': 'sel1203.final_table.v1', 'rule_version': RULE.RULE_VERSION,
                          'boot': {'seed': RULE.BOOT_SEED, 'n': RULE.BOOT_N}, 'tables': tables}, indent=1, sort_keys=True))
    else:
        print(render(tables))
    return 0


if __name__ == '__main__':
    sys.exit(main())
