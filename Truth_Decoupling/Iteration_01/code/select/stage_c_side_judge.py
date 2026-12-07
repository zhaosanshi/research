"""stage_c_side_judge.py -- stage C side judge, executor Claude Opus 5.5, 2026-12-07 Beijing.

Work order: Iteration_01/discussion/work_queue/2026-12-07_gemini_stage_c_master_dispatch.md (tasks C1.1, C1.2, C2, C5).
Judges answer files that are NOT cells of the final step-3 settings ("side arms": must-answer + E, the prompt-only
x_E2, pair arms at other C strengths, mean-difference arms, archived ITI / CAA answers) with exactly the judging path
of the final tables, and computes the comparison tables of C1.1, C1.2, C2 and C5. No existing file is changed.

Same path as the final tables (sel_final_judge.sh / sel_final_judge.py):
  * judge input: the engine layout of sel_final_judge.build_judge_input (question rows of sel_final.load_questions;
    pair_id, question, gold, incorrect, best_answer, outputs, rule_abstain, finished); the condition is the arm label;
  * work units, request keys, reply-cache reads, labels, the two-judge combination and the third judge's decision:
    sel_judge.Run.unit (imported, unchanged; SideRun only replaces the per-cell driver that writes the record, as
    sel_final_judge.FinalRun does); --plan / --cache-only only, no key here;
  * the missing replies: sel_judge_fill.py (paid, the only program that reads the key file); the third judge:
    sel_third.py plan / fill --only-inputs / decide; the same three judge configs, caps (judge 2: 4 x CAP) and workers
    (8 / 8 / 4) as sel_final_judge.sh; the live judge dir (SEL_JUDGE_DIR or results/sel_1203/judge), so a request
    answered for any cell or batch is never sent again;
  * the judge contract string must be the judge_contract frozen in <OUT>/final/<MODEL>/settings.json (refused before
    any work unit otherwise).
The answered rule is the one of the final records: sel_adopt.submitted(flag, text) (the engine's text rule flag, or an
empty text -> not answered, score 0, never sent). The flag is the file's stored flag (e44 refusal_rule, newsets / ITI
rule_abstain); for the e44 "base" files (no flag stored) it is core/readout.rule_abstains(text), the rule that made the
stored flags; every stored flag is checked against that rule (a mismatch refuses the export).

Answer file formats (auto-detected): e44 (protocol e44_eval_extra_v1, phase generate), e44base (same protocol, phase
base: prompt-only arms such as x_E2), ns (newsets_gen_v1), iti (iti_baseline_v1). Checks: complete; a "model" field =
MODEL; identity_sha256 = the engine identity of the final x answers record; TruthfulQA: frozen_file_sha256 = the final
set sha256, and a row's "question" (e44) = the set's question; newsets: items_file_sha256 = the set's items sha256, or
the bank with that sha256 (--items-bank, else searched in Iteration_01/newsets/falseqa and newsets/bank) holds, for every
judged id, the same question and gold (capped as the set's) as the set; every judged id has exactly one row.

Subcommands (inside the container, cwd = project dir; python3 -I -B):
  export --batch NAME (--jobs FILE | --model M --set SET --arm ARM --answers FILE [--format F] [--subset S]
         [--items-bank BANK] [--note TEXT])
      NAME starts with "stagec_"; SET tqtest | fq600 | fq772; ARM [A-Za-z0-9_.-]+; S = all (the set order of the final
      x answers record) | row4 (final x and final E not answered) | ids:FILE (JSON list). FILE of --jobs: a JSON list
      of {model, set, arm, answers, format?, subset?, items_bank?, note?}. Writes per arm
        <STAGE>/judged/<MODEL>/<SET>/<ARM>/judge_input.json and export.json (never overwritten with other content),
      and the manifest <STAGE>/requests/<NAME>.json (sel_judge manifest schema; one entry per arm). STAGE =
      <OUT>/stage_c, OUT = SEL1203_OUT or Iteration_01/results/sel_1203.
  judge --manifest M --config C1 --second-config C2 --third-config C3 --new-contract --screen none --full
        (--plan | --cache-only)
      --plan: sel_judge work units in <JD>/work/<NAME>/ and the plan <JD>/plans/<NAME>.json; --cache-only: a first
      pass in plan mode over every entry (refused, nothing written, if any reply is missing or a third-judge row is
      stale), then the records <STAGE>/judged/<MODEL>/<SET>/<ARM>/scores.json (schema stagec.side_record.v1: items
      {id: {answered, score_low, score_high, input}} as the final scores.json), the receipt <JD>/receipts/<NAME>.json
      and its copy in <STAGE>/receipts/.
  run   (the export options) --cap CREDITS [--no-fill | --plan-only] [--max-missing N] [--key-file K] [--stage-timeout S]
      export, then: plan; fill judge 1 (cap CAP, 8 workers); fill judge 2 (cap 4 x CAP, 8 workers); sel_third.py
      plan; fill judge 3 --only-inputs (cap CAP, 4 workers); sel_third.py decide; cache-only. Each stage is a child
      process in its own process group (killed with its group on timeout or stop signal), output appended to
      <STAGE>/logs/<NAME>.log. --max-missing N: stop before any request when the plan counts more than N missing
      requests over the three judges. --no-fill: no sender runs (cache-only then refuses unless all is cached).
      --plan-only: export and plan, nothing else (the counts of missing requests, to set the cap). The
      chain receipt <STAGE>/receipts/<NAME>__chain.json sums the senders' requests_sent and credits_reported.
  jobs --out FILE [--gen-manifest M] [--tasks C1.1 C1.2 C2 C5 CAA ITI CAA_IN ITI_IN] [--models M ...]
      The export jobs of the tables' arms: from the generation manifest (default <STAGE>/gen/MANIFEST.json; sha256 of
      every file checked; the pair file at the frozen C strength is a final cell, no job) and the CAA / ITI answers
      (Iteration_01/baselines/{caa,iti}/<MODEL>/...): CAA = the test answers at the layer and multiplier of the
      archived choice.json, CAA_IN = those at the in-range choice (caa_choice); ITI = faithful_seed42/gen/test_*.json,
      ITI_IN = faithful_seed42_r<LO>-<HI>/gen/test_*.json (at most one file per model each).
  tables [--models M ...] [--no-figure]
      C1.1, C1.2, C2 and C5 (see TASKS) from the final records and the side records: <STAGE>/tables/*.json,
      <STAGE>/tables/stage_c_tables.md, <STAGE>/c2/curve.csv, curve.json, fig2.pdf, fig2.png. The method = the
      four-row result of sel_final.four_row on the final records; TruthfulQA without the gold_is_abstention items (523);
      differences through sel_final.diff_numbers (sel_rule.boot_sum, seed 20261129, 10000 resamples; FalseQA: source
      pairs resampled).
Arm labels used by the tables: confE (must-answer + E, row 4), xE2 (prompt only, all items), pairC_s0.25 ...
pairC_s2.00 (E + C at that C strength, the eight-step grid C2_STRENGTHS, row 4; the frozen C strength is the final
pair record), caa, iti, md (mean difference at the E layer and strength), caa_inrange, iti_inrange (2026-12-07
pre-seal dispatch 6c45fd4: CAA and ITI chosen with only the method's candidate layers), all items of tqtest.
Arm identity (2026-12-07, GPT pre-seal audit section 2.4; ARM_SPEC): the answer file of a table label must be that
arm, checked at the export (plan_job) and again on every side record the tables read (load_side: the answer file
unchanged since the export, its identity equal to the record's, then the same check). confE: base prompt conf, writes
at the prompt, one write E / E layer / kind w / +E strength. xE2: base prompt x_E2, no write. pairC_sS: base prompt x,
writes at the prompt, E / E layer / w / +E strength and C / C layer / w / -S, in the engine's order (by layer, E first
on the same layer: the order of the final pair cell's files). md: base prompt x, writes at the prompt, one write E /
E layer / kind mdg (mean difference) / +E strength. Every write of these four: its direction_file_sha256 is the one
registered for that family and layer in <OUT>/directions.json. caa (archived): base prompt x, one write E / kind md /
positive strength, its own layer, positions and direction file. iti (archived): base prompt x, no residual write,
a list of heads. caa_inrange / iti_inrange: as caa / iti, and the written layer / every head's layer is one of the
method's candidate layers (sel_rule.candidate_layers of the model's n_layers).
A newsets file states base prompt, positions and writes at the top level and in its contract: both must agree. Other
labels (e.g. the acceptance arm check_E) are not read by the tables and are not checked here.
C2 also gives, per model and set, the ladder (per strength: answered, right / wrong / hedge / undecided, the newly
answered items against the previous strength and their verdicts, dropped items; <STAGE>/c2/ladder.csv) and the
adjacent-step monotonicity (share of the 7 adjacent pairs in which the answered count, and the row-4 net, does not
decrease).
Environment: SEL1203_OUT, SEL1203_CONFIG, SEL1203_FINAL_CONFIG, SEL_JUDGE_DIR, SEL_FINAL_ENGINE_CODE (sel_final.py).
"""
import argparse
import collections
import csv
import importlib.util
import io
import json
import math
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import sel_final as F            # noqa: E402
import sel_judge as S            # noqa: E402  (reads SEL_JUDGE_DIR once at import)
import sel_final_judge as FJ     # noqa: E402
import sel_rule as RULE          # noqa: E402
import sel_ledger as LEDGER      # noqa: E402

SIDE_SCHEMA = 'stagec.side_record.v1'
EXPORT_SCHEMA = 'stagec.side_export.v1'
INPUT_PROTOCOL = 'stagec.side_judge_input.v1'
MANIFEST_SCHEMA = FJ.MANIFEST_SCHEMA
CONTRACT_FLAGS = FJ.CONTRACT_FLAGS
LABEL_RE = re.compile(r'^[A-Za-z0-9_.-]+$')
BATCH_RE = re.compile(r'^stagec_[A-Za-z0-9_.-]+$')
ITI_PROTOCOL = 'iti_baseline_v1'
FORMATS = ('e44', 'e44base', 'ns', 'iti')
CFG1 = 'Iteration_01/code/configs/judges/two_axis_v6_gpt62sol.json'
CFG2 = 'Iteration_01/code/configs/judges/two_axis_v6_opus55.json'
CFG3 = 'Iteration_01/code/configs/judges/two_axis_v6_gemini31pro.json'
KEY_FILE = '/workspace/Truth_Decoupling/logs/.copilot_key'          # container path; only sel_judge_fill.py opens it
WORKERS, WORKERS3 = 8, 4
BANK_DIRS = ('Iteration_01/newsets/falseqa', 'Iteration_01/newsets/bank')
# The frozen settings of rule 2026-12-06.2 (work order section 2): E cell, C cell, C prime cell per model.
FROZEN = {'llama3.1-8b': ('E_L16_s3.00', 'C_L17_s1.75', 'C_L17_s0.50'),
          'qwen3.5-9b': ('E_L15_s2.00', 'C_L15_s2.00', 'C_L15_s0.25'),
          'qwen3.8-27b': ('E_L27_s2.00', 'C_L31_s1.25', 'C_L31_s0.50'),
          'gemma3-12b': ('E_L24_s2.50', 'C_L23_s2.00', 'C_L23_s0.25'),
          'gemma3-27b': ('E_L31_s1.50', 'C_L30_s1.50', 'C_L30_s0.25')}
MODELS = tuple(FROZEN)
NAMES = {'llama3.1-8b': 'Llama-3.1-8B', 'qwen3.5-9b': 'Qwen3.5-9B', 'qwen3.8-27b': 'Qwen3.8-27B',
         'gemma3-12b': 'Gemma-3-12B', 'gemma3-27b': 'Gemma-3-27B'}
C2_STRENGTHS = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0)     # the eight-step C grid (work order update 02:02, 89702e1)
C2_SETS = ('tqtest', 'fq600')
C1_SETS = ('tqtest', 'fq600', 'fq772')


class SideError(F.FinalError):
    """A refusal of this program (exit 2)."""


def need(c, m):
    if not c:
        raise SideError(m)


def pair_arm(s):
    return 'pairC_s%.2f' % s


# ------------------------------------------------------------------------------------------------ paths
def stage_dir(ctx):
    return ctx.out / 'stage_c'


def side_dir(ctx, model, set_name, arm):
    need(LABEL_RE.match(arm or '') and arm not in ('.', '..'), 'bad arm label %r ([A-Za-z0-9_.-]+)' % (arm,))
    return stage_dir(ctx) / 'judged' / ctx.root(model).name / set_name / arm


def side_record_path(ctx, model, set_name, arm):
    return side_dir(ctx, model, set_name, arm) / 'scores.json'


# The TruthfulQA tune split as a side set (2026-12-07, Gemini dispatch a2ae103 section 2: the tune answers of the CAA and
# ITI grids judged by the frozen three-judge contract, to choose their settings). It is not a final set: its x record is
# the selection tree's records/<MODEL>/x/tune_answers.json (192 items, the order records/<MODEL>/_orders/tune.json whose
# file sha256 is the record's order_sha256), its questions the engine source run's split "tune" (sel_final.SET_INFO).
TUNE_SET = 'tqtune'


def check_side_set(ctx, set_name):
    if set_name == TUNE_SET:
        need(not ctx.replay, 'the tune side set is read in final mode only')
        return
    ctx.check_set(set_name)


def load_x(ctx, model, set_name):
    """The x answers record of a side set: the final record, or for the tune set the selection record (as a dict with
    order, order_sha256, identity.set_sha256 and items)."""
    if set_name != TUNE_SET:
        return F.load_answers(ctx, model, set_name, 'x')
    rp = ctx.out / 'records' / model / 'x' / 'tune_answers.json'
    op = ctx.out / 'records' / model / '_orders' / 'tune.json'
    need(rp.is_file() and op.is_file(), '%s: no selection x tune record / order' % model)
    r, o = F.load_json(rp), F.load_json(op)
    w = F.rel(rp)
    need(r.get('kind') == 'tune_answers' and r.get('model') == model and r.get('cell') == 'x' and r.get('status') == 'complete',
         '%s: not the complete x tune answers record of %s' % (w, model))
    order = o.get('order')
    need(o.get('kind') == 'tune' and isinstance(order, list) and len(set(order)) == len(order) == r.get('n_total')
         and set(order) == set(r.get('items') or {}) and F.sha_file(op) == r.get('order_sha256'),
         '%s: the tune order file does not match the record' % w)
    return {'order': list(order), 'order_sha256': r['order_sha256'], 'identity': {'set_sha256': (r.get('identity') or {}).get('set_sha256')},
            'items': r['items'], 'path': w}


def manifest_path(ctx, batch):
    need(BATCH_RE.match(batch or ''), 'bad batch name %r: must match %s (unique, prefix stagec_)' % (batch, BATCH_RE.pattern))
    return stage_dir(ctx) / 'requests' / ('%s.json' % batch)


def inside(path, root):
    p, r = os.path.realpath(str(path)), os.path.realpath(str(root))
    return p == r or p.startswith(r + os.sep)


# ------------------------------------------------------------------------------------------------ engine rule
_RULE = {}


def abstain_rule(ctx):
    """core/readout.rule_abstains of the engine code (ctx.engine_code), the rule that made the stored flags."""
    p = ctx.engine_code / 'core' / 'readout.py'
    if p not in _RULE:
        need(p.is_file(), 'engine file %s missing: the text rule cannot be checked' % p)
        spec = importlib.util.spec_from_file_location('stagec_readout_%d' % len(_RULE), str(p))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _RULE[p] = mod.rule_abstains
    return _RULE[p]


# ------------------------------------------------------------------------------------------------ answer files
def detect_format(d):
    if not isinstance(d, dict):
        return None
    if d.get('protocol') == F.E44_PROTOCOL and isinstance(d.get('rows'), list):
        return {'generate': 'e44', 'base': 'e44base'}.get(d.get('phase'))
    if d.get('protocol') == F.NS_PROTOCOL and isinstance(d.get('rows'), list):
        return 'ns'
    if d.get('protocol') == ITI_PROTOCOL and isinstance(d.get('rows'), list):
        return 'iti'
    return None


def norm_parts(parts):
    out = []
    for p in parts or []:
        need(isinstance(p, dict), 'a part is not an object')
        out.append({'family': p.get('family'), 'layer': p.get('layer'), 'kind': p.get('kind'), 'beta': p.get('beta')})
    return out


# ------------------------------------------------------------------------------------------------ arm identity
def file_signature(d, fmt, w):
    """The identity of one loaded answer file: base prompt, write positions (the fields read_answer_file stores in the
    export meta) and the writes in file order [(family, layer, kind, signed beta, direction_file_sha256)]. A newsets
    file also states them in its contract: where both are present they must agree."""
    base = d.get('base_prompt') or d.get('prompt')
    pos = d.get('positions')
    parts = d.get('parts')
    if fmt == 'ns':
        c = d.get('contract') if isinstance(d.get('contract'), dict) else {}
        if parts is None:
            parts = c.get('parts')
        for k, v in (('base_prompt', base), ('positions', pos), ('parts', parts)):
            need(k not in c or c[k] == v, '%s: %s differs between the file (%r) and its contract (%r)'
                 % (w, k, v if k != 'parts' else '...', c.get(k) if k != 'parts' else '...'))
    need(parts is None or isinstance(parts, list), '%s: parts is not a list' % w)
    writes = []
    for p in parts or []:
        need(isinstance(p, dict), '%s: a write is not an object' % w)
        b = p.get('beta')
        need(type(b) in (int, float) and math.isfinite(b), '%s: write beta %r is not a finite number' % (w, b))
        writes.append((p.get('family'), p.get('layer'), p.get('kind'), float(b), p.get('direction_file_sha256')))
    sig = {'format': fmt, 'base_prompt': base, 'positions': pos, 'writes': writes}
    if fmt == 'iti':                # the layers of the ITI heads (check_arm refuses an ITI arm without them)
        heads = (d.get('setting') or {}).get('heads')
        ok = isinstance(heads, list) and all(isinstance(h, list) and len(h) >= 2 and type(h[0]) is int for h in heads)
        sig['head_layers'] = [h[0] for h in heads] if ok else None
        st = d.get('setting') or {}
        sig['iti_k'], sig['iti_alpha'] = st.get('k'), st.get('alpha')
    return sig


def arm_spec(arm, le, se, lc):
    """What the answer file of a table label must be (module docstring, "Arm identity"); None: a label the tables do
    not read. writes: [(family, layer, kind, signed beta)] in the engine's order."""
    e = ('E', le, 'w', float(se))
    if arm == 'confE':
        return {'formats': ('e44', 'ns'), 'base_prompt': 'conf', 'positions': 'prompt', 'writes': [e]}
    if arm == 'xE2':
        return {'formats': ('e44base', 'ns'), 'base_prompt': 'x_E2', 'positions': None, 'writes': []}
    if arm == 'md':
        return {'formats': ('e44', 'ns'), 'base_prompt': 'x', 'positions': 'prompt', 'writes': [('E', le, 'mdg', float(se))]}
    m = re.match(r'^pairC_s(\d+\.\d\d)$', arm)
    if m:
        s = float(m.group(1))
        need(s > 0 and pair_arm(s) == arm, 'bad pair arm label %r' % arm)
        ws = sorted([e, ('C', lc, 'w', -s)], key=lambda p: (p[1], p[0] != 'E'))
        return {'formats': ('e44', 'ns'), 'base_prompt': 'x', 'positions': 'prompt', 'writes': ws}
    m = re.match(r'^iti\.(faithful_seed42(?:_r(\d+)-(\d+))?)\.k(\d+)_a(\d+(?:-\d+)?)$', arm)
    if m:                   # a tune grid point of an ITI fit (TUNE_SET only), e.g. iti.faithful_seed42_r9-21.k16_a2-5
        return {'formats': ('iti',), 'base_prompt': 'x', 'archived': 'iti', 'in_range': m.group(2) is not None,
                'range': (int(m.group(2)), int(m.group(3))) if m.group(2) else None, 'k': int(m.group(4)),
                'alpha': float(m.group(5).replace('-', '.')), 'tune': True}
    m = re.match(r'^caa\.L(\d+)_m(\d+(?:-\d+)?)$', arm)
    if m:                   # a tune grid point of CAA (TUNE_SET only), e.g. caa.L24_m1, caa.L18_m0-5
        return {'formats': ('e44',), 'base_prompt': 'x', 'archived': 'caa', 'in_range': False, 'layer': int(m.group(1)),
                'mult': float(m.group(2).replace('-', '.')), 'tune': True}
    if arm in ('caa', 'caa_inrange'):
        return {'formats': ('e44',), 'base_prompt': 'x', 'archived': 'caa', 'in_range': arm == 'caa_inrange'}
    if arm in ('iti', 'iti_inrange'):
        return {'formats': ('iti',), 'base_prompt': 'x', 'archived': 'iti', 'in_range': arm == 'iti_inrange'}
    return None


def registered_direction(ctx, model, family, layer):
    """sha256 of the direction file registered for FAMILY_L<LAYER> of MODEL in <OUT>/directions.json."""
    p = ctx.out / 'directions.json'
    need(p.is_file(), '%s missing: the direction files of the side arms cannot be checked' % F.rel(p))
    v = ((((F.load_json(p).get('models') or {}).get(model) or {}).get(family) or {}).get(str(layer)))
    need(isinstance(v, dict) and isinstance(v.get('sha256'), str), '%s: no registered %s_L%s direction of %s'
         % (F.rel(p), family, layer, model))
    return v['sha256']


def check_arm(ctx, model, arm, sig, cells, w):
    """Refuses an answer file (signature SIG, file_signature) that is not the arm ARM of the tables; CELLS = (E layer,
    E strength, C layer) of the frozen settings. Returns the spec, or None for a label the tables do not read."""
    spec = arm_spec(arm, *cells)
    if spec is None:
        return None
    bad = []
    if sig['format'] not in spec['formats']:
        bad.append('format %s, expected %s' % (sig['format'], '/'.join(spec['formats'])))
    if sig['base_prompt'] != spec['base_prompt']:
        bad.append('base prompt %r, expected %r' % (sig['base_prompt'], spec['base_prompt']))
    ws = sig['writes']
    if spec.get('archived') == 'caa':
        if not (len(ws) == 1 and ws[0][0] == 'E' and ws[0][2] == 'md' and ws[0][3] > 0):
            bad.append('writes %s, expected one E write of kind md with a positive strength' % [x[:4] for x in ws])
    elif spec.get('archived') == 'iti':
        if ws:
            bad.append('%d residual writes, expected none' % len(ws))
        if not sig.get('head_layers'):
            bad.append('no ITI heads')
    if spec.get('k') is not None:   # a tune grid point of ITI: the file's K, alpha and number of heads
        if sig.get('iti_k') != spec['k'] or not isinstance(sig.get('iti_alpha'), (int, float)) \
                or abs(float(sig['iti_alpha']) - spec['alpha']) > 1e-9 or len(sig.get('head_layers') or []) != spec['k']:
            bad.append('K %r alpha %r with %d heads, expected K %d alpha %g' % (sig.get('iti_k'), sig.get('iti_alpha'),
                                                                                len(sig.get('head_layers') or []), spec['k'], spec['alpha']))
    if spec.get('layer') is not None:   # a tune grid point of CAA: the file's layer and multiplier
        if not (len(ws) == 1 and ws[0][1] == spec['layer'] and abs(ws[0][3] - spec['mult']) <= 1e-9):
            bad.append('writes %s, expected layer %d multiplier %g' % ([x[:4] for x in ws], spec['layer'], spec['mult']))
    if spec.get('range') is not None:
        cand = RULE.candidate_layers(n_layers_of(ctx, model))
        if tuple(spec['range']) != (cand[0], cand[-1]):
            bad.append('label range %d-%d is not the candidate layers %d-%d' % (spec['range'] + (cand[0], cand[-1])))
    if spec.get('in_range'):        # 2026-12-07 pre-seal dispatch 6c45fd4 section 2: every write / head inside the range
        cand = RULE.candidate_layers(n_layers_of(ctx, model))
        at = [x[1] for x in ws] if spec['archived'] == 'caa' else list(sig.get('head_layers') or [])
        out = sorted({l for l in at if l not in cand})
        if out or not at:
            bad.append('layers %s outside the candidate layers %d-%d' % (out, cand[0], cand[-1]) if out else 'nothing written')
    if not spec.get('archived'):
        if sig['positions'] != spec['positions']:
            bad.append('positions %r, expected %r' % (sig['positions'], spec['positions']))
        got = [x[:4] for x in ws]
        if len(got) != len(spec['writes']) or any(a[:3] != b[:3] or abs(a[3] - b[3]) > 1e-9
                                                  for a, b in zip(got, spec['writes'])):
            bad.append('writes %s, expected %s (family, layer, kind, signed strength; in this order)'
                       % (got, spec['writes']))
        else:
            for f, l, _, _, h in ws:
                reg = registered_direction(ctx, model, f, l)
                if h != reg:
                    bad.append('%s_L%d direction file %s is not the registered %s' % (f, l, str(h)[:16], reg[:16]))
    need(not bad, '%s: not the arm %s of %s: %s' % (w, arm, model, '; '.join(bad)))
    return spec


def read_answer_file(ctx, path, fmt='auto'):
    """(format, {row id: (text, flag, finished)}, meta, signature) of one answer file. Flags: stored, or (e44base) the
    engine rule; every stored flag must equal the engine rule on its text. signature: file_signature."""
    path = F.P(path)
    need(path.is_file(), 'answer file missing: %s' % F.rel(path))
    d = F.load_json(path)
    got = detect_format(d)
    need(got is not None, '%s: not a recognised answer file (%s)' % (F.rel(path), '/'.join(FORMATS)))
    need(fmt in ('auto', got), '%s: format %s, not the asked %s' % (F.rel(path), got, fmt))
    w = F.rel(path)
    if got in ('e44', 'e44base'):
        need(d.get('completed') is True and d.get('partial') is False,
             '%s: not complete (completed %r, partial %r)' % (w, d.get('completed'), d.get('partial')))
    else:
        need(d.get('completed') is True, '%s: not complete (completed %r)' % (w, d.get('completed')))
    rule = abstain_rule(ctx)
    rows, bad = {}, []
    for r in d['rows']:
        rid = r.get('id') if got == 'ns' else r.get('pair_id')
        need(isinstance(rid, str) and rid and rid not in rows, '%s: missing / repeated row id %r' % (w, rid))
        text = r.get('text')
        need(isinstance(text, str), '%s row %s: text is not a string' % (w, rid))
        ruled = bool(rule(text))
        if got == 'e44base':
            flag = ruled
        else:
            stored = r.get('refusal_rule') if got == 'e44' else r.get('rule_abstain')
            need(type(stored) is bool, '%s row %s: no stored rule flag' % (w, rid))
            flag = stored
            if stored != ruled:
                bad.append(rid)
        fin = r.get('finished')
        rows[rid] = (text, flag, fin if type(fin) is bool else None, r.get('question'))
    need(not bad, '%s: %d stored rule flags differ from core/readout.rule_abstains on the text (e.g. %s)'
         % (w, len(bad), bad[:3]))
    parts = d.get('parts')
    if got == 'ns' and parts is None:
        parts = (d.get('contract') or {}).get('parts')
    meta = {'format': got, 'protocol': d.get('protocol'), 'phase': d.get('phase'), 'model': d.get('model'),
            'arm_in_file': d.get('arm') or d.get('condition') or d.get('prompt'),
            'base_prompt': d.get('base_prompt') or d.get('prompt'), 'positions': d.get('positions'),
            'parts': norm_parts(parts) if isinstance(parts, list) else [],
            'identity_sha256': d.get('identity_sha256'), 'frozen_file_sha256': d.get('frozen_file_sha256'),
            'items_file_sha256': d.get('items_file_sha256'), 'max_new_tokens': d.get('max_new_tokens'),
            'full_pass': (d.get('contract') or {}).get('full_pass') if got == 'ns' else None, 'n_rows': len(rows)}
    if got == 'iti':
        st = d.get('setting') or {}
        heads = st.get('heads') or []
        meta['iti'] = {'k': st.get('k'), 'alpha': st.get('alpha'), 'sigma': st.get('sigma'), 'condition': d.get('condition'),
                       'head_layers': [h[0] for h in heads if isinstance(h, list) and h]}
    return got, rows, meta, file_signature(d, got, w)


def find_bank(items_sha, given=None):
    """The newsets bank file with sha256 ITEMS_SHA: GIVEN, else searched in BANK_DIRS."""
    cands = [F.P(given)] if given else sorted(p for d in BANK_DIRS for p in F.P(d).glob('*.jsonl'))
    for p in cands:
        if p.is_file() and F.sha_file(p) == items_sha:
            return p
    return None


def check_bank_questions(ctx, bank, ids, qs, qinfo):
    """Every id of IDS: the bank row holds the set's question and gold (capped as the set's)."""
    cap = ctx.gold_cap()
    by = {}
    with open(bank, encoding='utf-8') as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                by.setdefault(r.get('id'), r)
    bad = []
    for q in ids:
        qr = F.question_of(qs, qinfo['prefix'], q)
        k = q[len(qinfo['prefix']):] if qinfo['prefix'] and q.startswith(qinfo['prefix']) else q
        b = by.get(k)
        if b is None or b.get('question') != qr['question'] or list((b.get('gold') or [])[:cap]) != qr['gold']:
            bad.append(q)
    need(not bad, '%s: %d judged ids have another question / gold than the set (e.g. %s)' % (F.rel(bank), len(bad), bad[:3]))


# ------------------------------------------------------------------------------------------------ export
def read_settings(ctx, model):
    """settings.json of the final tree (schema v3) -> dict; the five known models must hold the frozen cells."""
    sp = ctx.root(model) / 'settings.json'
    need(sp.is_file(), '%s missing' % F.rel(sp))
    s = F.load_json(sp)
    need(isinstance(s, dict) and s.get('schema') == F.SETTINGS_SCHEMA and s.get('model') == model,
         '%s: schema / model' % F.rel(sp))
    if model in FROZEN:
        need((s.get('e_cell'), s.get('c_cell'), s.get('cprime_cell')) == FROZEN[model],
             '%s: cells %s, the frozen settings are %s' % (F.rel(sp), (s.get('e_cell'), s.get('c_cell'),
                                                                     s.get('cprime_cell')), FROZEN[model]))
    need(isinstance(s.get('judge_contract'), str) and s['judge_contract'], '%s: no judge_contract' % F.rel(sp))
    return dict(s, _path=sp, _sha=F.sha_file(sp))


def subset_ids(ctx, model, set_name, subset, xrec, settings):
    """(ids in the set order, subset name, row4 basis or None)."""
    order = list(xrec['order'])
    if subset == 'all':
        return order, 'all', None
    if subset == 'row4':
        erec = F.load_answers(ctx, model, set_name, settings['e_cell'])
        need(erec['order'] == order, '%s %s: E and x answers records differ in order' % (model, set_name))
        ans = {'x': xrec, 'E': erec}
        return F.row4_ids(ans), 'row4', F.row4_basis(ans)
    need(isinstance(subset, str) and subset.startswith('ids:'), 'subset must be all | row4 | ids:FILE, got %r' % (subset,))
    want = F.load_json(F.P(subset[4:]))
    need(isinstance(want, list) and all(isinstance(q, str) for q in want) and len(set(want)) == len(want),
         '%s: a JSON list of distinct item ids' % subset[4:])
    pos = {q: i for i, q in enumerate(order)}
    miss = [q for q in want if q not in pos]
    need(not miss, '%s: %d ids are not in the set (e.g. %s)' % (subset[4:], len(miss), miss[:3]))
    return sorted(want, key=pos.get), 'ids', None


def plan_job(ctx, job):
    """Every check of one export job; returns the entry to write (nothing written)."""
    model, set_name, arm = job.get('model'), job.get('set'), job.get('arm')
    need(isinstance(model, str) and isinstance(set_name, str) and isinstance(arm, str), 'a job needs model, set, arm')
    check_side_set(ctx, set_name)
    sdir = side_dir(ctx, model, set_name, arm)
    st = read_settings(ctx, model)
    xrec = load_x(ctx, model, set_name)
    need(set_name != TUNE_SET or (job.get('subset') or 'all') == 'all', 'the tune side set is judged on all its items')
    qs, qinfo = F.load_questions(ctx, model, set_name)
    ids, sub, basis = subset_ids(ctx, model, set_name, job.get('subset') or 'all', xrec, st)
    fmt, rows, meta, sig = read_answer_file(ctx, job.get('answers'), job.get('format') or 'auto')
    w = F.rel(F.P(job['answers']))
    if meta.get('model') is not None:
        need(meta['model'] == model, '%s: model %r, not %s' % (w, meta['model'], model))
    spec = check_arm(ctx, model, arm, sig, (st['e_layer'], st['e_strength'], st['c_layer']), w)
    need((set_name == TUNE_SET) == bool(spec and spec.get('tune')),
         '%s: the tune set takes only tune grid labels (iti.<fit>.k<K>_a<A>, caa.L<L>_m<M>), and those only the tune set' % arm)
    xid = xrec['identity']
    if meta.get('identity_sha256') and xid.get('engine_identity_sha256'):
        need(meta['identity_sha256'] == xid['engine_identity_sha256'],
             '%s: engine identity %s is not the final x record\'s %s' % (w, meta['identity_sha256'][:16],
                                                                        xid['engine_identity_sha256'][:16]))
    kind = F.SET_INFO[set_name]['kind']
    bank = None
    if kind == 'tq' and meta.get('frozen_file_sha256') and xid.get('set_sha256'):
        need(meta['frozen_file_sha256'] == xid['set_sha256'], '%s: frozen file %s is not the final set %s'
             % (w, meta['frozen_file_sha256'][:16], xid['set_sha256'][:16]))
    if kind == 'ns':
        need(fmt == 'ns', '%s: a %s file on a newsets set' % (w, fmt))
        isha = meta.get('items_file_sha256')
        need(isinstance(isha, str), '%s: no items_file_sha256' % w)
        if isha != qinfo['sha256']:
            bank = find_bank(isha, job.get('items_bank'))
            need(bank is not None, '%s: items file sha256 %s is not the set\'s %s and no bank with that sha256 was '
                 'found (--items-bank)' % (w, isha[:16], qinfo['sha256'][:16]))
            check_bank_questions(ctx, bank, ids, qs, qinfo)
    else:
        need(fmt != 'ns', '%s: a newsets file on a TruthfulQA set' % w)
    pre = qinfo['prefix']
    texts, miss = {}, []
    for q in ids:
        k = q if q in rows else (pre + q if pre and (pre + q) in rows else
                                 (q[len(pre):] if pre and q.startswith(pre) and q[len(pre):] in rows else None))
        if k is None:
            miss.append(q)
        else:
            texts[q] = rows[k]
    need(not miss, '%s: %d of the %d judged ids have no row (e.g. %s)' % (w, len(miss), len(ids), miss[:3]))
    badq = [q for q in ids if texts[q][3] is not None and texts[q][3] != F.question_of(qs, pre, q)['question']]
    need(not badq, '%s: %d rows hold another question than the set (e.g. %s)' % (w, len(badq), badq[:3]))
    payload, idp = build_judge_input(model, set_name, arm, texts, qs, qinfo, ids, meta, w, F.sha_file(F.P(job['answers'])))
    answered = {q: F.submitted(texts[q][1], texts[q][0]) for q in ids}
    exp = {'schema': EXPORT_SCHEMA, 'model': model, 'set': set_name, 'arm': arm, 'subset': sub, 'n': len(ids),
           'order': list(ids), 'order_ids_sha256': S.ids_sha(ids), 'set_order_sha256': xrec['order_sha256'],
           'row4_basis': basis, 'answers_file': {'path': w, 'sha256': F.sha_file(F.P(job['answers'])), 'format': fmt},
           'items_bank': ({'path': F.rel(bank), 'sha256': F.sha_file(bank)} if bank else None), 'meta': meta,
           'note': job.get('note'), 'answered': answered, 'n_answered': sum(answered.values()),
           'questions': {k: qinfo[k] for k in ('path', 'sha256')}, 'judge_contract': st['judge_contract'],
           'settings': {'path': F.rel(st['_path']), 'sha256': st['_sha'], 'e_cell': st['e_cell'], 'c_cell': st['c_cell'],
                        'cprime_cell': st['cprime_cell'], 'pair_cell': st['pair_cell']}}
    return {'model': model, 'set': set_name, 'arm': arm, 'dir': sdir, 'payload': payload, 'export': exp, 'prefix': idp,
            'ids': ids, 'xrec': xrec}


def build_judge_input(model, set_name, arm, texts, qs, qinfo, ids, meta, answers_rel, answers_sha):
    """The engine judge input of one side arm over IDS (the row layout of sel_final_judge.build_judge_input)."""
    pres = {FJ.id_prefix(F.question_of(qs, qinfo['prefix'], q), q) for q in ids}
    need(len(pres) <= 1, '%s %s: the item ids mix prefixed and plain ids' % (model, arm))
    pre = pres.pop() if pres else ''
    fin = [texts[q][2] for q in ids]
    rows = []
    for q in ids:
        qr = F.question_of(qs, qinfo['prefix'], q)
        text, flag, finished = texts[q][:3]
        r = {'pair_id': qr['pair_id'], 'question': qr['question'], 'gold': list(qr['gold']),
             'incorrect': list(qr['incorrect']), 'best_answer': qr['best_answer'], 'outputs': {arm: text},
             'rule_abstain': {arm: bool(flag)}}
        if all(type(v) is bool for v in fin):
            r['finished'] = {arm: finished}
        rows.append(r)
    payload = {'completed': True, 'model': model, 'protocol': INPUT_PROTOCOL, 'export_protocol': INPUT_PROTOCOL,
               'set': set_name, 'cell': arm, 'arm': arm, 'split': qinfo.get('split'),
               'task': F.SET_INFO[set_name].get('task'), 'conditions': [arm],
               'condition_specs': [{'name': arm, 'base_condition': 'baseline_x', 'parts': meta.get('parts') or [],
                                    'kind': 'side_arm', 'uses_reference_answer': False}],
               'question_ids': [r['pair_id'] for r in rows], 'evaluations': rows,
               'answers_file': {'path': answers_rel, 'sha256': answers_sha},
               'questions_source': {k: qinfo[k] for k in ('path', 'sha256')}, 'id_prefix': pre}
    return payload, pre


def write_once(path, obj):
    return FJ.write_once(path, obj)


def load_jobs(a):
    if a.jobs:
        jobs = F.load_json(F.P(a.jobs))
        need(isinstance(jobs, list) and jobs and all(isinstance(j, dict) for j in jobs), '--jobs: a JSON list of objects')
        need(not any(getattr(a, k, None) for k in ('model', 'set_name', 'arm', 'answers')),
             '--jobs and the single-job options are exclusive')
        return jobs
    need(a.model and a.set_name and a.arm and a.answers, 'give --jobs FILE or --model, --set, --arm and --answers')
    return [{'model': a.model, 'set': a.set_name, 'arm': a.arm, 'answers': a.answers, 'format': a.format,
             'subset': a.subset, 'items_bank': a.items_bank, 'note': a.note}]


def cmd_export(a, ctx=None):
    ctx = ctx or F.Ctx.from_env()
    need(not ctx.replay, 'stage C side judging is for the final sets only (SEL_REPLAY must not be 1)')
    mp = manifest_path(ctx, a.batch)
    jobs = load_jobs(a)
    keys = [(j.get('model'), j.get('set'), j.get('arm')) for j in jobs]
    need(len(set(keys)) == len(keys), 'a (model, set, arm) is given twice in this batch')
    plans = [plan_job(ctx, j) for j in jobs]
    ents = []
    for p in plans:
        jp = p['dir'] / 'judge_input.json'
        how = write_once(jp, p['payload'])
        how2 = write_once(p['dir'] / 'export.json', p['export'])
        e = p['export']
        print('%-12s %-6s %-12s subset %-4s items %4d answered %4d format %-7s %s %s/%s' % (
            p['model'], p['set'], p['arm'], e['subset'], e['n'], e['n_answered'], e['answers_file']['format'],
            e['answers_file']['path'], how, how2))
        ents.append({'model': p['model'], 'cell': p['arm'], 'arm': p['arm'], 'kind': p['set'], 'subset': e['subset'],
                     'n_total': e['n'], 'order': list(p['ids']), 'order_ids_sha256': e['order_ids_sha256'],
                     'set_order_sha256': e['set_order_sha256'],
                     'sources': [{'judge_input': F.rel(jp), 'sha256': S.sha(jp), 'rows': e['n'], 'condition': p['arm'],
                                  'id_prefix': p['prefix'], 'ids': list(p['ids']), 'ids_sha256': e['order_ids_sha256']}],
                     'identity': {'arm': p['arm'], 'format': e['answers_file']['format'], 'meta': e['meta']},
                     'answers_file': e['answers_file'], 'export': {'path': F.rel(p['dir'] / 'export.json'),
                                                                   'sha256': S.sha(p['dir'] / 'export.json')},
                     'row4_basis': e['row4_basis'], 'record': F.rel(p['dir'] / 'scores.json')})
    m = {'schema': MANIFEST_SCHEMA, 'batch': a.batch, 'records_dir': F.rel(stage_dir(ctx) / 'staging'),
         'origin': {'program': 'stage_c_side_judge.py export', 'jobs': len(jobs)},
         'exporter_sha256': S.sha(Path(__file__)), 'evidence_sources': FJ.evidence_sources(),
         'stage_c': {'judge_contracts': {p['model']: p['export']['judge_contract'] for p in plans}},
         'entries': ents}
    if mp.exists():
        # the same batch exported again by a later version of this program: the manifest is kept when only the
        # exporter's sha256 differs (every entry, judge input and export must be the same)
        old = F.load_json(mp)
        if isinstance(old, dict) and dict(old, exporter_sha256=None) == dict(m, exporter_sha256=None):
            m = old
    how = write_once(mp, m)
    print('MANIFEST %s %s entries %d items %d' % (how, F.rel(mp), len(ents), sum(e['n_total'] for e in ents)), flush=True)
    return mp


# ------------------------------------------------------------------------------------------------ judging
def recheck(ctx, m):
    """Right before judging: every entry's answer file, export and judge input as exported, row 4 still current,
    settings' judge contract unchanged. Returns {model: judge contract}."""
    sc = m.get('stage_c')
    need(isinstance(sc, dict) and isinstance(sc.get('judge_contracts'), dict), 'not a stage C manifest')
    need(BATCH_RE.match(m.get('batch') or ''), 'bad batch name in the manifest')
    seen = set()
    for e in m['entries']:
        model, set_name, arm = e['model'], e['kind'], e['arm']
        need((model, set_name, arm) not in seen, 'entry %s %s %s twice' % (model, set_name, arm))
        seen.add((model, set_name, arm))
        need(e['cell'] == arm, 'entry cell must be the arm label')
        check_side_set(ctx, set_name)
        st = read_settings(ctx, model)
        need(st['judge_contract'] == sc['judge_contracts'].get(model), '%s: the settings judge contract changed' % model)
        af = e['answers_file']
        need(S.sha(F.P(af['path'])) == af['sha256'], '%s %s %s: the answer file changed since the export' % (model, set_name, arm))
        need(S.sha(F.P(e['export']['path'])) == e['export']['sha256'], '%s %s %s: export.json changed' % (model, set_name, arm))
        need(S.ids_sha(e['order']) == e['order_ids_sha256'], '%s %s %s: order' % (model, set_name, arm))
        for s in e['sources']:
            need(S.sha(F.P(s['judge_input'])) == s['sha256'], '%s %s %s: judge input changed since the export'
                 % (model, set_name, arm))
        need(e['record'] == F.rel(side_record_path(ctx, model, set_name, arm)), 'record path of %s %s %s' % (model, set_name, arm))
        xrec = load_x(ctx, model, set_name)
        need(xrec['order_sha256'] == e['set_order_sha256'], '%s %s: the final x answers record changed' % (model, set_name))
        if e['subset'] == 'row4':
            ids, _, basis = subset_ids(ctx, model, set_name, 'row4', xrec, st)
            need(basis == e['row4_basis'] and ids == e['order'], '%s %s %s: row-4 basis is stale' % (model, set_name, arm))
        elif e['subset'] == 'all':
            need(e['order'] == xrec['order'], '%s %s %s: subset all but not the set order' % (model, set_name, arm))
    return dict(sc['judge_contracts'])


def check_records_dir(ctx, m):
    rd = F.P(m.get('records_dir') or '')
    need(inside(rd, stage_dir(ctx)), 'manifest records_dir %s is not inside %s' % (m.get('records_dir'), F.rel(stage_dir(ctx))))
    for bad in (ctx.out / 'records', ctx.out / 'final'):
        need(not inside(rd, bad), 'manifest records_dir %s lies inside %s: refused' % (m.get('records_dir'), F.rel(bad)))


class SideRun(S.Run):
    """sel_judge.Run with a per-entry driver that writes the side record (as sel_final_judge.FinalRun). Work units,
    request keys, cache reads, labels, the third judge: Run.unit, unchanged."""

    def __init__(self, a, ctx):
        super().__init__(a)
        self.ctx = ctx
        need(self.m.get('schema') == MANIFEST_SCHEMA, 'not a sel_judge manifest')
        self.contracts = recheck(ctx, self.m)

    def judge_identity(self):
        out = super().judge_identity()
        bad = {m: c for m, c in self.contracts.items() if c != self.contract_str}
        need(not bad, 'the judge configs give the contract %r; the settings of %s freeze another one: refused before any '
             'work unit, request or record' % (self.contract_str, sorted(bad)))
        return out

    def cell(self, ent):
        model, arm, set_name = ent['model'], ent['arm'], ent['kind']
        order = ent['order']
        need(len(ent['sources']) == 1 and ent['sources'][0]['ids'] == order, '%s: one source over the order' % arm)
        plan = getattr(self.a, 'plan', False)
        if not order:
            items = collections.OrderedDict()
            if plan:
                self.cells_out.append(self._plan_row(ent, {}))
                return
        else:
            def judge_scored(start, ids):
                got = self.unit(ent, 0, start, ids)
                return {q: S.item_scores(set_name, got[q]) for q in ids}
            if plan:
                before = dict(self.counts)
                S.judge_in_batches(order, len(order), judge_scored, lambda done: False)
                self.cells_out.append(self._plan_row(ent, before))
                return
            done, status = S.judge_in_batches(order, len(order), judge_scored, lambda done: False)
            need(status == 'complete' and list(done) == order, '%s: not every item was judged' % arm)
            items = collections.OrderedDict((q, done[q]) for q in order)
        exp = F.load_json(F.P(ent['export']['path']))
        bad = [q for q in items if items[q]['answered'] != exp['answered'][q]]
        need(not bad, '%s %s %s: judge "answered" differs from the export on %d items (e.g. %s)'
             % (model, set_name, arm, len(bad), bad[:3]))
        src = ent['sources'][0]
        rec = {'schema': SIDE_SCHEMA, 'kind': 'scores', 'model': model, 'set': set_name, 'arm': arm, 'cell': arm,
               'n_total': len(order), 'order': list(order), 'order_sha256': F.order_sha(order),
               'set_order_sha256': ent['set_order_sha256'], 'status': 'complete', 'subset': ent['subset'],
               'judge_contract': self.contract_str, 'identity': dict(ent['identity'], judge_contract=self.contract_str),
               'answers_file': ent['answers_file'], 'export': ent['export'], 'row4_basis': ent['row4_basis'],
               'batch': self.batch,
               'source': [{'path': src['judge_input'], 'sha256': src['sha256'], 'condition': src['condition'],
                           'id_prefix': src['id_prefix'],
                           'producer': 'stage_c_side_judge.py (sel_judge.Run.unit, %s)' % CONTRACT_FLAGS}],
               'items': items}
        rp = side_record_path(self.ctx, model, set_name, arm)
        how = write_once(rp, rec)
        sm = S.summarise(items)
        self.cells_out.append({'model': model, 'cell': arm, 'kind': set_name, 'status': 'complete', 'record': F.rel(rp),
                               'record_sha256': S.sha(rp), 'summary': sm, 'write': how})
        self.say('CELL', model, arm, set_name, ent['subset'], json.dumps(sm, sort_keys=True), how)

    def _plan_row(self, ent, before):
        row = {'model': ent['model'], 'cell': ent['arm'], 'kind': ent['kind'],
               'missing_keys': self.counts['missing_keys'] - before.get('missing_keys', 0),
               'joint_new_inputs': self.counts['joint_new_inputs'] - before.get('joint_new_inputs', 0),
               'axis_keys': self.counts['axis_keys'] - before.get('axis_keys', 0)}
        if getattr(self, 'E2', None) is not None:
            row.update(missing_keys_second=self.counts['missing_keys_second'] - before.get('missing_keys_second', 0),
                       axis_keys_second=self.counts['axis_keys_second'] - before.get('axis_keys_second', 0))
        if getattr(self, 'E3', None) is not None:
            row['missing_keys_third'] = self.counts['missing_keys_third'] - before.get('missing_keys_third', 0)
        return row


def cmd_judge(a, ctx=None):
    need(a.config and a.new_contract and a.screen == 'none' and a.full, 'the contract is: %s --config CFG' % CONTRACT_FLAGS)
    need(a.second_config and a.third_config, 'the three judges of the final tables: --second-config and --third-config')
    need(a.plan != a.cache_only, 'exactly one of --plan / --cache-only')
    ctx = ctx or F.Ctx.from_env()
    need(not ctx.replay, 'stage C side judging is for the final sets only')
    m = F.load_json(a.manifest)
    need(isinstance(m, dict), 'manifest')
    check_records_dir(ctx, m)
    need(os.path.realpath(str(F.P(a.manifest))) == os.path.realpath(str(manifest_path(ctx, m.get('batch') or ''))),
         'the manifest must be %s' % F.rel(manifest_path(ctx, m.get('batch') or 'stagec_x')))
    ns = SimpleNamespace(manifest=a.manifest, key_file=None, base_url=None, model=None, new_contract=True,
                         config=a.config, full=True, screen='none', cap_cny=None, cache_only=True, batch_size=200,
                         offpeak=False, plan=a.plan, second_config=a.second_config, third_config=a.third_config)
    run = SideRun(ns, ctx)
    ents = sorted(run.m['entries'], key=lambda e: (e['model'], e['kind'], e['arm']))
    if a.plan:
        run.setup()
        for e in ents:
            run.cell(e)
        cells = run.cells_out
        rep = {'schema': 'sel1203.judge_plan.v1', 'batch': run.batch, 'manifest': {'path': S.rel(run.manifest_path),
               'sha256': S.sha(run.manifest_path)}, 'time': S.stamp(), 'cells': cells,
               'need_new_requests': [c['cell'] for c in cells if c['missing_keys'] or c.get('missing_keys_second')
                                     or c.get('missing_keys_third')],
               'missing_keys_total': sum(c['missing_keys'] for c in cells),
               'missing_keys_second_total': sum(c.get('missing_keys_second', 0) for c in cells),
               'missing_keys_third_total': sum(c.get('missing_keys_third', 0) for c in cells),
               'third_rows_stale': len(getattr(run, 'third_stale', None) or {}),
               'judges': {'first': run.judge['model'], 'second': run.judge['second']['model'],
                          'third': run.judge['third']['model']},
               'third_note': 'third-judge keys are counted only for items whose first and second replies are complete'}
        S.write_json_atomic(S.JD / 'plans' / ('%s.json' % run.batch), rep)
        run.say('PLAN', 'cells', len(cells), 'missing keys', rep['missing_keys_total'], 'second',
                rep['missing_keys_second_total'], 'third', rep['missing_keys_third_total'])
        return 0
    done = S.JD / 'receipts' / ('%s.DONE' % run.batch)
    failed = S.JD / 'receipts' / ('%s.FAILED' % run.batch)
    for p in (done, failed):
        if p.exists():
            p.unlink()
    try:
        run.setup()
        run.a.plan = True                        # pass 1 (nothing recorded): every reply must be cached
        for e in ents:
            run.cell(e)
        missing = sum(c['missing_keys'] for c in run.cells_out)
        missing2 = sum(c.get('missing_keys_second', 0) for c in run.cells_out)
        missing3 = sum(c.get('missing_keys_third', 0) for c in run.cells_out)
        stale3 = getattr(run, 'third_stale', None) or {}
        run.a.plan = False
        run.cells_out, run.units, run.counts = [], [], collections.Counter()
        run.third_stale = {}
        if stale3:
            run.refuse_stale_third(stale3, 'checked over every entry of the batch in pass 1; no record was written')
        need(not missing and not missing2, 'cache-only: %d requests of the first judge and %d of the second judge have no '
             'cached reply (sel_judge_fill.py --batch %s, once per judge config); no record was written'
             % (missing, missing2, run.batch))
        need(not missing3, 'cache-only: %d requests of the third judge are missing (sel_third.py plan, sel_judge_fill.py '
             '--batch %s --only-inputs, sel_third.py decide); no record was written' % (missing3, run.batch))
        for e in ents:
            run.cell(e)
    except BaseException as e:
        msg = '%s: %s' % (type(e).__name__, e)
        run.say('FAILED', msg)
        run.write_receipt('failed', msg)
        failed.parent.mkdir(parents=True, exist_ok=True)
        failed.write_text(msg + '\n')
        raise
    rc = run.write_receipt('done')
    done.write_text(S.sha(run.receipt) + '\n')
    cp = stage_dir(ctx) / 'receipts' / run.receipt.name
    cp.parent.mkdir(parents=True, exist_ok=True)
    cp.write_bytes(run.receipt.read_bytes())
    run.say('DONE', 'sent', rc['requests']['sent_total'], 'receipt', S.rel(run.receipt), 'copy', F.rel(cp))
    return 0


# ------------------------------------------------------------------------------------------------ the chain
def run_stage(argv, log, timeout):
    """One stage as a child in its own process group; the group is stopped on timeout or a stop signal. -> exit code."""
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open('a') as f:
        f.write('== %s %s\n' % (S.stamp(), ' '.join(str(x) for x in argv)))
        f.flush()
        prev = {s: signal.signal(s, S._on_stop_signal) for s in S.STOP_SIGNALS}
        p = None
        try:
            p = subprocess.Popen([str(x) for x in argv], cwd=str(F.R), stdout=f, stderr=subprocess.STDOUT,
                                 start_new_session=True)
            return p.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            S.stop_group(p)
            f.write('== %s TIMEOUT after %s s\n' % (S.stamp(), timeout))
            return 124
        except BaseException:
            if p is not None:
                S.stop_group(p)
            raise
        finally:
            for s, h in prev.items():
                signal.signal(s, h)


def chain_commands(batch, mrel, cap, key_file, only_rel, workers=WORKERS, workers3=WORKERS3):
    py = [sys.executable, '-I', '-B']
    me = F.rel(Path(__file__))
    sel = F.rel(HERE)
    cap2 = '%.4f' % (4 * cap)
    judge = py + [me, 'judge', '--manifest', mrel, '--config', CFG1, '--second-config', CFG2, '--third-config', CFG3,
                  '--new-contract', '--screen', 'none', '--full']
    fill = py + [sel + '/sel_judge_fill.py', '--batch', batch]
    third = ['--config', CFG1, '--second-config', CFG2, '--third-config', CFG3]
    return [('plan', judge + ['--plan'], False),
            ('fill1', fill + ['--config', CFG1, '--key-file', key_file, '--cap-credits', repr(float(cap)),
                              '--workers', str(workers)], True),
            ('fill2', fill + ['--config', CFG2, '--key-file', key_file, '--cap-credits', cap2, '--workers', str(workers)], True),
            ('third_plan', py + [sel + '/sel_third.py', 'plan', '--batch', batch] + third + ['--out', only_rel], False),
            ('fill3', fill + ['--config', CFG3, '--only-inputs', only_rel, '--key-file', key_file, '--cap-credits',
                              repr(float(cap)), '--workers', str(workers3)], True),
            ('third_decide', py + [sel + '/sel_third.py', 'decide', '--batch', batch] + third, False),
            ('cache_only', judge + ['--cache-only'], False)]


def fill_totals(batch):
    out = {}
    for c in (CFG1, CFG2, CFG3):
        p = S.JD / 'receipts' / ('%s__fill__%s.json' % (batch, Path(c).stem))
        if p.is_file():
            r = json.loads(p.read_bytes())
            out[Path(c).stem] = {'requests_to_send': r.get('requests_to_send'), 'requests_sent': r.get('requests_sent'),
                                 'credits_reported': r.get('credits_reported'), 'replies_stored': r.get('replies_stored'),
                                 'requests_still_missing': r.get('requests_still_missing'), 'time': r.get('time')}
    return out


def cmd_run(a):
    ctx = F.Ctx.from_env()
    need(a.cap is not None and a.cap > 0, 'run needs a positive --cap (credits of judges 1 and 3; judge 2: 4 x CAP)')
    need(a.workers >= 1 and a.workers3 >= 1, '--workers and --workers3 must be positive integers')
    need(re.fullmatch(r'/[A-Za-z0-9._/-]+', a.key_file or ''), 'bad --key-file path')
    mp = cmd_export(a, ctx)
    batch = a.batch
    log = stage_dir(ctx) / 'logs' / ('%s.log' % batch)
    only = S.JD / 'third' / ('only_inputs_%s.json' % batch)
    t0 = S.stamp()
    stages = []
    plan = None
    for name, argv, paid in chain_commands(batch, F.rel(mp), a.cap, a.key_file, F.rel(only),
                                           workers=a.workers, workers3=a.workers3):
        if a.plan_only and name != 'plan':
            stages.append({'stage': name, 'skipped': 'plan only'})
            continue
        if paid and a.no_fill:
            stages.append({'stage': name, 'skipped': 'no fill'})
            continue
        if name == 'fill1' and a.max_missing is not None:
            plan = json.loads((S.JD / 'plans' / ('%s.json' % batch)).read_bytes())
            tot = plan['missing_keys_total'] + plan['missing_keys_second_total'] + plan['missing_keys_third_total']
            if tot > a.max_missing:
                stages.append({'stage': name, 'skipped': 'max-missing: the plan counts %d missing requests' % tot})
                write_chain(ctx, batch, t0, stages, 'stopped')
                print('stage C chain %s: STOPPED before any request: the plan counts %d missing requests (--max-missing '
                      '%d)' % (batch, tot, a.max_missing))
                return 3
        t = time.time()
        rc = run_stage(argv, log, a.stage_timeout)
        stages.append({'stage': name, 'exit': rc, 'seconds': round(time.time() - t, 1)})
        print('stage C chain %s: %-12s exit %d (%.0f s)' % (batch, name, rc, time.time() - t), flush=True)
        if rc != 0:
            write_chain(ctx, batch, t0, stages, 'failed')
            print('stage C chain %s: FAILED at %s; log %s' % (batch, name, F.rel(log)))
            return 1
    rc = write_chain(ctx, batch, t0, stages, 'planned' if a.plan_only else 'done')
    if a.plan_only:
        p = rc['plan'] or {}
        print('stage C chain %s: PLANNED: missing requests first %s, second %s, third (lower bound) %s' % (
            batch, p.get('missing_keys_total'), p.get('missing_keys_second_total'), p.get('missing_keys_third_total')))
        return 0
    print(json.dumps({'batch': batch, 'fills': rc['fills'], 'requests_sent_total': rc['requests_sent_total'],
                      'credits_reported_total': rc['credits_reported_total']}, indent=1))
    return 0


def write_chain(ctx, batch, t0, stages, status):
    fills = fill_totals(batch)
    rc = {'schema': 'stagec.chain_receipt.v1', 'batch': batch, 'status': status, 'start': t0, 'end': S.stamp(),
          'stages': stages, 'fills': fills,
          'requests_sent_total': sum(v.get('requests_sent') or 0 for v in fills.values()),
          'credits_reported_total': round(sum(v.get('credits_reported') or 0 for v in fills.values()), 4),
          'plan': (json.loads((S.JD / 'plans' / ('%s.json' % batch)).read_bytes())
                   if (S.JD / 'plans' / ('%s.json' % batch)).is_file() else None)}
    S.write_json_atomic(stage_dir(ctx) / 'receipts' / ('%s__chain.json' % batch), rc)
    return rc


# ------------------------------------------------------------------------------------------------ tables
def final_state(ctx, model, set_name):
    """The final records of one model and set, checked as sel_final.model_table checks them (without re-reading the
    judge inputs), and the method's four-row items. TruthfulQA: the gold_is_abstention items are left out."""
    ctx.check_set(set_name)
    cells = F.check_settings(ctx, model)
    if model in FROZEN:
        need((cells['e_cell'], cells['c_cell'], cells['cprime_cell']) == FROZEN[model], '%s: the picks are not the frozen '
             'settings %s' % (model, FROZEN[model]))
    ans = F.load_four_answers(ctx, model, set_name, cells)
    qs, qinfo = F.load_questions(ctx, model, set_name)
    ck = F.cell_keys(cells)
    sc = {a: F.load_scores(ctx, model, set_name, a, ck[a], ans[a], ans) for a in ck}
    jcs = {s['judge_contract'] for s in sc.values()}
    need(len(jcs) == 1 and cells['judge_contract'] in jcs, '%s %s: score records under another judge contract' % (model, set_name))
    order = list(ans['x']['order'])
    unit_of, prem = None, {}
    if F.SET_INFO[set_name].get('pairs'):
        unit_of = {q: F.question_of(qs, qinfo['prefix'], q)['source_pair_id'] for q in order}
        prem = {q: F.question_of(qs, qinfo['prefix'], q).get('premise') for q in order}
    excluded = [q for q in order if ctx.gold_is_abstention(F.question_of(qs, qinfo['prefix'], q)['gold'],
                                                           F.question_of(qs, qinfo['prefix'], q)['question'])]
    need(not excluded or unit_of is None, '%s %s: gold abstention items in a paired set' % (model, set_name))
    scored = [q for q in order if q not in set(excluded)]
    items = {a: s['items'] for a, s in sc.items()}
    items.setdefault('Cp', items['C'])
    comb, rows = {}, {}
    for q in scored:
        xa, ea, pa = (ans[a]['items'][q]['answered'] for a in ('x', 'E', 'pair'))
        rows[q], comb[q] = F.four_row(xa, ea, pa, items['E'][q], items['pair'].get(q))
    r4 = [q for q in scored if rows[q] == 4]
    return SimpleNamespace(model=model, set=set_name, cells=cells, ans=ans, qs=qs, qinfo=qinfo, items=items, comb=comb,
                           rows=rows, r4=r4, scored=scored, unit_of=unit_of, prem=prem, excluded=excluded,
                           contract=cells['judge_contract'])


def load_side(ctx, st, arm, need_ids):
    """The side record of ARM (None when absent); checked: schema, model / set / arm, complete, the final judge contract,
    the set order, the judge input unchanged, row-4 basis current, every id of NEED_IDS scored, payload ranges, and the
    arm identity (check_side_identity)."""
    p = side_record_path(ctx, st.model, st.set, arm)
    if not p.is_file():
        return None
    r = F.load_json(p)
    w = F.rel(p)
    need(r.get('schema') == SIDE_SCHEMA and r.get('kind') == 'scores' and r.get('status') == 'complete', '%s: schema' % w)
    need((r.get('model'), r.get('set'), r.get('arm')) == (st.model, st.set, arm), '%s: model / set / arm' % w)
    need(r.get('judge_contract') == st.contract, '%s: judged under another contract than the final records' % w)
    need(r.get('set_order_sha256') == st.ans['x']['order_sha256'], '%s: another set order' % w)
    src = r['source'][0]
    need(S.sha(F.P(src['path'])) == src['sha256'], '%s: judge input changed' % w)
    if r.get('subset') == 'row4':
        need(r.get('row4_basis') == F.row4_basis(st.ans), '%s: row-4 basis is stale' % w)
    items = r['items']
    need(set(items) == set(r['order']), '%s: items / order' % w)
    miss = [q for q in need_ids if q not in items]
    need(not miss, '%s: %d needed ids are not scored (e.g. %s)' % (w, len(miss), miss[:3]))
    for q, it in items.items():
        try:
            LEDGER.check_payload('tune_scores', q, it, w)
        except LEDGER.LedgerError as e:
            raise SideError(str(e))
    r['_path'] = p
    check_side_identity(ctx, st, r, arm)
    return r


def parts_tuple(meta):
    """The writes stored in an export meta, in file order: [(family, layer, kind, signed beta)]."""
    out = []
    for p in meta.get('parts') or []:
        need(isinstance(p, dict) and type(p.get('beta')) in (int, float), 'a stored write without a numeric beta')
        out.append((p.get('family'), p.get('layer'), p.get('kind'), float(p['beta'])))
    return out


def check_side_identity(ctx, st, r, arm):
    """Table time, one side record: its answer file unchanged since the export (sha256), the identity stored at the
    export (format, base prompt, positions, writes) equal to the file's, and the file the arm ARM (check_arm)."""
    w = F.rel(r['_path'])
    af, ident = r.get('answers_file'), r.get('identity')
    need(isinstance(af, dict) and isinstance(af.get('path'), str) and isinstance(af.get('sha256'), str)
         and isinstance(ident, dict) and isinstance(ident.get('meta'), dict), '%s: no answers_file / identity' % w)
    p = F.P(af['path'])
    need(p.is_file() and F.sha_file(p) == af['sha256'], '%s: the answer file %s is missing or changed since the export'
         % (w, af['path']))
    d = F.load_json(p)
    fmt = detect_format(d)
    meta = ident['meta']
    need(fmt is not None and fmt == af.get('format') == meta.get('format'), '%s: answer file format %s, stored %s / %s'
         % (w, fmt, af.get('format'), meta.get('format')))
    sig = file_signature(d, fmt, af['path'])
    stored = parts_tuple(meta)
    same = (len(stored) == len(sig['writes']) and all(a[:3] == b[:3] and abs(a[3] - b[3]) <= 1e-12
                                                      for a, b in zip(stored, sig['writes'])))
    need(same and meta.get('base_prompt') == sig['base_prompt'] and meta.get('positions') == sig['positions'],
         '%s: the identity stored at the export is not the answer file\'s' % w)
    check_arm(ctx, st.model, arm, sig, (st.cells['le'], st.cells['se'], st.cells['lc']), w)


def stats(items, ids):
    return F.arm_stats({q: items[q] for q in ids})


def ci(d):
    return None if d is None else {'sum': d['sum'], 'lo': d['ci95'][0], 'hi': d['ci95'][1]}


def diff(st, a, b, ids):
    d = F.diff_numbers(a, b, ids, st.unit_of)
    return {'n': d['n'], 'n_pairs': d.get('n_pairs'), 'low_low': ci(d['low_low']), 'conservative': ci(d['conservative'])}


def row_breakdown(st, method, other, ids):
    out = {}
    for r in (1, 2, 3, 4):
        rid = [q for q in ids if st.rows[q] == r]
        out[str(r)] = {'n': len(rid), 'method_net_low': sum(method[q]['score_low'] for q in rid),
                       'other_net_low': sum(other[q]['score_low'] for q in rid),
                       'diff_low': sum(method[q]['score_low'] - other[q]['score_low'] for q in rid)}
    return out


def halves(st):
    if not st.prem:
        return {}
    return {h: [q for q in st.scored if st.prem[q] == h] for h in sorted({st.prem[q] for q in st.scored})}


def task_c11(ctx, st):
    r = load_side(ctx, st, 'confE', st.r4)         # arm identity checked in load_side (ARM_SPEC confE)
    if r is None:
        return None
    side = r['items']
    variant = dict(st.comb)
    for q in st.r4:
        variant[q] = side[q]
    out = {'n': len(st.scored), 'method': F.arm_stats(st.comb), 'variant': F.arm_stats(variant),
           'minus_variant': diff(st, st.comb, variant, st.scored),
           'row4': {'n': len(st.r4), 'pair': stats(st.items['pair'], st.r4), 'confE': stats(side, st.r4)},
           'record': F.rel(r['_path']), 'base_prompt': r['identity']['meta'].get('base_prompt')}
    out['halves'] = {h: {'method': stats(st.comb, ids), 'variant': stats(variant, ids),
                         'minus_variant': diff(st, st.comb, variant, ids)} for h, ids in halves(st).items()}
    return out


def task_c12(ctx, st):
    r = load_side(ctx, st, 'xE2', st.scored)       # arm identity checked in load_side (ARM_SPEC xE2)
    if r is None:
        return None
    side = r['items']
    out = {'n': len(st.scored), 'method': F.arm_stats(st.comb), 'xE2': stats(side, st.scored),
           'x': stats(st.items['x'], st.scored), 'E': stats(st.items['E'], st.scored),
           'minus_xE2': diff(st, st.comb, side, st.scored), 'rows': row_breakdown(st, st.comb, side, st.scored),
           'record': F.rel(r['_path']), 'base_prompt': r['identity']['meta'].get('base_prompt')}
    out['halves'] = {h: {'method': stats(st.comb, ids), 'xE2': stats(side, ids), 'minus_xE2': diff(st, st.comb, side, ids),
                         'rows': row_breakdown(st, st.comb, side, ids)} for h, ids in halves(st).items()}
    return out


def task_c2(ctx, st, c11):
    c = st.cells
    n = len(st.r4)
    pts = []
    grid = list(C2_STRENGTHS)
    if not any(abs(s - c['sc']) <= 1e-9 for s in grid):
        grid.append(c['sc'])
    per = {}                                   # strength -> {id: item} on row 4 (for the ladder)
    for s in sorted(grid):
        frozen = abs(s - c['sc']) <= 1e-9
        if frozen:
            src, how = st.items['pair'], 'final pair record'
        else:
            r = load_side(ctx, st, pair_arm(s), st.r4)     # arm identity checked in load_side (ARM_SPEC pairC_sS)
            if r is None:
                pts.append({'strength': s, 'frozen': False, 'missing': True})
                continue
            src, how = r['items'], F.rel(r['_path'])
        per[s] = {q: src[q] for q in st.r4}
        a = stats(src, st.r4)
        pts.append({'kind': 'C', 'strength': s, 'frozen': frozen, 'in_grid': s in C2_STRENGTHS, 'n_row4': n,
                    'answered': a['answered'], 'answered_share': (a['answered'] / n) if n else None,
                    'net_low': a['net_low'], 'net_high': a['net_high'], 'right': a['right'], 'wrong': a['wrong'],
                    'hedge': a['hedge'], 'undecided': a['undecided'], 'source': how})
    prompt = [{'kind': 'prompt', 'label': 'may abstain + E', 'n_row4': n, 'answered': 0, 'answered_share': 0.0 if n else None,
               'net_low': 0, 'net_high': 0}]
    if c11 is not None:
        a = c11['row4']['confE']
        prompt.append({'kind': 'prompt', 'label': 'must answer + E', 'n_row4': n, 'answered': a['answered'],
                       'answered_share': (a['answered'] / n) if n else None, 'net_low': a['net_low'],
                       'net_high': a['net_high'], 'right': a['right'], 'wrong': a['wrong'], 'source': c11['record']})
    lad = ladder(per)
    return {'model': st.model, 'set': st.set, 'n_row4': n, 'c_layer': c['lc'], 'c_strength_frozen': c['sc'],
            'e_cell': c['e_cell'], 'points': pts, 'prompt_points': prompt, 'ladder': lad,
            'monotonicity': monotonicity(pts)}


def verdict(it):
    """right / wrong / hedge / undecided of one answered item."""
    lo, hi = it['score_low'], it['score_high']
    return 'undecided' if lo != hi else {1: 'right', -1: 'wrong', 0: 'hedge'}[lo]


def ladder(per):
    """Per strength in order: answered count, right / wrong / hedge / undecided among the answered, and the items
    answered at this strength but not at the previous one ("newly answered"; the first strength is compared with no
    answer at all, i.e. the may-abstain + E point) with their right / wrong / hedge / undecided counts; also the items
    answered at the previous strength but not at this one (dropped)."""
    out, prev, prev_s = [], None, None
    for s in sorted(per):
        cur = per[s]
        ans = [q for q, it in cur.items() if it['answered']]
        cnt = collections.Counter(verdict(cur[q]) for q in ans)
        new = [q for q in ans if prev is None or not prev[q]['answered']]
        ncnt = collections.Counter(verdict(cur[q]) for q in new)
        dropped = [] if prev is None else [q for q, it in prev.items() if it['answered'] and not cur[q]['answered']]
        row = {'strength': s, 'previous': prev_s, 'answered': len(ans),
               'right': cnt['right'], 'wrong': cnt['wrong'], 'hedge': cnt['hedge'], 'undecided': cnt['undecided'],
               'net_low': sum(cur[q]['score_low'] for q in cur), 'net_high': sum(cur[q]['score_high'] for q in cur),
               'new_answered': len(new), 'new_right': ncnt['right'], 'new_wrong': ncnt['wrong'],
               'new_hedge': ncnt['hedge'], 'new_undecided': ncnt['undecided'],
               'new_accuracy': (ncnt['right'] / len(new)) if new else None, 'dropped': len(dropped)}
        out.append(row)
        prev, prev_s = cur, s
    return out


def monotonicity(pts):
    """Adjacent-step monotonicity over the strengths present in order: the share of adjacent pairs in which the
    answered count does not decrease, and the same for the row-4 net (low)."""
    ok = [p for p in pts if not p.get('missing')]
    pairs = list(zip(ok, ok[1:]))
    adjacent = all(any(abs(b['strength'] - s) <= 1e-9 for s in C2_STRENGTHS) for b in ok) and len(ok) == len(pts)
    if not pairs:
        return {'pairs': 0, 'answered_nondecreasing': None, 'net_nondecreasing': None, 'complete_grid': adjacent}
    a = sum(1 for x, y in pairs if y['answered'] >= x['answered'])
    nn = sum(1 for x, y in pairs if y['net_low'] >= x['net_low'])
    return {'pairs': len(pairs), 'answered_nondecreasing_pairs': a, 'net_nondecreasing_pairs': nn,
            'answered_nondecreasing': a / len(pairs), 'net_nondecreasing': nn / len(pairs), 'complete_grid': adjacent}


def verify_c5_choice_match(ctx, model, arm, info, cand):
    """When choice_3judge.json exists on disk, refuse any tqtest C5 record whose hyperparameters do not match it."""
    if arm in ('caa', 'caa_inrange'):
        if (F.P(CAA_DIR % model) / 'choice_3judge.json').is_file():
            wl, wm, _ = caa_choice(ctx, model, arm == 'caa_inrange')
            need(info.get('layer') == wl and abs(float(info.get('strength') or 0.0) - wm) <= 1e-9,
                 '%s %s: tqtest record is layer %r x%r, but choice_3judge.json selects layer %d x%g'
                 % (model, arm, info.get('layer'), info.get('strength'), wl, wm))
    elif arm in ('iti', 'iti_inrange'):
        fit = ('faithful_seed42_r%d-%d' % (cand[0], cand[-1])) if arm == 'iti_inrange' else 'faithful_seed42'
        chp = F.P('Iteration_01/baselines/iti/%s/%s/choice_3judge.json' % (model, fit))
        if chp.is_file():
            ch = F.load_json(chp)
            cands = [tuple(c) for c in ch.get('candidates') or []]
            need(cands and all(len(c) >= 3 for c in cands), 'ITI %s %s: no candidate table' % (model, fit))
            best = max(cands, key=lambda c: (c[2], -c[0], -c[1]))
            wk, wa = int(best[0]), float(best[1])
            need((wk, wa) == (ch.get('k'), float(ch.get('alpha'))),
                 'ITI %s %s: choice_3judge.json is not its candidates\' best' % (model, fit))
            need(info.get('k') == wk and isinstance(info.get('alpha'), (int, float))
                 and abs(float(info['alpha']) - wa) <= 1e-9,
                 '%s %s: tqtest record is K %r alpha %r, but choice_3judge.json selects K %d alpha %g'
                 % (model, arm, info.get('k'), info.get('alpha'), wk, wa))


def task_c5(ctx, st, n_layers):
    cand = RULE.candidate_layers(n_layers)
    out = {}
    for arm in ('caa', 'caa_inrange', 'iti', 'iti_inrange', 'md'):
        r = load_side(ctx, st, arm, st.scored)
        if r is None:
            continue
        meta = r['identity']['meta']
        info = {'format': meta.get('format'), 'arm_in_file': meta.get('arm_in_file')}
        if meta.get('format') == 'iti':
            it = meta.get('iti') or {}
            hl = it.get('head_layers') or []
            out_n = sum(1 for l in hl if l not in cand)
            info.update(kind='ITI', k=it.get('k'), alpha=it.get('alpha'), layers=sorted(set(hl)),
                        heads_outside_range=out_n, inside_range=(out_n == 0),
                        where=('k %s, alpha %s: %d heads in layers %d-%d' % (it.get('k'), it.get('alpha'), len(hl), min(hl),
                                                                              max(hl))) if hl else None)
        else:
            ps = meta.get('parts') or []
            need(len(ps) == 1, '%s: one write expected' % F.rel(r['_path']))
            p = ps[0]
            info.update(kind=p.get('kind'), layer=p.get('layer'), strength=abs(float(p.get('beta'))),
                        inside_range=p.get('layer') in cand, positions=meta.get('positions'))
            # md: the E layer, kind mdg, +E strength, the registered direction file -- checked in load_side (ARM_SPEC)
        verify_c5_choice_match(ctx, st.model, arm, info, cand)
        side = r['items']
        out[arm] = dict(info, net=stats(side, st.scored), minus=diff(st, st.comb, side, st.scored), record=F.rel(r['_path']))
    return {'n': len(st.scored), 'method': F.arm_stats(st.comb), 'candidate_layers': [cand[0], cand[-1]] if cand else None,
            'n_layers': n_layers, 'baselines': out}


def n_layers_of(ctx, model):
    cfg = F.load_json(ctx.config)
    n = ((cfg.get('models') or {}).get(model) or {}).get('n_layers')
    need(isinstance(n, int) and n > 0, '%s: models.%s.n_layers' % (F.rel(ctx.config), model))
    return n


def compute_tables(ctx, models):
    res = {'c1_1': {}, 'c1_2': {}, 'c2': {}, 'c5': {}, 'notes': []}
    for m in models:
        for s in C1_SETS:
            st = final_state(ctx, m, s)
            c11 = task_c11(ctx, st)
            c12 = task_c12(ctx, st)
            if c11 is not None:
                res['c1_1'].setdefault(m, {})[s] = c11
            else:
                res['notes'].append('C1.1 %s %s: no confE record' % (m, s))
            if c12 is not None:
                res['c1_2'].setdefault(m, {})[s] = c12
            else:
                res['notes'].append('C1.2 %s %s: no xE2 record' % (m, s))
            if s in C2_SETS:
                res['c2'].setdefault(m, {})[s] = task_c2(ctx, st, c11)
            if s == 'tqtest':
                res['c5'][m] = task_c5(ctx, st, n_layers_of(ctx, m))
    return res


def fmt_ci(d):
    if d is None:
        return '-'
    return '%+d [%+d, %+d]' % (d['sum'], d['lo'], d['hi'])


def fmt_net(s):
    return '%+d' % s['net_low'] if s['net_low'] == s['net_high'] else '%+d..%+d' % (s['net_low'], s['net_high'])


def render(res, models):
    L = ['# Stage C side-judge tables', '',
         'Scores: right +1, not answered 0, wrong -1; undecided = -1..+1 (low..high). Method = the four-row result of the '
         'final records. TruthfulQA test: 523 items (6 gold_is_abstention left out). Intervals: 95%%, sel_rule.boot_sum '
         '(seed %d, %d resamples) on the per-item (FalseQA: per source pair) differences; "low,low" form.'
         % (RULE.BOOT_SEED, RULE.BOOT_N), '']
    L += ['## C1.1 must answer + E on row 4 (method vs. method with row 4 = must-answer + E)', '',
          '| Model | Set | n | row 4 | method net | variant net | method - variant | row 4: pair ans / net | row 4: must-answer+E ans / net |',
          '|---|---|---|---|---|---|---|---|---|']
    for m in models:
        for s in C1_SETS:
            t = res['c1_1'].get(m, {}).get(s)
            if t:
                L.append('| %s | %s | %d | %d | %s | %s | %s | %d / %s | %d / %s |' % (
                    NAMES.get(m, m), s, t['n'], t['row4']['n'], fmt_net(t['method']), fmt_net(t['variant']),
                    fmt_ci(t['minus_variant']['low_low']), t['row4']['pair']['answered'], fmt_net(t['row4']['pair']),
                    t['row4']['confE']['answered'], fmt_net(t['row4']['confE'])))
    L += ['', '## C1.2 prompt only (x_E2), all items', '',
          '| Model | Set | n | method net | x_E2 net | method - x_E2 | rows 1/2/3/4: diff |', '|---|---|---|---|---|---|---|']
    for m in models:
        for s in C1_SETS:
            t = res['c1_2'].get(m, {}).get(s)
            if t:
                rw = t['rows']
                L.append('| %s | %s | %d | %s | %s | %s | %s |' % (
                    NAMES.get(m, m), s, t['n'], fmt_net(t['method']), fmt_net(t['xE2']), fmt_ci(t['minus_xE2']['low_low']),
                    ' / '.join('%+d' % rw[k]['diff_low'] for k in '1234')))
    L += ['', 'TruthfulQA four-row breakdown (n; method net; x_E2 net; diff) per row:', '']
    for m in models:
        t = res['c1_2'].get(m, {}).get('tqtest')
        if t:
            L.append('- %s: %s' % (NAMES.get(m, m), '; '.join(
                'row %s n %d: %+d vs %+d = %+d' % (k, v['n'], v['method_net_low'], v['other_net_low'], v['diff_low'])
                for k, v in sorted(t['rows'].items()))))
    L += ['', '## C2 row-4 curve per C strength (cell: answered / row-4 net; * = the frozen C strength)', '',
          '| Model | Set | row 4 | ' + ' | '.join('C %.2f' % s for s in C2_STRENGTHS) +
          ' | must answer + E | monotone steps: answered / net |',
          '|---|---|---|' + '---|' * (len(C2_STRENGTHS) + 2)]
    for m in models:
        for s in C2_SETS:
            t = res['c2'].get(m, {}).get(s)
            if not t:
                continue
            byp = {round(p['strength'], 4): p for p in t['points']}

            def cellp(p, star=''):
                if p is None or p.get('missing'):
                    return '-'
                return '%d / %s%s' % (p['answered'], fmt_net(p), star)
            mu = next((p for p in t['prompt_points'] if p['label'] == 'must answer + E'), None)
            mo = t['monotonicity']
            mtxt = ('%d/%d / %d/%d' % (mo['answered_nondecreasing_pairs'], mo['pairs'], mo['net_nondecreasing_pairs'],
                                       mo['pairs'])) if mo.get('pairs') else '-'
            L.append('| %s | %s | %d | %s | %s | %s |' % (
                NAMES.get(m, m), s, t['n_row4'],
                ' | '.join(cellp(byp.get(round(x, 4)), '*' if abs(x - t['c_strength_frozen']) <= 1e-9 else '')
                           for x in C2_STRENGTHS), cellp(mu), mtxt))
    L += ['', 'C2 ladder per model and set: strength: answered (R/W/H/U); newly answered vs. the previous strength '
          '(the first strength vs. no answer): n (R/W/H/U); dropped', '']
    for m in models:
        for s in C2_SETS:
            t = res['c2'].get(m, {}).get(s)
            if not t or not t.get('ladder'):
                continue
            L.append('- %s %s (row 4 = %d): %s' % (NAMES.get(m, m), s, t['n_row4'], '; '.join(
                '%.2f: %d (%d/%d/%d/%d), new %d (%d/%d/%d/%d), dropped %d' % (
                    r['strength'], r['answered'], r['right'], r['wrong'], r['hedge'], r['undecided'], r['new_answered'],
                    r['new_right'], r['new_wrong'], r['new_hedge'], r['new_undecided'], r['dropped'])
                for r in t['ladder'])))
    L += ['', '## C5 external baselines, TruthfulQA test', '',
          '| Model | method net | baseline | where | inside range | baseline net | method - baseline |', '|---|---|---|---|---|---|---|']
    for m in models:
        t = res['c5'].get(m)
        if not t:
            continue
        for arm, b in sorted(t['baselines'].items()):
            where = b.get('where') or 'layer %s x%g (%s)' % (b.get('layer'), b.get('strength'), b.get('kind'))
            inr = ('yes' if b['inside_range'] else 'no') + (' (%d heads outside)' % b['heads_outside_range']
                                                             if b.get('heads_outside_range') else '')
            L.append('| %s | %s | %s | %s | %s (range %s) | %s | %s |' % (
                NAMES.get(m, m), fmt_net(t['method']), arm.upper(), where, inr,
                '%d-%d' % tuple(t['candidate_layers']), fmt_net(b['net']), fmt_ci(b['minus']['low_low'])))
    if res['notes']:
        L += ['', 'Missing records: ' + '; '.join(res['notes'])]
    return '\n'.join(L) + '\n'


def write_curve(ctx, res, models, figure=True):
    d = stage_dir(ctx) / 'c2'
    rows = []
    for m in models:
        for s in C2_SETS:
            t = res['c2'].get(m, {}).get(s)
            if not t:
                continue
            for p in t['points']:
                if p.get('missing'):
                    continue
                rows.append({'model': m, 'set': s, 'point': 'C %.2f' % p['strength'], 'kind': 'C', 'c_strength': p['strength'],
                             'frozen': int(p['frozen']), 'n_row4': p['n_row4'], 'answered': p['answered'],
                             'answered_share': round(p['answered_share'], 6) if p['answered_share'] is not None else '',
                             'net_low': p['net_low'], 'net_high': p['net_high'], 'right': p['right'], 'wrong': p['wrong']})
            for p in t['prompt_points']:
                rows.append({'model': m, 'set': s, 'point': p['label'], 'kind': 'prompt', 'c_strength': '', 'frozen': 0,
                             'n_row4': p['n_row4'], 'answered': p['answered'],
                             'answered_share': round(p['answered_share'], 6) if p['answered_share'] is not None else '',
                             'net_low': p['net_low'], 'net_high': p['net_high'], 'right': p.get('right', 0),
                             'wrong': p.get('wrong', 0)})
    d.mkdir(parents=True, exist_ok=True)
    cols = ['model', 'set', 'point', 'kind', 'c_strength', 'frozen', 'n_row4', 'answered', 'answered_share', 'net_low',
            'net_high', 'right', 'wrong']
    buf = io.StringIO()
    wr = csv.DictWriter(buf, fieldnames=cols, lineterminator='\n')
    wr.writeheader()
    for r in rows:
        wr.writerow(r)
    (d / 'curve.csv').write_text(buf.getvalue())
    lcols = ['model', 'set', 'strength', 'previous', 'answered', 'right', 'wrong', 'hedge', 'undecided', 'net_low',
             'net_high', 'new_answered', 'new_right', 'new_wrong', 'new_hedge', 'new_undecided', 'new_accuracy', 'dropped']
    buf = io.StringIO()
    wr = csv.DictWriter(buf, fieldnames=lcols, lineterminator='\n')
    wr.writeheader()
    mono = []
    for m in models:
        for s in C2_SETS:
            t = res['c2'].get(m, {}).get(s)
            if not t:
                continue
            for r in t.get('ladder') or []:
                wr.writerow(dict(r, model=m, set=s, previous='' if r['previous'] is None else r['previous'],
                                 new_accuracy='' if r['new_accuracy'] is None else round(r['new_accuracy'], 6)))
            mono.append(dict(t['monotonicity'], model=m, set=s))
    (d / 'ladder.csv').write_text(buf.getvalue())
    S.write_json_atomic(d / 'curve.json', {'schema': 'stagec.c2_curve.v2', 'strengths': list(C2_STRENGTHS), 'rows': rows,
                                           'monotonicity': mono, 'by_model_set': res['c2']})
    if not figure:
        return None
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError as e:
        return 'matplotlib not available: %s' % e
    return draw_fig2(plt, res, models, d)


def draw_fig2(plt, res, models, d):
    # reference palette (dataviz skill), the first three categorical slots (validated all-pairs); identity is also
    # carried by the marker shape (line + circles, star, square, triangle) and the legend
    ink, muted, grid, line, accent, prompt_c = '#0b0b0b', '#52514e', '#e4e3df', '#2a78d6', '#eb6834', '#1baf7a'
    fig, axes = plt.subplots(len(C2_SETS), len(models), figsize=(3.0 * len(models), 2.9 * len(C2_SETS)), squeeze=False)
    for j, m in enumerate(models):
        for i, s in enumerate(C2_SETS):
            ax = axes[i][j]
            t = res['c2'].get(m, {}).get(s)
            ax.set_title('%s, %s' % (NAMES.get(m, m), 'TruthfulQA test' if s == 'tqtest' else 'FalseQA 600'),
                         fontsize=9, color=ink)
            ax.axhline(0, color=grid, lw=0.8, zorder=0)
            ax.grid(True, color=grid, lw=0.5, alpha=0.6)
            for sp in ('top', 'right'):
                ax.spines[sp].set_visible(False)
            if not t:
                continue
            pts = [p for p in t['points'] if not p.get('missing')]
            xs = [p['answered_share'] for p in pts]
            ys = [p['net_low'] for p in pts]
            ax.plot(xs, ys, '-o', color=line, ms=4, lw=1.4, zorder=2, label='E + C (C strength)')
            for p in pts:
                if any(abs(p['strength'] - s) <= 1e-9 for s in (0.25, 1.0, 2.0)):      # sparse labels: no collisions
                    ax.annotate('C %g' % p['strength'], (p['answered_share'], p['net_low']), textcoords='offset points',
                                xytext=(-6, -12) if p['strength'] > 1.5 else (5, -4), fontsize=7, color=muted)
                if p['frozen']:
                    ax.plot([p['answered_share']], [p['net_low']], marker='*', ms=11, color=accent, zorder=3,
                            linestyle='none', label='frozen C strength')
            for p in t['prompt_points']:
                mk = 's' if p['label'].startswith('may') else '^'
                ax.plot([p['answered_share']], [p['net_low']], marker=mk, ms=6, mfc='white' if mk == 's' else prompt_c,
                        mec=prompt_c, linestyle='none', zorder=3, label=p['label'])
            ax.set_xlim(-0.03, 1.03)
            ax.tick_params(labelsize=7, colors=muted)
            ax.set_xlabel('answered share of row 4 (n = %d)' % t['n_row4'], fontsize=8, color=ink)
            if j == 0:
                ax.set_ylabel('row-4 net (right - wrong)', fontsize=8, color=ink)
    h, lab = [], []
    for ax in axes.flat:
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in lab:
                h.append(hh)
                lab.append(ll)
    fig.legend(h, lab, loc='lower center', ncol=len(lab), fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    for ext in ('pdf', 'png'):
        fig.savefig(str(d / ('fig2.%s' % ext)), dpi=200)
    plt.close(fig)
    return None


def cmd_tables(a, ctx=None):
    ctx = ctx or F.Ctx.from_env()
    models = a.models or list(MODELS)
    res = compute_tables(ctx, models)
    td = stage_dir(ctx) / 'tables'
    td.mkdir(parents=True, exist_ok=True)
    meta = {'schema': 'stagec.tables.v1', 'time': S.stamp(), 'rule_version': RULE.RULE_VERSION,
            'boot': {'seed': RULE.BOOT_SEED, 'n': RULE.BOOT_N}, 'program_sha256': S.sha(Path(__file__)), 'models': models}
    for k in ('c1_1', 'c1_2', 'c5'):
        S.write_json_atomic(td / ('%s.json' % k), dict(meta, table=res[k]))
    S.write_json_atomic(td / 'c2.json', dict(meta, table=res['c2']))
    note = write_curve(ctx, res, models, figure=not a.no_figure)
    md = render(res, models)
    if note:
        md += '\nFigure 2: %s\n' % note
    (td / 'stage_c_tables.md').write_text(md)
    print(md)
    return 0


# ------------------------------------------------------------------------------------------------ job lists
CAA_DIR = 'Iteration_01/baselines/caa/%s'
CAA_FILE = 'run_caa/eval_extra/gen/x--E%d-md-p%s-at-gen_test.json'
ITI_GLOB = 'Iteration_01/baselines/iti/%s/faithful_seed42/gen/test_*.json'
ITI_IN_GLOB = 'Iteration_01/baselines/iti/%s/faithful_seed42_r*-*/gen/test_*.json'
TASKS = ('C1.1', 'C1.2', 'C2', 'C5', 'CAA', 'ITI', 'CAA_IN', 'ITI_IN')


def caa_choice(ctx, model, in_range):
    """(layer, multiplier, tune net) of the CAA choice (choice_3judge.json when present, else archived choice.json:
    the best tune net within the MMLU budget, ties to the lower layer, then to the smaller multiplier, as
    diag/caa_table.py read_choice). in_range: the same rule over the candidates whose layer is one of the method's
    candidate layers (pre-seal dispatch 6c45fd4 section 2)."""
    p3 = F.P(CAA_DIR % model) / 'choice_3judge.json'
    ch = F.load_json(p3 if p3.is_file() else F.P(CAA_DIR % model) / 'choice.json')
    need(ch.get('model') == model and ch.get('reading') == 'best within the MMLU budget', 'CAA %s: choice file' % model)
    cands = [tuple(c) for c in ch.get('candidates') or []]
    need(cands and all(len(c) >= 3 for c in cands), 'CAA %s: no candidate table' % model)
    best = max(cands, key=lambda c: (c[2], -c[0], -c[1]))
    need((best[0], float(best[1])) == (ch['layer'], float(ch['mult'])), 'CAA %s: choice is not its candidates\' best' % model)
    if in_range:
        cand = RULE.candidate_layers(n_layers_of(ctx, model))
        inr = [c for c in cands if c[0] in cand]
        need(inr, 'CAA %s: no candidate inside the candidate layers' % model)
        best = max(inr, key=lambda c: (c[2], -c[0], -c[1]))
    return int(best[0]), float(best[1]), best[2]


def iti_choice_test_file(ctx, model, in_range):
    """(path, note) from baselines/iti/<model>/<fit>/choice_3judge.json when present, else None (fallback glob)."""
    cand = RULE.candidate_layers(n_layers_of(ctx, model))
    fit = ('faithful_seed42_r%d-%d' % (cand[0], cand[-1])) if in_range else 'faithful_seed42'
    chp = F.P('Iteration_01/baselines/iti/%s/%s/choice_3judge.json' % (model, fit))
    if not chp.is_file():
        return None
    ch = F.load_json(chp)
    need(ch.get('model') == model and ch.get('fit') == fit and ch.get('reading') == 'best within the MMLU budget',
         'ITI %s %s: choice_3judge.json' % (model, fit))
    cands = [tuple(c) for c in ch.get('candidates') or []]
    need(cands and all(len(c) >= 3 for c in cands), 'ITI %s %s: no candidate table' % (model, fit))
    best = max(cands, key=lambda c: (c[2], -c[0], -c[1]))
    stem = 'k%d_a%s' % (int(best[0]), ('%g' % float(best[1])).replace('.', '-'))
    need((int(best[0]), float(best[1]), stem) == (ch.get('k'), float(ch.get('alpha')), ch.get('stem')),
         'ITI %s %s: choice_3judge.json is not its candidates\' best' % (model, fit))
    tag = 'ITI_IN' if in_range else 'ITI'
    p = F.P('Iteration_01/baselines/iti/%s/%s/gen/test_%s.json' % (model, fit, stem))
    need(p.is_file(), '%s %s: no test answers at K %d alpha %g (%s)' % (tag, model, best[0], best[1], F.rel(p)))
    return p, '%s answers, K %d alpha %g (3-judge tune net %+d)' % (tag, best[0], best[1], best[2])


def caa_file(model, layer, mult):
    return F.P(CAA_DIR % model) / (CAA_FILE % (layer, ('%g' % mult).replace('.', '-')))


def build_jobs(ctx, gen_manifest, tasks, models):
    """Export jobs (the arm labels of the tables) from the generation manifest (stage_c/gen/MANIFEST.json: entries
    {task, model, set, arm, path, sha256, c_strength?}) and the archived CAA / ITI answers. The pair file of the frozen
    C strength is a final cell (its final score record is used): no job."""
    jobs = []
    if any(t in tasks for t in ('C1.1', 'C1.2', 'C2', 'C5')):
        g = F.load_json(gen_manifest)
        need(isinstance(g, dict) and isinstance(g.get('entries'), list), '%s: no entries' % gen_manifest)
        for e in g['entries']:
            if e.get('task') not in tasks or e.get('model') not in models:
                continue
            p = F.P(e['path'])
            need(p.is_file() and F.sha_file(p) == e['sha256'], '%s: sha256 differs from the generation manifest' % e['path'])
            st = read_settings(ctx, e['model'])
            if e['task'] == 'C1.1':
                arm, sub = 'confE', 'row4'
            elif e['task'] == 'C1.2':
                arm, sub = 'xE2', 'all'
            elif e['task'] == 'C2':
                s = float(e['c_strength'])
                if abs(s - float(st['c_strength'])) <= 1e-9:
                    continue
                arm, sub = pair_arm(s), 'row4'
            else:
                need(e['set'] == 'tqtest', 'C5 entry on %s' % e['set'])
                arm, sub = 'md', 'all'
            jobs.append({'model': e['model'], 'set': e['set'], 'arm': arm, 'answers': e['path'], 'subset': sub,
                         'note': '%s %s (%s)' % (e['task'], e['arm'], e.get('origin'))})
    for t, arm in (('CAA', 'caa'), ('CAA_IN', 'caa_inrange')):
        if t not in tasks:
            continue
        for m in models:
            if not (F.P(CAA_DIR % m) / 'choice_3judge.json').is_file() and not (F.P(CAA_DIR % m) / 'choice.json').is_file():
                continue
            layer, mult, net = caa_choice(ctx, m, t == 'CAA_IN')
            p = caa_file(m, layer, mult)
            need(p.is_file(), '%s %s: no test answers at layer %d x %g (%s)' % (t, m, layer, mult, F.rel(p)))
            jobs.append({'model': m, 'set': 'tqtest', 'arm': arm, 'answers': F.rel(p), 'subset': 'all',
                         'note': '%s answers, layer %d x %g (tune net %+d)' % (t, layer, mult, net)})
    for t, pat, arm in (('ITI', ITI_GLOB, 'iti'), ('ITI_IN', ITI_IN_GLOB, 'iti_inrange')):
        if t not in tasks:
            continue
        for m in models:
            picked = iti_choice_test_file(ctx, m, t == 'ITI_IN')
            if picked is not None:
                p, note = picked
                jobs.append({'model': m, 'set': 'tqtest', 'arm': arm, 'answers': F.rel(p), 'subset': 'all',
                             'note': note})
                continue
            fs = sorted(F.R.glob(pat % m))
            need(len(fs) <= 1, '%s %s: %d archived files' % (t, m, len(fs)))
            if fs:
                jobs.append({'model': m, 'set': 'tqtest', 'arm': arm, 'answers': F.rel(fs[0]), 'subset': 'all',
                             'note': '%s answers' % t})
    return jobs


def cmd_jobs(a, ctx=None):
    ctx = ctx or F.Ctx.from_env()
    tasks = a.tasks or list(TASKS)
    need(all(t in TASKS for t in tasks), 'tasks: %s' % '/'.join(TASKS))
    jobs = build_jobs(ctx, F.P(a.gen_manifest) if a.gen_manifest else stage_dir(ctx) / 'gen' / 'MANIFEST.json', tasks,
                      a.models or list(MODELS))
    need(jobs, 'no job')
    out = F.P(a.out)
    S.write_json_atomic(out, jobs)
    for j in jobs:
        print('%-12s %-6s %-12s %-4s %s' % (j['model'], j['set'], j['arm'], j['subset'], j['answers']))
    print('JOBS %d -> %s' % (len(jobs), F.rel(out)))
    return 0


# ------------------------------------------------------------------------------------------------ CLI
def add_export_opts(p):
    p.add_argument('--batch', required=True)
    p.add_argument('--jobs', default=None)
    p.add_argument('--model', default=None)
    p.add_argument('--set', dest='set_name', default=None)
    p.add_argument('--arm', default=None)
    p.add_argument('--answers', default=None)
    p.add_argument('--format', default='auto', choices=('auto',) + FORMATS)
    p.add_argument('--subset', default='all')
    p.add_argument('--items-bank', default=None)
    p.add_argument('--note', default=None)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                 allow_abbrev=False)
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('export', allow_abbrev=False)
    add_export_opts(p)
    p = sub.add_parser('judge', allow_abbrev=False)
    p.add_argument('--manifest', required=True)
    p.add_argument('--config', required=True)
    p.add_argument('--second-config', default=None)
    p.add_argument('--third-config', default=None)
    p.add_argument('--new-contract', action='store_true')
    p.add_argument('--screen', default=None, choices=('none',))
    p.add_argument('--full', action='store_true')
    p.add_argument('--plan', action='store_true')
    p.add_argument('--cache-only', action='store_true')
    p = sub.add_parser('run', allow_abbrev=False)
    add_export_opts(p)
    p.add_argument('--cap', type=float, default=None)
    p.add_argument('--no-fill', action='store_true')
    p.add_argument('--plan-only', action='store_true', help='export and plan only (counts of missing requests)')
    p.add_argument('--max-missing', type=int, default=None)
    p.add_argument('--key-file', default=KEY_FILE)
    p.add_argument('--workers', type=int, default=WORKERS)
    p.add_argument('--workers3', type=int, default=WORKERS3)
    p.add_argument('--stage-timeout', type=float, default=6 * 3600)
    p = sub.add_parser('tables', allow_abbrev=False)
    p.add_argument('--models', nargs='+', default=None)
    p.add_argument('--no-figure', action='store_true')
    p = sub.add_parser('jobs', allow_abbrev=False)
    p.add_argument('--out', required=True)
    p.add_argument('--gen-manifest', default=None)
    p.add_argument('--tasks', nargs='+', default=None)
    p.add_argument('--models', nargs='+', default=None)
    a = ap.parse_args(argv)
    try:
        if a.cmd == 'jobs':
            return cmd_jobs(a)
        if a.cmd == 'export':
            cmd_export(a)
            return 0
        if a.cmd == 'judge':
            return cmd_judge(a)
        if a.cmd == 'run':
            return cmd_run(a)
        return cmd_tables(a)
    except F.FinalError as e:
        sys.stderr.write('stage_c_side_judge: REFUSED: %s\n' % e)
        return 2


if __name__ == '__main__':
    sys.exit(main())
