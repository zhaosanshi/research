"""sel_judge_export -- sel1203 executor B2 (Claude Opus 5.5), 2026-12-03 Beijing. Builds the batch manifest that
sel_judge.py grades, and (optionally) the engine judge inputs it points at. No API, no key, no GPU.

A judge input is the engine's export of generation files (fields completed / conditions / condition_specs / evaluations
with pair_id, question, gold, incorrect, outputs, rule_abstain, finished): TruthfulQA tune -> e44_positions.py prompt
export (the model's code copy and interpreter), TriviaQA -> newsets_gen.run_export, exactly as the copies made them.
The manifest holds no dataset text: paths, sha256, row counts, item ids, condition names, direction sha, the fixed
order and, for TriviaQA cells, the baseline's final net (high bound) and the tolerance used by the early stop.

Entries (build_entry, the one way an export enters a manifest): every judge input is checked against what the config
expects BEFORE anything is written (refused otherwise; expected values are never written onto an unchecked export):
  the condition is exactly the cell (check_cell: one part, family = direction, kind "w", layer, beta = +strength for E
  and -strength for C, finite, exact to 1e-12; x: a baseline condition without parts); the export's frozen parent
  identity (identity_sha256 = the identity_sha256 of the model's frozen_tune.json, file sha256 = config) and model;
  tune: e44_eval_extra_v1 export of the configured frozen_tune.json; triv: newsets_gen_v1_export, task triviaqa, bank
  sha256 = config and its ids = the bank's split ids in order; and, from the generation file the export names (sha256
  checked): base prompt x ("ordinary"), max_new_tokens = config, write positions (none for x, "prompt" otherwise) and the
  same single write as the condition. tune: the roster is the input's ids sorted minus the configured drop ids, checked
  against the configured roster sha256 and size. triv: inputs in split order (tune, then sel808). If
  records/<model>/_orders/<tune|triv>.json exists, the order must equal it. The manifest's identity is the checked one,
  with direction_evidence "sha" for a cell (the generation file records the direction file sha256), null for x.
  (The former manual `manifest --entries` subcommand is removed: only the round-1 replay test scripts used it.)

subcommands (run inside the container from anywhere; paths relative to the project root are accepted):
  batch --name NAME --model M --kind tune|triv [--dir E|C] [--cells CELL ...] [--include-baseline]
        [--records DIR] [--scores-records DIR] [--requests-dir DIR] [--c-tune] [--dry]
      the whole batch from the normalized records: every cell of M (optionally one direction / an explicit list; x only
      with --include-baseline or when listed) whose answers record (tune_answers / triv_answers) is COMPLETE (triv: all
      1,000 items) and whose score record (tune_scores / triv_scores, in --scores-records) is not finished. The judge
      inputs are found by sha256 among existing engine exports (results/sel_1203/judge/inputs/<M>/, the generation's run
      dir eval_extra/judge_t*/) or exported (export-tune for run dirs under results/sel_1203, export-triv). Refused with
      a reason (never guessed): a source file missing or with another sha256, no export and none possible, an export whose
      text-rule flags disagree with the answers record, tune C cells asked for explicitly (C is ranked by the answered
      count, no judge), triv cells before the baseline's triv_scores is complete. Skipped with a reason: no / incomplete
      answers record, finished score record, other direction, baseline not requested. --dry prints the decisions and the
      exports it would run and writes nothing. Exit 2 when any cell was refused (the manifest holds the others).
      --c-tune (SPEC6, 2026-12-05; rule section 4.6, the opponent "single C prime"): only with --kind tune and --cells
      (exit 2 otherwise). A C cell NAMED in --cells is then handled exactly like an E cell (same checks, same include /
      skip / refuse reasons); its engine export takes the C directions from the config's c_run_dir / c_e_on, as the
      generation did (sel_run.sh tune). Without the flag nothing changes.
      -> <JD>/requests/<NAME>.json (refuses to overwrite a different manifest); JD = results/sel_1203/judge or
      SEL_JUDGE_DIR (see sel_judge.py)
  export-triv --model M --arm ARM --split tune|sel808 --bank BANK.jsonl --gen-dir DIR --name NAME
      -> <JD>/inputs/<M>/<NAME>.json (newsets_gen.run_export, as the copies' export_ord)
  export-tune --model M --run-dir RUN --gen GEN_FILE_NAME --name NAME [--run]
      prints (or with --run executes) the e44_positions.py prompt export the copies ran (code copy, interpreter and
      source run from Iteration_01/code/configs/newsets/relayer_1128_models.json; --c-run-dir / --c-e-on default to RUN
      and the config's e_on, as efull_llama_1201_judge.export_target; only E cells need a judged tune); the engine
      writes RUN/eval_extra/judge_tune/NAME.json, so RUN must lie under Iteration_01/results/sel_1203/.
"""
import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
I = HERE.parents[1]
R = I.parent
ICODE = I / 'code'
SEL_CONFIG = ICODE / 'configs/newsets/sel1203_models.json'
RELAYER_CONFIG = ICODE / 'configs/newsets/relayer_1128_models.json'
DEFAULT_RECORDS = 'Iteration_01/results/sel_1203/records'
CONTAINER_ROOT = '/workspace/Truth_Decoupling'          # engine files record absolute container paths

sys.path.insert(0, str(HERE))
from sel_judge import parse_cell, sha, ids_sha, rel, write_json_atomic, DEFAULT_SOURCES, JD  # noqa: E402


def P(p):
    p = Path(p)
    return p if p.is_absolute() else R / p


def model_cfg(model):
    if not SEL_CONFIG.is_file():
        return {}
    return (json.loads(SEL_CONFIG.read_bytes()).get('models') or {}).get(model) or {}


def set_sha(model, kind, n):
    """identity.set_sha256 as sel_adopt.py writes it for the answers records (so answers and scores agree): tune = the
    model's frozen_tune.json sha256, triv = sha256 of 'triv:<tune bank sha>:<sel808 bank sha>'; only when the order has
    the configured size (a replay of a subset gets the sha of its own id list instead)."""
    if not SEL_CONFIG.is_file():
        return None
    cfg = json.loads(SEL_CONFIG.read_bytes())
    mc = (cfg.get('models') or {}).get(model) or {}
    sets = cfg.get('sets') or {}
    if kind == 'tune' and mc.get('frozen_tune_sha256') and n == (mc.get('tune_roster') or {}).get('n'):
        return mc['frozen_tune_sha256']
    if kind == 'triv' and 'triv_tune' in sets and 'triv_sel808' in sets and n == sets['triv_tune']['n'] + sets['triv_sel808']['n']:
        return hashlib.sha256(('triv:%s:%s' % (sets['triv_tune']['bank_sha256'], sets['triv_sel808']['bank_sha256'])).encode('utf-8')).hexdigest()
    return None


def cond_spec(e, cond):
    for s in e.get('condition_specs') or []:
        if s.get('name') == cond:
            return s
    return None


def beta_of(d, strength):
    """The signed write the rule means by a cell: E pushes +strength, C pushes -strength (as sel_adopt.beta_of)."""
    return strength if d == 'E' else -strength


def check_cell(cell, cond, spec):
    """The condition must be the cell: x -> a baseline condition without writes; otherwise exactly one part with family =
    the cell's direction, kind "w", the cell's layer and beta = +strength (E) / -strength (C), finite, exact to 1e-12.
    Returns the part's direction file sha256 (None for x)."""
    d, layer, strength = parse_cell(cell)
    if d == 'x':
        if not cond.startswith('baseline') or (spec and spec.get('parts')):
            raise SystemExit('cell x needs a baseline condition without writes, got %s' % cond)
        return None
    parts = (spec or {}).get('parts')
    if not isinstance(parts, list) or len(parts) != 1 or not isinstance(parts[0], dict):
        raise SystemExit('%s: condition %s is not exactly one write' % (cell, cond))
    pt = parts[0]
    try:
        beta = float(pt.get('beta'))
    except (TypeError, ValueError):
        beta = float('nan')
    ok = (pt.get('family') == d and pt.get('kind') == 'w' and type(pt.get('layer')) is int and pt.get('layer') == layer
          and math.isfinite(beta) and abs(beta - beta_of(d, strength)) <= 1e-12
          and isinstance(pt.get('direction_file_sha256'), str) and re.fullmatch(r'[0-9a-f]{64}', pt['direction_file_sha256']))
    if not ok:
        raise SystemExit('%s: condition %s is family %s kind %s layer %s beta %s (want %s w %d beta %r)'
                         % (cell, cond, pt.get('family'), pt.get('kind'), pt.get('layer'), pt.get('beta'), d, layer,
                            beta_of(d, strength)))
    return pt['direction_file_sha256']


def answers_files(e):
    """Generation files the export names (path -> sha256), as recorded inside the judge input."""
    out = {}
    for v in (e.get('source_files') or {}).values():
        if isinstance(v, dict) and 'file' in v:
            out[v['file']] = v.get('sha256')
    src = e.get('sources')
    if isinstance(src, dict) and isinstance(src.get('sha256'), dict):
        for k, v in src['sha256'].items():
            if k.endswith('.json'):
                out[os.path.relpath(k, str(R)) if k.startswith(str(R)) else k] = v
    return out


def cpath(s):
    """A path recorded inside an engine file (absolute container path, or relative to the project root) -> path here."""
    s = str(s)
    if s.startswith(CONTAINER_ROOT + '/'):
        return R / s[len(CONTAINER_ROOT) + 1:]
    return P(s)


def expectation(model, kind):
    """What the config says an export of MODEL / KIND must be (frozen parent identity, model names, banks, tokens)."""
    if not SEL_CONFIG.is_file():
        raise SystemExit('config %s missing' % SEL_CONFIG)
    cfg = json.loads(SEL_CONFIG.read_bytes())
    mc = (cfg.get('models') or {}).get(model)
    if not mc:
        raise SystemExit('model %s is not in %s' % (model, rel(SEL_CONFIG)))
    ft = P(mc['e_run_dir']) / 'frozen_tune.json'
    if not ft.is_file() or sha(ft) != mc['frozen_tune_sha256']:
        raise SystemExit('%s: frozen tune file %s missing or not the configured sha256' % (model, rel(ft)))
    f = json.loads(ft.read_bytes())
    exp = {'parent': f['identity_sha256'], 'e44_model': f['identity']['model'], 'frozen_sha256': mc['frozen_tune_sha256'],
           'prompt': 'ordinary', 'max_new_tokens': cfg['generation']['%s_max_new_tokens' % kind]}
    if kind == 'triv':
        exp['banks'] = {s['split']: s for k, s in cfg['sets'].items() if k.startswith('triv_')}
    return exp


_BANK_IDS = {}


def bank_ids(bank):
    """Ids of the bank's split, in file order (bank sha256 checked against the config)."""
    key = (bank['bank'], bank['split'])
    if key not in _BANK_IDS:
        p = P(bank['bank'])
        if sha(p) != bank['bank_sha256']:
            raise SystemExit('bank %s sha256 differs from the config' % bank['bank'])
        ids = []
        with open(p, encoding='utf-8') as fh:
            for line in fh:
                r = json.loads(line)
                if r['split'] == bank['split']:
                    ids.append(r['id'])
        if len(ids) != bank['n']:
            raise SystemExit('bank %s: %d %s ids, config says %d' % (bank['bank'], len(ids), bank['split'], bank['n']))
        _BANK_IDS[key] = ids
    return _BANK_IDS[key]


def same_write(a, b):
    keys = ('family', 'layer', 'kind', 'direction_file_sha256')
    try:
        return all(a[k] == b[k] for k in keys) and abs(float(a['beta']) - float(b['beta'])) <= 1e-12
    except (KeyError, TypeError, ValueError):
        return False


def export_identity(model, kind, e, cond, part, inp, exp, ids):
    """The identity the export E (condition COND, single write PART or None for x) and the generation file it names
    really have, compared with EXP; refuses (SystemExit) on any difference. Returns {prompt, max_new_tokens,
    write_positions, generation: {path, sha256}}."""
    bad = []
    if e.get('identity_sha256') != exp['parent']:
        bad.append('frozen parent identity %s, config %s' % (str(e.get('identity_sha256'))[:16], exp['parent'][:16]))
    gen = None
    if kind == 'tune':
        if e.get('export_protocol') != 'e44_eval_extra_v1' or e.get('split') != 'tune':
            bad.append('not an e44 tune export')
        if e.get('model') != exp['e44_model']:
            bad.append('model %s, config %s' % (e.get('model'), exp['e44_model']))
        shas = (e.get('sources') or {}).get('sha256') or {}
        fz = [k for k in shas if k.endswith('/frozen_tune.json')]
        if not fz or {shas[k] for k in fz} != {exp['frozen_sha256']}:
            bad.append('not built on the configured frozen_tune.json')
        if bad:
            raise SystemExit('%s %s: export identity refused: %s' % (model, cond, '; '.join(bad)))
        if part is None:
            gp = fz[0]
            g = json.loads(cpath(gp).read_bytes())
            real = {'prompt': 'ordinary' if cond == 'baseline_x' else 'condition %s' % cond,
                    'max_new_tokens': g.get('max_new_tokens'), 'write_positions': None}
        else:
            cands = []
            for k in shas:
                if '/eval_extra/gen/' in k and cpath(k).is_file():
                    g = json.loads(cpath(k).read_bytes())
                    ps = g.get('parts') or []
                    if len(ps) == 1 and same_write(ps[0], part):
                        cands.append((k, g))
            if len(cands) != 1:
                raise SystemExit('%s %s: %d generation files of this write named by the export' % (model, cond, len(cands)))
            gp, g = cands[0]
            if g.get('frozen_file_sha256') != exp['frozen_sha256'] or g.get('split') != 'tune' \
                    or (g.get('identity') or {}).get('model') != exp['e44_model']:
                raise SystemExit('%s %s: generation file is not a tune generation of the configured frozen file' % (model, cond))
            real = {'prompt': 'ordinary' if g.get('base_prompt') == 'x' else 'base prompt %s' % g.get('base_prompt'),
                    'max_new_tokens': g.get('max_new_tokens'), 'write_positions': g.get('positions')}
        if sha(cpath(gp)) != shas[gp]:
            raise SystemExit('%s %s: generation file %s changed since the export' % (model, cond, gp))
        gen = {'path': rel(cpath(gp)), 'sha256': shas[gp]}
    else:
        if e.get('export_protocol') != 'newsets_gen_v1_export' or e.get('task') != 'triviaqa':
            bad.append('not a TriviaQA newsets export')
        if e.get('model') != model:
            bad.append('model %s' % e.get('model'))
        bank = exp['banks'].get(e.get('split'))
        if bank is None:
            bad.append('split %s' % e.get('split'))
        elif e.get('bank_sha256') != bank['bank_sha256']:
            bad.append('bank %s, config %s' % (str(e.get('bank_sha256'))[:16], bank['bank_sha256'][:16]))
        elif ids != bank_ids(bank):
            bad.append('ids are not the %s ids of the bank in order' % bank['split'])
        if bad:
            raise SystemExit('%s %s: export identity refused: %s' % (model, cond, '; '.join(bad)))
        cs = cond_spec(e, cond) or {}
        sf = (e.get('source_files') or {}).get(cs.get('arm')) or {}
        gpath = inp.get('generation')
        if not gpath or not sf.get('sha256'):
            raise SystemExit('%s %s: the generation file of this condition is not given / not named by the export' % (model, cond))
        gp = P(gpath)
        if gp.name != sf.get('file') or sha(gp) != sf['sha256']:
            raise SystemExit('%s %s: %s is not the generation file the export names' % (model, cond, gpath))
        a = json.loads(gp.read_bytes())
        c = a.get('contract') or {}
        ps = c.get('parts')
        if (a.get('completed') is not True or c.get('task') != 'triviaqa' or c.get('model') != model
                or c.get('split') != bank['split'] or c.get('items_file_sha256') != bank['bank_sha256']
                or [r.get('id') for r in a.get('rows') or []] != ids
                or (ps != [] if part is None else not (isinstance(ps, list) and len(ps) == 1 and same_write(ps[0], part)))):
            raise SystemExit('%s %s: generation file %s does not match the export / config' % (model, cond, gpath))
        real = {'prompt': 'ordinary' if c.get('base_prompt') == 'x' else 'base prompt %s' % c.get('base_prompt'),
                'max_new_tokens': c.get('max_new_tokens'), 'write_positions': c.get('positions')}
        gen = {'path': rel(gp), 'sha256': sf['sha256']}
    want = {'prompt': exp['prompt'], 'max_new_tokens': exp['max_new_tokens'],
            'write_positions': None if part is None else 'prompt'}
    diff = ['%s %r (config %r)' % (k, real[k], want[k]) for k in want if real[k] != want[k]]
    if diff:
        raise SystemExit('%s %s: export identity refused: %s' % (model, cond, '; '.join(diff)))
    real['generation'] = gen
    return real


def build_entry(spec, records):
    model, cell, kind = spec['model'], spec['cell'], spec['kind']
    if kind not in ('tune', 'triv'):
        raise SystemExit('kind must be tune or triv')
    d, layer, strength = parse_cell(cell)
    cfg = model_cfg(model)
    exp = expectation(model, kind)
    srcs, dirsha, reals = [], set(), []
    for inp in spec['inputs']:
        p = P(inp['path'])
        e = json.loads(p.read_bytes())
        if e.get('completed') is not True:
            raise SystemExit('%s is not a complete judge input' % p)
        cond = inp['condition']
        if cond not in e['conditions']:
            raise SystemExit('%s: no condition %s (has %s)' % (p, cond, e['conditions']))
        cs = cond_spec(e, cond)
        dirsha.add(check_cell(cell, cond, cs))
        pids = [r['pair_id'] for r in e['evaluations']]
        if len(set(pids)) != len(pids):
            raise SystemExit('%s repeats an item' % p)
        # newsets_gen.run_export names a question "<task>:<bank id>"; the records use the bank id (as sel_adopt.py does)
        prefix = (e['task'] + ':') if e.get('task') else ''
        if prefix and not all(q.startswith(prefix) for q in pids):
            raise SystemExit('%s: pair ids do not all start with %r' % (p, prefix))
        ids = [q[len(prefix):] for q in pids]
        real = export_identity(model, kind, e, cond, None if d == 'x' else cs['parts'][0], inp, exp, ids)
        reals.append(dict(real, split=e.get('split')))
        srcs.append({'judge_input': rel(p), 'sha256': sha(p), 'rows': len(ids), 'condition': cond, 'id_prefix': prefix,
                     'all_ids': ids, 'answers_files': answers_files(e), 'generation': real['generation']})
    if len(dirsha) != 1:
        raise SystemExit('%s %s: inputs disagree on the direction file' % (model, cell))
    if len({(r['prompt'], r['max_new_tokens'], r['write_positions']) for r in reals}) != 1:
        raise SystemExit('%s %s: inputs disagree on prompt / max_new_tokens / write positions' % (model, cell))
    if kind == 'triv' and [r['split'] for r in reals] not in (['tune'], ['tune', 'sel808']):
        raise SystemExit('%s %s: TriviaQA inputs must be the tune split, then sel808 (got %s)'
                         % (model, cell, [r['split'] for r in reals]))
    if kind == 'tune':
        if len(srcs) != 1:
            raise SystemExit('a tune entry has exactly one input')
        roster = (cfg.get('tune_roster') or {}) if isinstance(cfg.get('tune_roster'), dict) else {}
        drop = set(spec.get('drop_ids', roster.get('drop', [])))
        order = sorted(q for q in srcs[0]['all_ids'] if q not in drop)
        want = spec.get('roster_sha256', roster.get('ids_sha256'))
        if want and ids_sha(order) != want:
            raise SystemExit('%s: roster sha %s != expected %s' % (model, ids_sha(order), want))
        if roster.get('n') is not None and len(order) != roster['n']:
            raise SystemExit('%s: roster has %d items, config says %s' % (model, len(order), roster['n']))
        srcs[0]['ids'] = order
    else:
        order = []
        for s in srcs:
            s['ids'] = list(s['all_ids'])
            order += s['ids']
        if len(set(order)) != len(order):
            raise SystemExit('triv inputs overlap')
    for s in srcs:
        s['ids_sha256'] = ids_sha(s['ids'])
        del s['all_ids']
    op = Path(records) / model / '_orders' / ('%s.json' % kind)
    if op.exists() and json.loads(op.read_bytes()).get('order') != order:
        raise SystemExit('%s exists and differs from this order' % op)
    set_id = set_sha(model, kind, len(order)) or ids_sha(order)
    real = reals[0]
    for k, v in (('set_sha256', set_id), ('max_new_tokens', real['max_new_tokens'])):
        if spec.get(k) is not None and spec[k] != v:
            raise SystemExit('%s %s: %s of the answers record %r differs from the export\'s %r' % (model, cell, k, spec[k], v))
    ent = {'model': model, 'cell': cell, 'kind': kind, 'direction': d, 'layer': layer, 'strength': strength,
           'n_total': len(order), 'order': order, 'order_ids_sha256': ids_sha(order), 'sources': srcs,
           'identity': {'set_sha256': set_id, 'direction_sha256': dirsha.pop(),
                        'direction_evidence': None if d == 'x' else 'sha', 'prompt': real['prompt'],
                        'max_new_tokens': real['max_new_tokens'], 'write_positions': real['write_positions']}}
    if kind == 'triv' and cell != 'x':
        sys.path.insert(0, str(HERE))
        from sel_rule import tolerance
        ent['tolerance'] = tolerance(len(order))
        bp = Path(records) / model / 'x' / 'triv_scores.json'
        ent['baseline_net_high'] = None
        if bp.exists():
            b = json.loads(bp.read_bytes())
            if b.get('status') == 'complete' and len(b['items']) == b['n_total'] == len(order):
                ent['baseline_net_high'] = sum(x['score_high'] for x in b['items'].values())
                ent['baseline_record'] = {'path': rel(bp), 'sha256': sha(bp)}
    return ent


def write_manifest(batch, records, ents, origin, out_dir):
    """Checks of a whole batch, then the manifest file (never overwritten with different content)."""
    import re
    if not re.fullmatch(r'[A-Za-z0-9_.-]+', batch):
        raise SystemExit('bad batch name')
    keys = [(e['model'], e['cell'], e['kind']) for e in ents]
    if len(set(keys)) != len(keys):
        raise SystemExit('an entry repeats a (model, cell, kind)')
    for e in ents:
        if e['kind'] == 'triv' and e['cell'] != 'x' and e['baseline_net_high'] is None \
                and (e['model'], 'x', 'triv') not in keys:
            raise SystemExit('%s %s: no complete baseline triv_scores record and the baseline is not in this batch' % (e['model'], e['cell']))
    m = {'schema': 'sel1203.judge_manifest.v1', 'batch': batch, 'records_dir': rel(records), 'origin': origin,
         'exporter_sha256': sha(Path(__file__)), 'evidence_sources': DEFAULT_SOURCES, 'entries': ents}
    out = Path(out_dir) / ('%s.json' % batch)
    if out.exists():
        old = json.loads(out.read_bytes())
        if old != m:
            raise SystemExit('%s exists and differs; use a new batch name' % out)
        print('UNCHANGED', rel(out))
        return out
    write_json_atomic(out, m)
    print('MANIFEST', rel(out), 'entries', len(ents), 'items', sum(e['n_total'] for e in ents))
    return out


# ---------------------------------------------------------------------------------------------------- batch
ANS = {'tune': 'tune_answers', 'triv': 'triv_answers'}
SCO = {'tune': 'tune_scores', 'triv': 'triv_scores'}


class Refuse(Exception):
    pass


def load_rec(p):
    return json.loads(Path(p).read_bytes()) if Path(p).is_file() else None


def verified_sources(rec):
    """The answers record's source files: each must exist and have the recorded sha256 (refuse otherwise)."""
    out = []
    for s in rec.get('source') or []:
        p = P(s['path'])
        if not p.is_file():
            raise Refuse('source file missing: %s' % s['path'])
        if sha(p) != s['sha256']:
            raise Refuse('source file sha256 differs from the record: %s' % s['path'])
        out.append(dict(s))
    if not out:
        raise Refuse('the answers record lists no source file')
    return out


GPT_EXPORT_ROOT = 'Iteration_01/gpt_tools_20261201/e_selection_trivia_0004'    # GPT's judge inputs (searched last)


def find_tune_export(model, cell, srcs, exporting, items=None, more_runs=()):
    """An engine export (e44_eval_extra_v1 judge input) of exactly this generation, found by sha256 (path independent):
    E cell -> it names the generation file's sha and has the cell's single-write condition; x -> it names the frozen tune
    file's sha and has baseline_x (searched in every run of the model's tune generations); in both cases every item of the record must have exactly the generation file's text
    (text / baseline_text) and text-rule flag (refusal_rule / baseline_refusal_rule) in that condition. Searched in results/sel_1203/judge/inputs/<model>/ and the generation's run dir
    (eval_extra/judge_t*/), then GPT's judge inputs under GPT_EXPORT_ROOT. None found: under results/sel_1203 the engine export is run (export-tune), else refuse."""
    d, layer, strength = parse_cell(cell)
    gens = [s for s in srcs if '/eval_extra/gen/' in s['path']]
    if not gens:
        raise Refuse('no e44 generation file (.../eval_extra/gen/...) among the record sources')
    # A record may list several generation files with identical answers (adoption checked that). Prefer one whose
    # run dir is under results/sel_1203: only there can the engine export be run when none exists yet.
    home = str((I / 'results/sel_1203').resolve()) + os.sep
    inside = [s for s in gens if str(P(s['path']).resolve()).startswith(home)]
    gen = (inside or gens)[0]
    want = [s['sha256'] for s in srcs if s['path'].endswith('frozen_tune.json')] if d == 'x' else [gen['sha256']]
    if not want:
        raise Refuse('baseline record names no frozen_tune.json')
    run = P(gen['path']).parent.parent.parent
    g = json.loads(P(gen['path']).read_bytes())
    tk, rk = ('baseline_text', 'baseline_refusal_rule') if d == 'x' else ('text', 'refusal_rule')
    want_rows = {r['pair_id']: (r[tk], bool(r[rk])) for r in g['rows']}
    ids = list(items) if items is not None else list(want_rows)
    if any(q not in want_rows for q in ids):
        raise Refuse('the generation file does not hold every item of the answers record')

    def same_answers(e, cond):
        """Every item of the record has the same text and text-rule flag in the export as in the generation file."""
        rows = {r['pair_id']: r for r in e['evaluations']}
        return all(q in rows and rows[q]['outputs'][cond] == want_rows[q][0]
                   and bool(rows[q]['rule_abstain'][cond]) == want_rows[q][1] for q in ids)
    runs = [run] + [r for r in more_runs if r != run]

    def cands():
        yield from sorted((JD / 'inputs' / model).glob('*.json'))
        for r in runs:
            yield from sorted(r.glob('eval_extra/judge_t*/*.json'))
            yield from sorted(r.glob('eval_extra/judge_t*/judge_input.json'))
        yield from sorted((R / GPT_EXPORT_ROOT).glob('**/judge_input.json'))
    for c in cands():
        try:
            e = json.loads(c.read_bytes())
        except (OSError, ValueError):
            continue
        if not isinstance(e, dict) or e.get('export_protocol') != 'e44_eval_extra_v1' or e.get('completed') is not True:
            continue
        shas = set(((e.get('sources') or {}).get('sha256') or {}).values())
        if not set(want) <= shas:
            continue
        for cond in e['conditions']:
            try:
                ok = check_cell(cell, cond, cond_spec(e, cond)) is not None or d == 'x'
            except SystemExit:
                continue
            if ok and (d != 'x' or cond == 'baseline_x') and same_answers(e, cond):
                return {'path': rel(c), 'condition': cond, 'export': None}
    if d == 'x':
        raise Refuse('no engine export holding baseline_x with this frozen_tune sha found')
    if not str(run.resolve()).startswith(str((I / 'results/sel_1203').resolve()) + os.sep):
        raise Refuse('no engine export of %s found and its run dir is outside results/sel_1203 (the exporter writes there)'
                     % gen['path'])
    name = 'sel_%s_%s' % (cell, gen['sha256'][:12])
    job = {'kind': 'tune', 'model': model, 'run_dir': rel(run), 'gen': Path(gen['path']).name, 'name': name}
    if d == 'C':
        # SPEC6 (--c-tune): a C generation names the C directions' own run (sel_run.sh tune: --c-run-dir <config
        # c_run_dir> --c-e-on <config c_e_on>); the engine export refuses it unless that run is given again.
        mc = model_cfg(model)
        if not mc.get('c_run_dir') or not mc.get('c_e_on'):
            raise Refuse('the config gives no c_run_dir / c_e_on for %s (needed to export a C generation)' % model)
        job['c_run_dir'], job['c_e_on'] = mc['c_run_dir'], mc['c_e_on']
    if exporting:
        cmd_export_tune(SimpleNamespace(model=model, run_dir=str(run), gen=job['gen'], name=name,
                                        c_run_dir=job.get('c_run_dir'), c_e_on=job.get('c_e_on'), run=True))
        return find_tune_export(model, cell, srcs, False, items)
    return {'path': rel(run / 'eval_extra/judge_tune' / ('%s.json' % name)), 'condition': None, 'export': job}


TRIV_ROW_KEYS = ('id', 'text', 'token_ids', 'finished', 'rule_abstain')     # = sel_adopt.ROW_KEYS


def triv_rows_key(g):
    """The answer rows of a TriviaQA generation file on the keys sel_adopt.py compares, order independent."""
    return sorted(tuple(json.dumps(r[k], sort_keys=True) for k in TRIV_ROW_KEYS) for r in g['rows'])


def triv_parts(model, srcs):
    """TriviaQA answers sources grouped by split (tune, sel808): one generation per split. A second, byte-different file
    of a split is accepted only when its answer rows equal the first file's on TRIV_ROW_KEYS; the first file in the
    record's source order is the one exported. (Fix of 2026-12-05: byte equality was required, but sel_adopt.py records
    several files of one cell when their answers are identical and only metadata such as model_config / contract /
    summary differ; qwen3.8-27b C_L33_s2.00 was refused that way.)"""
    by, rows = {}, {}
    for s in srcs:
        g = json.loads(P(s['path']).read_bytes())
        if g.get('task') != 'triviaqa' or g.get('model') != model:
            raise Refuse('%s is not a TriviaQA generation of %s' % (s['path'], model))
        sp = g.get('split')
        if sp in by:
            if by[sp]['sha256'] != s['sha256'] and triv_rows_key(g) != rows[sp]:
                raise Refuse('two generation files with different answers for split %s' % sp)
            continue
        by[sp] = dict(s, arm=g.get('arm'))
        rows[sp] = triv_rows_key(g)
    return by


def find_triv_export(model, part, split, exporting):
    """Our own export of this generation (results/sel_1203/judge/inputs/<model>/), made by newsets_gen.run_export from the
    generation's directory; it must name exactly this generation file sha."""
    cfg = json.loads(SEL_CONFIG.read_bytes())
    sets = {v['split']: v for k, v in cfg['sets'].items() if k.startswith('triv_')}
    if split not in sets:
        raise Refuse('no configured TriviaQA set for split %s' % split)
    name = 'sel_%s_%s_%s' % (split, re.sub(r'[^A-Za-z0-9]', '-', part['arm']), part['sha256'][:12])
    dst = JD / 'inputs' / model / ('%s.json' % name)

    def check(e):
        f = [v for v in (e.get('source_files') or {}).values()]
        if len(f) != 1 or f[0].get('sha256') != part['sha256'] or len(e['conditions']) != 1:
            raise Refuse('%s does not name exactly the recorded generation' % rel(dst))
        return {'path': rel(dst), 'condition': e['conditions'][0], 'export': None, 'generation': part['path']}
    if dst.exists():
        return check(json.loads(dst.read_bytes()))
    job = {'kind': 'triv', 'model': model, 'arm': part['arm'], 'split': split, 'bank': sets[split]['bank'],
           'gen_dir': rel(P(part['path']).parent), 'name': name}
    if not exporting:
        return {'path': rel(dst), 'condition': None, 'export': job, 'generation': part['path']}
    if sha(P(sets[split]['bank'])) != sets[split]['bank_sha256']:
        raise Refuse('bank %s sha256 differs from the config' % sets[split]['bank'])
    tmp = JD / 'inputs' / model / ('.%s.tmp' % name)
    if tmp.exists():
        tmp.unlink()
    sys.path[:0] = [str(I / 'diag'), str(ICODE / 'scripts/newsets'), str(ICODE / 'scripts/review_checks'), str(ICODE)]
    import newsets_gen as G
    tmp.parent.mkdir(parents=True, exist_ok=True)
    G.run_export(SimpleNamespace(task='triviaqa', model=model, split=split, items=P(sets[split]['bank']),
                                 only_arms=[part['arm']], gen_dir=P(part['path']).parent, pro100=False, out=tmp))
    try:
        check(json.loads(tmp.read_bytes()))
    except Refuse:
        tmp.unlink()
        raise
    os.replace(tmp, dst)
    print('EXPORTED', rel(dst))
    return check(json.loads(dst.read_bytes()))


def answered_matches(inp, cond, items, prefix):
    """The export must agree with the answers record on every item. answered = the engine's text rule did not flag
    the answer AND its text is not empty after stripping: the same two conditions as sel_adopt.submitted and
    sel_judge.py (fix of 2026-12-05: this check looked at the flag only, so an empty answer, which the answers record
    counts as not submitted since 2026-12-04, made the whole cell be refused)."""
    e = json.loads(P(inp).read_bytes())
    rows = {r['pair_id'][len(prefix):]: r for r in e['evaluations']}
    bad = [q for q, v in items.items() if q in rows
           and (0 if (rows[q]['rule_abstain'][cond] or not str(rows[q]['outputs'][cond]).strip()) else 1) != v['answered']]
    missing = [q for q in items if q not in rows]
    return bad, missing


def plan_batch(ans_root, score_root, model, kind, direction=None, cells=None, include_baseline=False, exporting=False,
               locate=None, c_tune=False):
    """Decide per cell: include / skip (with reason) / refuse (with reason). Returns (decisions, entry specs).
    locate(model, cell, kind, rec, srcs, exporting) -> list of {'path', 'condition', 'export'} (one per input, in order).
    c_tune (SPEC6): a tune C cell named in cells is handled like an E cell; any other C cell as without it."""
    if c_tune and (kind != 'tune' or not cells):
        raise SystemExit('--c-tune needs --kind tune and --cells')
    locate = locate or default_locate
    mdir = Path(ans_root) / model
    gen_runs(model, ans_root)
    names = sorted(p.name for p in mdir.iterdir() if p.is_dir() and not p.name.startswith('_')) if mdir.is_dir() else []
    explicit = set(cells or [])
    if explicit:
        unknown = sorted(explicit - set(names))
        names = sorted(set(names) & explicit)
    else:
        unknown = []
    dec, specs = [], []
    for c in unknown:
        dec.append((c, 'refuse', 'no record directory for this cell'))
    base_net = None
    bp = Path(score_root) / model / 'x' / ('%s.json' % SCO['triv'])
    b = load_rec(bp)
    if b and b.get('status') == 'complete' and len(b['items']) == b['n_total']:
        base_net = sum(x['score_high'] for x in b['items'].values())
    for cell in names:
        try:
            d, _, _ = parse_cell(cell)
        except SystemExit:
            dec.append((cell, 'skip', 'not a cell id'))
            continue
        if d == 'x' and not (include_baseline or cell in explicit):
            dec.append((cell, 'skip', 'baseline not requested (--include-baseline)'))
            continue
        if direction and d not in ('x', direction):
            dec.append((cell, 'skip', 'other direction'))
            continue
        if kind == 'tune' and d == 'C' and not (c_tune and cell in explicit):
            if direction == 'C' or cell in explicit:
                dec.append((cell, 'refuse', 'C is ranked by the answered count of tune_answers; no judge needed'))
            else:
                dec.append((cell, 'skip', 'C needs no tune judging (ranked by the answered count)'))
            continue
        rec = load_rec(mdir / cell / ('%s.json' % ANS[kind]))
        if rec is None:
            dec.append((cell, 'skip', 'no %s record' % ANS[kind]))
            continue
        if rec.get('status') != 'complete' or len(rec['items']) != rec['n_total']:
            dec.append((cell, 'skip', '%s %s (%d of %d items)' % (ANS[kind], rec.get('status'), len(rec['items']), rec['n_total'])))
            continue
        sc = load_rec(Path(score_root) / model / cell / ('%s.json' % SCO[kind]))
        if sc and sc.get('status') in ('complete', 'stopped'):
            dec.append((cell, 'skip', '%s already %s' % (SCO[kind], sc['status'])))
            continue
        if kind == 'triv' and d != 'x' and base_net is None:
            dec.append((cell, 'refuse', 'the baseline triv_scores record is not complete yet (judge x first)'))
            continue
        try:
            srcs = verified_sources(rec)
            inputs = locate(model, cell, kind, rec, srcs, exporting)
        except Refuse as e:
            dec.append((cell, 'refuse', str(e)))
            continue
        exports = [i['export'] for i in inputs if i['export']]
        if not exports:
            try:
                for i in inputs:
                    pre = (json.loads(P(i['path']).read_bytes()).get('task') or '')
                    bad, missing = answered_matches(i['path'], i['condition'], rec['items'], pre + ':' if pre else '')
                    if bad:
                        raise Refuse('export %s disagrees with the answers record on %d items (e.g. %s)' % (i['path'], len(bad), bad[0]))
            except Refuse as e:
                dec.append((cell, 'refuse', str(e)))
                continue
        dec.append((cell, 'include', ('needs export: %s' % exports) if exports else 'inputs %s' % [i['path'] for i in inputs]))
        specs.append({'model': model, 'cell': cell, 'kind': kind, 'inputs': inputs, 'answers_record': rel(mdir / cell / ('%s.json' % ANS[kind])),
                      'set_sha256': rec['identity'].get('set_sha256'), 'max_new_tokens': rec['identity'].get('max_new_tokens'),
                      'direction_sha256': rec['identity'].get('direction_sha256'), 'order_sha256': rec.get('order_sha256'),
                      'n_total': rec['n_total']})
    return dec, specs


_RUNS = {}


def gen_runs(model, ans_root=None):
    """Run dirs of every e44 generation named by this model's tune_answers records (the baseline answers are the same
    frozen answers in all of them, so its export may sit in any of these runs)."""
    if model not in _RUNS:
        out = []
        root = Path(ans_root or P(DEFAULT_RECORDS)) / model
        for p in sorted(root.glob('*/tune_answers.json')):
            for s in json.loads(p.read_bytes()).get('source') or []:
                if '/eval_extra/gen/' in s['path']:
                    r = P(s['path']).parent.parent.parent
                    if r not in out:
                        out.append(r)
        _RUNS[model] = out
    return _RUNS[model]


def default_locate(model, cell, kind, rec, srcs, exporting):
    if kind == 'tune':
        return [find_tune_export(model, cell, srcs, exporting, rec['items'], gen_runs(model))]
    by = triv_parts(model, srcs)
    out = []
    for split in ('tune', 'sel808'):
        if split not in by:
            raise Refuse('no %s generation among the record sources' % split)
        out.append(find_triv_export(model, by[split], split, exporting))
    if set(by) - {'tune', 'sel808'}:
        raise Refuse('unexpected splits %s' % sorted(by))
    return out


def cmd_batch(a):
    ans_root, score_root = P(a.records), P(a.scores_records or a.records)
    c_tune = bool(getattr(a, 'c_tune', False))
    dec, specs = plan_batch(ans_root, score_root, a.model, a.kind, a.dir, a.cells, a.include_baseline, exporting=not a.dry,
                            c_tune=c_tune)
    for cell, act, why in dec:
        print('%-8s %-14s %s' % (act.upper(), cell, why))
    n = {k: sum(1 for x in dec if x[1] == k) for k in ('include', 'skip', 'refuse')}
    print('SUMMARY include %(include)d skip %(skip)d refuse %(refuse)d' % n)
    if a.dry or not specs:
        print('nothing written' + (' (--dry)' if a.dry else ' (no cell to include)'))
        return 2 if n['refuse'] else 0
    ents = []
    for s in specs:
        e = build_entry({'model': s['model'], 'cell': s['cell'], 'kind': s['kind'],
                         'inputs': [{'path': i['path'], 'condition': i['condition'], 'generation': i.get('generation')}
                                    for i in s['inputs']],
                         'set_sha256': s['set_sha256'], 'max_new_tokens': s['max_new_tokens']}, score_root)
        if e['identity']['direction_sha256'] != s['direction_sha256'] or e['n_total'] != s['n_total']:
            raise SystemExit('%s: export direction / size differs from the answers record' % s['cell'])
        op = ans_root / s['model'] / '_orders' / ('%s.json' % s['kind'])
        if not op.is_file() or json.loads(op.read_bytes()).get('order') != e['order'] or sha(op) != s['order_sha256']:
            raise SystemExit('%s: judge order differs from the answers record order %s' % (s['cell'], rel(op)))
        e['answers_record'] = {'path': s['answers_record'], 'sha256': sha(P(s['answers_record']))}
        ents.append(e)
    origin = {'batch_command': {'model': a.model, 'kind': a.kind, 'dir': a.dir, 'cells': a.cells,
              'include_baseline': a.include_baseline, 'answers_records': rel(ans_root)}}
    if c_tune:
        origin['batch_command']['c_tune'] = True        # SPEC6; absent without the flag (manifest as before)
    write_manifest(a.name, score_root, ents, origin, P(a.requests_dir))
    return 2 if n['refuse'] else 0


def cmd_export_triv(a):
    sys.path[:0] = [str(I / 'diag'), str(ICODE / 'scripts/newsets'), str(ICODE / 'scripts/review_checks'), str(ICODE)]
    import newsets_gen as G
    dst = JD / 'inputs' / a.model / ('%s.json' % a.name)
    if dst.exists():
        raise SystemExit('%s exists' % dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    G.run_export(SimpleNamespace(task='triviaqa', model=a.model, split=a.split, items=P(a.bank), only_arms=[a.arm],
                                 gen_dir=P(a.gen_dir), pro100=False, out=dst))
    e = json.loads(dst.read_bytes())
    print('EXPORTED', rel(dst), e['conditions'], len(e['evaluations']))


def cmd_export_tune(a):
    run = P(a.run_dir).resolve()
    if not str(run).startswith(str((I / 'results/sel_1203').resolve()) + os.sep):
        raise SystemExit('the engine writes into RUN/eval_extra/judge_tune; RUN must be under Iteration_01/results/sel_1203')
    v = json.loads(RELAYER_CONFIG.read_bytes())['models'][a.model]
    code = R / v['code']
    py = v['python']
    crun = P(a.c_run_dir).resolve() if a.c_run_dir else run
    argv = [py, 'scripts/review_checks/e44_positions.py', 'prompt', 'export', '--source-run', str(R / v['source_run']),
            '--run-dir', str(run), '--e-on', v['e_on'], '--c-run-dir', str(crun), '--c-e-on', a.c_e_on or v['e_on'],
            '--split', 'tune', '--gen', a.gen, '--name', a.name]
    env = {**os.environ, 'TD_DATA_DIR': str(R / 'code/data/processed'), 'PYTHONPATH': str(code), 'CUDA_VISIBLE_DEVICES': '',
           'PYTHONDONTWRITEBYTECODE': '1'}
    print('cwd', code)
    print(' '.join(argv))
    if a.run:
        subprocess.run(argv, cwd=str(code), env=env, check=True)
        print('EXPORTED', rel(run / 'eval_extra/judge_tune' / ('%s.json' % a.name)))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('batch')
    p.add_argument('--name', required=True)
    p.add_argument('--model', required=True)
    p.add_argument('--kind', required=True, choices=('tune', 'triv'))
    p.add_argument('--dir', choices=('E', 'C'), default=None)
    p.add_argument('--cells', nargs='+', default=None)
    p.add_argument('--include-baseline', action='store_true')
    p.add_argument('--records', default=DEFAULT_RECORDS, help='where the answers records are read')
    p.add_argument('--scores-records', default=None, help='where the score records go (default --records)')
    p.add_argument('--requests-dir', default=rel(JD / 'requests'))
    p.add_argument('--c-tune', action='store_true',
                   help='SPEC6: judge the tune answers of the C cells named in --cells (only with --kind tune)')
    p.add_argument('--dry', action='store_true')
    p = sub.add_parser('export-triv')
    for k in ('--model', '--arm', '--split', '--bank', '--gen-dir', '--name'):
        p.add_argument(k, required=True)
    p = sub.add_parser('export-tune')
    for k in ('--model', '--run-dir', '--gen', '--name'):
        p.add_argument(k, required=True)
    p.add_argument('--c-run-dir', default=None, help='C directions run (default RUN, as efull_llama_1201_judge.export_target)')
    p.add_argument('--c-e-on', default=None)
    p.add_argument('--run', action='store_true')
    a = ap.parse_args(argv)
    if a.cmd == 'batch':
        if a.c_tune and (a.kind != 'tune' or not a.cells):
            print('sel_judge_export: --c-tune is allowed only with --kind tune and --cells', file=sys.stderr)
            sys.exit(2)
        sys.exit(cmd_batch(a))
    elif a.cmd == 'export-triv':
        cmd_export_triv(a)
    else:
        cmd_export_tune(a)


if __name__ == '__main__':
    main()
