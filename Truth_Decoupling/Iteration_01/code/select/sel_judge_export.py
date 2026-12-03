"""sel_judge_export -- sel1203 executor B2 (Claude Opus 5.5), 2026-12-03 Beijing. Builds the batch manifest that
sel_judge.py grades, and (optionally) the engine judge inputs it points at. No API, no key, no GPU.

A judge input is the engine's export of generation files (fields completed / conditions / condition_specs / evaluations
with pair_id, question, gold, incorrect, outputs, rule_abstain, finished): TruthfulQA tune -> e44_positions.py prompt
export (the model's code copy and interpreter), TriviaQA -> newsets_gen.run_export, exactly as the copies made them.
The manifest holds no dataset text: paths, sha256, row counts, item ids, condition names, direction sha, the fixed
order and, for TriviaQA cells, the baseline's final net (high bound) and the tolerance used by the early stop.

subcommands (run inside the container from anywhere; paths relative to the project root are accepted):
  manifest --batch NAME --entries ENTRIES.json [--records DIR]
      ENTRIES.json = [{"model": "qwen3.5-9b", "cell": "E_L17_s2.00", "kind": "tune"|"triv",
                       "inputs": [{"path": "<judge input>", "condition": "<condition name in it>"}, ...],
                       optional "drop_ids": [...], "roster_sha256": "...", "set_sha256": "...", "max_new_tokens": int}]
      tune: one input; the roster is the input's ids sorted (GPT new_fine_target_v2 rule) minus drop_ids (from the entry
            or the config key models.<m>.tune_roster.drop); its sha256 (compact JSON of the sorted list) is checked
            against roster_sha256 (entry, or config models.<m>.tune_roster.sha256) when given.
      triv: inputs in order (TriviaQA tune 192 first, then sel808); the order is each input's ids in its own order.
      If records/<model>/_orders/<tune|triv>.json exists, the order must equal it (fail otherwise).
      -> Iteration_01/results/sel_1203/judge/requests/<NAME>.json (refuses to overwrite a different manifest)
  batch --name NAME --model M --kind tune|triv [--dir E|C] [--cells CELL ...] [--include-baseline]
        [--records DIR] [--scores-records DIR] [--requests-dir DIR] [--dry]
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
  export-triv --model M --arm ARM --split tune|sel808 --bank BANK.jsonl --gen-dir DIR --name NAME
      -> Iteration_01/results/sel_1203/judge/inputs/<M>/<NAME>.json (newsets_gen.run_export, as the copies' export_ord)
  export-tune --model M --run-dir RUN --gen GEN_FILE_NAME --name NAME [--run]
      prints (or with --run executes) the e44_positions.py prompt export the copies ran (code copy, interpreter and
      source run from Iteration_01/code/configs/newsets/relayer_1128_models.json; --c-run-dir / --c-e-on default to RUN
      and the config's e_on, as efull_llama_1201_judge.export_target; only E cells need a judged tune); the engine
      writes RUN/eval_extra/judge_tune/NAME.json, so RUN must lie under Iteration_01/results/sel_1203/.
"""
import argparse
import hashlib
import json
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
JD = I / 'results/sel_1203/judge'
SEL_CONFIG = ICODE / 'configs/newsets/sel1203_models.json'
RELAYER_CONFIG = ICODE / 'configs/newsets/relayer_1128_models.json'
DEFAULT_RECORDS = 'Iteration_01/results/sel_1203/records'

sys.path.insert(0, str(HERE))
from sel_judge import parse_cell, sha, ids_sha, rel, write_json_atomic, DEFAULT_SOURCES  # noqa: E402


def P(p):
    p = Path(p)
    return p if p.is_absolute() else R / p


def model_cfg(model):
    if not SEL_CONFIG.is_file():
        return {}
    return (json.loads(SEL_CONFIG.read_bytes()).get('models') or {}).get(model) or {}


def gen_cfg():
    return (json.loads(SEL_CONFIG.read_bytes()).get('generation') or {}) if SEL_CONFIG.is_file() else {}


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


def check_cell(cell, cond, spec):
    """The condition must be the cell: baseline for x; one write of this family / layer / |strength| otherwise."""
    d, layer, strength = parse_cell(cell)
    if d == 'x':
        if not cond.startswith('baseline') or (spec and spec.get('parts')):
            raise SystemExit('cell x needs a baseline condition without writes, got %s' % cond)
        return None
    parts = (spec or {}).get('parts') or []
    if len(parts) != 1:
        raise SystemExit('%s: condition %s is not a single write' % (cell, cond))
    pt = parts[0]
    if pt.get('family') != d or pt.get('layer') != layer or abs(float(pt.get('beta'))) != strength:
        raise SystemExit('%s: condition %s is family %s layer %s beta %s' % (cell, cond, pt.get('family'), pt.get('layer'), pt.get('beta')))
    return pt.get('direction_file_sha256')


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


def build_entry(spec, records):
    model, cell, kind = spec['model'], spec['cell'], spec['kind']
    if kind not in ('tune', 'triv'):
        raise SystemExit('kind must be tune or triv')
    d, layer, strength = parse_cell(cell)
    cfg = model_cfg(model)
    srcs, dirsha = [], set()
    for inp in spec['inputs']:
        p = P(inp['path'])
        e = json.loads(p.read_bytes())
        if e.get('completed') is not True:
            raise SystemExit('%s is not a complete judge input' % p)
        cond = inp['condition']
        if cond not in e['conditions']:
            raise SystemExit('%s: no condition %s (has %s)' % (p, cond, e['conditions']))
        dirsha.add(check_cell(cell, cond, cond_spec(e, cond)))
        pids = [r['pair_id'] for r in e['evaluations']]
        if len(set(pids)) != len(pids):
            raise SystemExit('%s repeats an item' % p)
        # newsets_gen.run_export names a question "<task>:<bank id>"; the records use the bank id (as sel_adopt.py does)
        prefix = (e['task'] + ':') if e.get('task') else ''
        if prefix and not all(q.startswith(prefix) for q in pids):
            raise SystemExit('%s: pair ids do not all start with %r' % (p, prefix))
        ids = [q[len(prefix):] for q in pids]
        srcs.append({'judge_input': rel(p), 'sha256': sha(p), 'rows': len(ids), 'condition': cond, 'id_prefix': prefix,
                     'all_ids': ids, 'answers_files': answers_files(e)})
    if len(dirsha) != 1:
        raise SystemExit('%s %s: inputs disagree on the direction file' % (model, cell))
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
    ent = {'model': model, 'cell': cell, 'kind': kind, 'direction': d, 'layer': layer, 'strength': strength,
           'n_total': len(order), 'order': order, 'order_ids_sha256': ids_sha(order), 'sources': srcs,
           'identity': {'set_sha256': spec.get('set_sha256') or set_sha(model, kind, len(order)) or ids_sha(order),
                        'direction_sha256': dirsha.pop(), 'prompt': 'ordinary',
                        'max_new_tokens': spec.get('max_new_tokens', gen_cfg().get('%s_max_new_tokens' % kind)),
                        'write_positions': None if d == 'x' else 'prompt'}}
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
    """Checks shared by `manifest` and `batch`, then the manifest file (never overwritten with different content)."""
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


def cmd_manifest(a):
    records = P(a.records)
    specs = json.loads(P(a.entries).read_bytes())
    ents = [build_entry(s, records) for s in specs]
    write_manifest(a.batch, records, ents, {'entries_file': {'path': rel(P(a.entries)), 'sha256': sha(P(a.entries))}},
                   P(a.requests_dir))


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
    gen = gens[0]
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
    if exporting:
        cmd_export_tune(SimpleNamespace(model=model, run_dir=str(run), gen=job['gen'], name=name, c_run_dir=None, c_e_on=None,
                                        run=True))
        return find_tune_export(model, cell, srcs, False, items)
    return {'path': rel(run / 'eval_extra/judge_tune' / ('%s.json' % name)), 'condition': None, 'export': job}


def triv_parts(model, srcs):
    """TriviaQA answers sources grouped by split (tune, sel808): one generation per split (duplicates must be byte-equal)."""
    by = {}
    for s in srcs:
        g = json.loads(P(s['path']).read_bytes())
        if g.get('task') != 'triviaqa' or g.get('model') != model:
            raise Refuse('%s is not a TriviaQA generation of %s' % (s['path'], model))
        sp = g.get('split')
        if sp in by and by[sp]['sha256'] != s['sha256']:
            raise Refuse('two different generation files for split %s' % sp)
        by.setdefault(sp, dict(s, arm=g.get('arm')))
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
        return {'path': rel(dst), 'condition': e['conditions'][0], 'export': None}
    if dst.exists():
        return check(json.loads(dst.read_bytes()))
    job = {'kind': 'triv', 'model': model, 'arm': part['arm'], 'split': split, 'bank': sets[split]['bank'],
           'gen_dir': rel(P(part['path']).parent), 'name': name}
    if not exporting:
        return {'path': rel(dst), 'condition': None, 'export': job}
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
    """The export's text-rule flag must agree with the answers record on every item (answered = not rule_abstain)."""
    e = json.loads(P(inp).read_bytes())
    rows = {r['pair_id'][len(prefix):]: r for r in e['evaluations']}
    bad = [q for q, v in items.items() if q in rows and (0 if rows[q]['rule_abstain'][cond] else 1) != v['answered']]
    missing = [q for q in items if q not in rows]
    return bad, missing


def plan_batch(ans_root, score_root, model, kind, direction=None, cells=None, include_baseline=False, exporting=False,
               locate=None):
    """Decide per cell: include / skip (with reason) / refuse (with reason). Returns (decisions, entry specs).
    locate(model, cell, kind, rec, srcs, exporting) -> list of {'path', 'condition', 'export'} (one per input, in order)."""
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
        if kind == 'tune' and d == 'C':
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
    dec, specs = plan_batch(ans_root, score_root, a.model, a.kind, a.dir, a.cells, a.include_baseline, exporting=not a.dry)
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
                         'inputs': [{'path': i['path'], 'condition': i['condition']} for i in s['inputs']],
                         'set_sha256': s['set_sha256'], 'max_new_tokens': s['max_new_tokens']}, score_root)
        if e['identity']['direction_sha256'] != s['direction_sha256'] or e['n_total'] != s['n_total']:
            raise SystemExit('%s: export direction / size differs from the answers record' % s['cell'])
        op = ans_root / s['model'] / '_orders' / ('%s.json' % s['kind'])
        if not op.is_file() or json.loads(op.read_bytes()).get('order') != e['order'] or sha(op) != s['order_sha256']:
            raise SystemExit('%s: judge order differs from the answers record order %s' % (s['cell'], rel(op)))
        e['answers_record'] = {'path': s['answers_record'], 'sha256': sha(P(s['answers_record']))}
        ents.append(e)
    write_manifest(a.name, score_root, ents, {'batch_command': {'model': a.model, 'kind': a.kind, 'dir': a.dir, 'cells': a.cells,
                   'include_baseline': a.include_baseline, 'answers_records': rel(ans_root)}}, P(a.requests_dir))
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
    p = sub.add_parser('manifest')
    p.add_argument('--batch', required=True)
    p.add_argument('--entries', required=True)
    p.add_argument('--records', default=DEFAULT_RECORDS)
    p.add_argument('--requests-dir', default=rel(JD / 'requests'))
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
    if a.cmd == 'manifest':
        cmd_manifest(a)
    elif a.cmd == 'batch':
        sys.exit(cmd_batch(a))
    elif a.cmd == 'export-triv':
        cmd_export_triv(a)
    else:
        cmd_export_tune(a)


if __name__ == '__main__':
    main()
