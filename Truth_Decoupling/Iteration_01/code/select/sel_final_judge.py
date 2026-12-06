"""sel_final_judge.py -- sel1203 round 3, executor X3 (Claude Opus 5.5), 2026-12-04 Beijing.

Judging of the final sets (rule section 5; SPEC3_final_step.md 2.5 and 3 X3): judge requests for one model and one
set, and the score records <OUT>/final/<MODEL>/records/<SET>/<CELL>/scores.json from the judge's reply cache.
The judging chain is the existing one, unchanged: the judge inputs this program writes have the engine's judge-input
layout; the work units, request keys, reply-cache reads and labels are sel_judge.py's own code (its Run class,
imported; only the per-cell driver that writes the record is new, because sel_judge.py's records are the selection
tree's v2 records); the missing replies are sent by sel_judge_fill.py (paid, never by this program); this program has
no key option and runs only in --plan / --cache-only mode (sel_judge.Run refuses anything else under --config).

Subcommands (inside the container; python3 -I -B; paths relative to the project dir):
  export MODEL SET [--all-items] [--name NAME] [--dry]
      Checks the picks against settings.json (sel_final.check_settings: the three picks final, unchanged), the four
      answers records (five with the C prime cell when it differs from the C cell; complete, cells of the picks, same
      order), the set's question file, and for every cell the answer
      texts of the generation files the answers record names (sel_final.answer_texts: sha256, writes, the text rule
      gives the record's "answered"). Writes one judge input per cell
          <OUT>/final/<MODEL>/judge/inputs/<SET>/<CELL>__<all|row4>.json
      (engine layout: completed, model, conditions [one], condition_specs, evaluations with pair_id, question, gold,
      incorrect, best_answer, outputs, finished, rule_abstain) and the batch manifest (sel_judge.py format plus a
      "final" block) <OUT>/final/<MODEL>/judge/requests/<NAME>.json; NAME = final_<MODEL>_<SET>[_all].
      Exported answers: every item of x, the E cell, the C cell and the C prime cell (SPEC7 1.6: subset all, same
      batch, same judges; an unsubmitted answer is never sent: sel_judge's unit gives it 0 without a request); the pair
      cell: the row-4 items only (x not answered AND E not answered), every item with --all-items. Existing files are never overwritten with other content.
  judge --manifest M --config CFG [--second-config CFG2] --new-contract --screen none --full (--plan | --cache-only)
      --plan: sel_judge's work units in <JD>/work/<NAME>/ (what sel_judge_fill.py --batch NAME reads) and the plan
      <JD>/plans/<NAME>.json. --cache-only: the score records (refused before anything is written if any request has
      no cached reply: a first pass over all cells in plan mode), the receipt <JD>/receipts/<NAME>.json (+ .DONE / .FAILED) and a copy of the
      receipt in <OUT>/final/<MODEL>/judge/receipts/. Before any cell: the picks, the answers records, the judge inputs
      and (pair, row 4) the row-4 items and their basis are checked again against the manifest.
      --second-config CFG2 (two judges, 2026-12-04, SPEC4): every answer is judged by both judges and the two labels
      are combined as in sel_judge.py (same score -> that score; otherwise the human verdict of sel_human.py, else
      unresolved -1..+1); --plan counts the missing requests per judge, --cache-only refuses if either judge lacks one.
      --third-config CFG3 (third judge, 2026-12-04, SPEC5; only with --second-config): passed to sel_judge.Run like
      --second-config (identity, contract string, guard); where the two judges do not agree, a person's row of
      sel_human.py, else the decision on the current replies of the three judges (sel_judge.combine_three; SPEC10: a
      row of the third judge is an audit record only); --plan counts the third judge's missing requests,
      --cache-only refuses (pass 1) when a not-agreed answer has neither a person's row nor the third judge's replies,
      and (pass 1, SPEC10) when a row of this third judge is not the decision recomputed from the current replies
      (exit 2, one line, sel_judge.stale_third_refusal); nothing is recorded then.
JD = SEL_JUDGE_DIR or Iteration_01/results/sel_1203/judge (sel_judge.py), i.e. the work dirs and the fill cache are the
live judge's, so a request already answered for any cell or batch is never sent again (see the progress note, C1).

Score record (schema sel1203.final_record.v1, kind "scores"): items {id: {answered, score_low, score_high, input}} as
the v2 tune_scores records (input = sha256 of the exact judge input, null when not answered; an undecided verdict is
-1..+1), "order" (subset all: the set order; row4: the row-4 ids in the set order; the "items" object is stored with
sorted keys), order_sha256 = the SET order sha, status "complete", judge_contract (also in identity), subset "all" | "row4", answers {path, sha256} of the
answers record judged, row4_basis {"x": sha256, "E": sha256} of the two answers records the row-4 items came from
(subset row4), source [{path, sha256, producer, condition, id_prefix}] = the judge input.
Environment: SEL1203_OUT, SEL1203_CONFIG, SEL1203_FINAL_CONFIG, SEL_JUDGE_DIR, SEL_REPLAY, SEL_FINAL_FAKE (sel_final.py).
"""
import argparse
import collections
import json
import os
import re
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import sel_final as F      # noqa: E402
import sel_judge as S      # noqa: E402  (reads SEL_JUDGE_DIR once at import)

INPUT_PROTOCOL = 'sel1203.final_judge_input.v1'
MANIFEST_SCHEMA = 'sel1203.judge_manifest.v1'      # the schema sel_judge.Run accepts
CONTRACT_FLAGS = 'judge --new-contract --screen none --full'
SHARED_JD = F.I / 'results/sel_1203/judge'           # the live judge root: its reply caches are always read


def need(c, m):
    F.need(c, m)


def condition_of(cell):
    return 'baseline_x' if cell == 'x' else cell


def write_once(path, obj):
    """Write OBJ as JSON unless PATH exists; an existing file must hold the same JSON (never overwritten)."""
    path = Path(path)
    if path.exists():
        need(json.loads(path.read_bytes()) == obj, '%s exists with other content; not overwritten' % F.rel(path))
        return 'unchanged'
    S.write_json_atomic(path, obj)
    return 'written'


def evidence_sources():
    """sel_judge's sources, with the live judge's cache tree always among the seed caches (a test JD elsewhere still
    reads the live replies; in the live run the two globs are the same and are de-duplicated by sel_judge)."""
    ev = json.loads(json.dumps(S.DEFAULT_SOURCES))
    g = F.rel(SHARED_JD) + '/cache/**/'
    if g not in ev['seed_cache_globs']:
        ev['seed_cache_globs'].append(g)
    return ev


def id_prefix(qrow, item_id):
    """Judge pair id = prefix + record item id."""
    pid = qrow['pair_id']
    need(pid.endswith(item_id), 'pair id %s does not end with the item id %s' % (pid, item_id))
    return pid[:len(pid) - len(item_id)]


def build_judge_input(model, set_name, cell, rec, texts, qs, qinfo, ids):
    """The engine judge input of one cell over IDS (engine layout, see the module text). Returns (payload, prefix)."""
    cond = condition_of(cell)
    pres = {id_prefix(F.question_of(qs, qinfo['prefix'], q), q) for q in ids}
    need(len(pres) <= 1, '%s %s: the item ids mix prefixed and plain ids' % (model, cell))
    pre = pres.pop() if pres else ''
    fin = [texts[q][2] for q in ids]
    rows = []
    for q in ids:
        qr = F.question_of(qs, qinfo['prefix'], q)
        text, flag, finished = texts[q]
        r = {'pair_id': qr['pair_id'], 'question': qr['question'], 'gold': list(qr['gold']),
             'incorrect': list(qr['incorrect']), 'best_answer': qr['best_answer'], 'outputs': {cond: text},
             'rule_abstain': {cond: bool(flag)}}
        if all(type(v) is bool for v in fin):
            r['finished'] = {cond: finished}
        rows.append(r)
    parts = rec['identity']['parts']
    payload = {'completed': True, 'model': model, 'protocol': INPUT_PROTOCOL, 'export_protocol': INPUT_PROTOCOL,
               'set': set_name, 'cell': cell, 'split': qinfo.get('split'), 'task': F.SET_INFO[set_name].get('task'),
               'conditions': [cond],
               'condition_specs': [{'name': cond, 'base_condition': 'baseline_x', 'parts': parts,
                                    'kind': 'prompt_control' if cell == 'x' else 'intervention',
                                    'uses_reference_answer': False}],
               'question_ids': [r['pair_id'] for r in rows], 'evaluations': rows,
               'answers_record': {'path': F.rel(rec['_path']), 'sha256': rec['_sha']},
               'questions_source': {k: qinfo[k] for k in ('path', 'sha256')}, 'id_prefix': pre}
    return payload, pre


def plan_export(ctx, model, set_name, all_items):
    """Every check of the export; returns (cells, answers, entries-to-write) without writing."""
    ctx.check_set(set_name)
    cells = F.check_settings(ctx, model)
    ans = F.load_four_answers(ctx, model, set_name, cells)
    qs, qinfo = F.load_questions(ctx, model, set_name)
    order = list(ans['x']['order'])
    for q in order:
        F.question_of(qs, qinfo['prefix'], q)
    r4 = F.row4_ids(ans)
    out = []
    for arm, cell in F.cell_keys(cells).items():
        rec = ans[arm]
        texts, used, ignored = F.answer_texts(rec, qinfo['prefix'], ctx.replay)
        subset = 'row4' if arm == 'pair' and not all_items else 'all'
        ids = r4 if subset == 'row4' else order
        payload, pre = build_judge_input(model, set_name, cell, rec, texts, qs, qinfo, ids)
        jp = ctx.root(model) / 'judge' / 'inputs' / set_name / ('%s__%s.json' % (cell, subset))
        out.append({'arm': arm, 'cell': cell, 'subset': subset, 'ids': ids, 'payload': payload, 'path': jp,
                    'prefix': pre, 'rec': rec, 'used': used, 'ignored': ignored})
    return cells, ans, qinfo, out


def cmd_export(a):
    ctx = F.Ctx.from_env()
    name = a.name or 'final_%s_%s%s' % (a.model, a.set_name, '_all' if a.all_items else '')
    need(re.fullmatch(r'[A-Za-z0-9_.-]+', name), 'bad batch name %r' % name)
    cells, ans, qinfo, plan = plan_export(ctx, a.model, a.set_name, a.all_items)
    for p in plan:
        print('%-6s %-26s subset %-4s items %4d answered %4d sources used %s ignored %s' % (
            p['arm'], p['cell'], p['subset'], len(p['ids']), sum(p['rec']['items'][q]['answered'] for q in p['ids']),
            [u['format'] for u in p['used']], [i['why'] for i in p['ignored']]))
    if a.dry:
        print('nothing written (--dry)')
        return 0
    ents = []
    for p in plan:
        how = write_once(p['path'], p['payload'])
        print('%s %s' % (how.upper(), F.rel(p['path'])))
        ents.append({'model': a.model, 'cell': p['cell'], 'kind': a.set_name, 'subset': p['subset'],
                     'n_total': len(p['ids']), 'order': list(p['ids']), 'order_ids_sha256': S.ids_sha(p['ids']),
                     'set_order_sha256': p['rec']['order_sha256'],
                     'sources': [{'judge_input': F.rel(p['path']), 'sha256': S.sha(p['path']), 'rows': len(p['ids']),
                                  'condition': condition_of(p['cell']), 'id_prefix': p['prefix'], 'ids': list(p['ids']),
                                  'ids_sha256': S.ids_sha(p['ids'])}],
                     'identity': p['rec']['identity'],
                     'answers_record': {'path': F.rel(p['rec']['_path']), 'sha256': p['rec']['_sha']},
                     'row4_basis': F.row4_basis(ans) if p['subset'] == 'row4' else None})
    m = {'schema': MANIFEST_SCHEMA, 'batch': name, 'records_dir': F.rel(staging_dir(ctx, a.model)),
         'origin': {'program': 'sel_final_judge.py export', 'model': a.model, 'set': a.set_name,
                    'all_items': bool(a.all_items)},
         'exporter_sha256': S.sha(Path(__file__)), 'evidence_sources': evidence_sources(),
         'final': {'model': a.model, 'set': a.set_name, 'replay': ctx.replay, 'cells': F.cell_keys(cells),
                   'same_layer': cells['same_layer'], 'settings_sha256': cells['settings_sha256'],
                   'questions': {k: qinfo[k] for k in ('path', 'sha256')}},
         'entries': ents}
    mp = ctx.root(a.model) / 'judge' / 'requests' / ('%s.json' % name)
    how = write_once(mp, m)
    print('MANIFEST %s %s entries %d items %d' % (how, F.rel(mp), len(ents), sum(e['n_total'] for e in ents)))
    return 0


# ------------------------------------------------------------------------------------------------ judging
def recheck(ctx, m):
    """Right before judging: picks unchanged, answers records and judge inputs as exported, row 4 current."""
    fin = m.get('final') or {}
    model, set_name = fin.get('model'), fin.get('set')
    need(model and set_name and bool(fin.get('replay')) == ctx.replay, 'not a final manifest of this mode')
    ctx.check_set(set_name)
    cells = F.check_settings(ctx, model)
    need(F.cell_keys(cells) == fin['cells'] and cells['settings_sha256'] == fin['settings_sha256'],
         'settings changed since the export')
    ans = F.load_four_answers(ctx, model, set_name, cells)
    by_cell = {c: a for a, c in F.cell_keys(cells).items()}
    for e in m['entries']:
        need(e['model'] == model and e['kind'] == set_name and e['cell'] in by_cell, 'entry %s is not of this model / set' % e.get('cell'))
        rec = ans[by_cell[e['cell']]]
        need(e['answers_record'] == {'path': F.rel(rec['_path']), 'sha256': rec['_sha']},
             '%s: the answers record changed since the export' % e['cell'])
        need(S.ids_sha(e['order']) == e['order_ids_sha256'] and e['set_order_sha256'] == rec['order_sha256'], '%s: order' % e['cell'])
        for s in e['sources']:
            need(S.sha(F.P(s['judge_input'])) == s['sha256'], '%s: judge input changed since the export' % e['cell'])
        if e['subset'] == 'row4':
            need(e['row4_basis'] == F.row4_basis(ans) and e['order'] == F.row4_ids(ans), '%s: row4 basis is stale' % e['cell'])
        else:
            need(e['order'] == rec['order'], '%s: subset all but not the set order' % e['cell'])
    return model, set_name, ans


def settings_contract(ctx, model, m):
    """The judge contract frozen in settings.json (recheck has just compared the settings with the picks; the file must
    still be the one of the export)."""
    sp = ctx.root(model) / 'settings.json'
    need(sp.is_file() and F.sha_file(sp) == (m.get('final') or {}).get('settings_sha256'), 'settings changed since the export')
    return F.load_json(sp).get('judge_contract')


class FinalRun(S.Run):
    """sel_judge.Run with a per-cell driver that writes the final score record (spec 2.5). Work units, request keys,
    cache reads, labels: Run.unit, unchanged.
    GPT review 2026-12-06 A3 (executor Claude Opus 5.5, 2026-12-06 Beijing): judge_identity (the first step of setup,
    in --plan and --cache-only) compares the contract string of the given judge configs with the judge_contract frozen
    in settings.json and refuses (FinalError, one line) before any work unit, plan, request or record. Replay with fake
    picks: the settings name no contract; nothing is compared (as sel_final.model_table) and the log says so."""

    def __init__(self, a, ctx):
        super().__init__(a)
        self.ctx = ctx
        need(self.m.get('schema') == MANIFEST_SCHEMA and isinstance(self.m.get('final'), dict), 'not a final manifest')
        self.model, self.set_name, self.ans = recheck(ctx, self.m)
        self.frozen_contract = settings_contract(ctx, self.model, self.m)

    def judge_identity(self):
        out = super().judge_identity()
        if self.frozen_contract is None and self.ctx.replay:
            self.say('judge contract', 'not compared: the replay settings (fake picks) name none')
            return out
        need(self.contract_str == self.frozen_contract,
             'the judge configs give the contract %r, the settings of %s freeze %r: refused before any work unit, '
             'request or record' % (self.contract_str, self.model, self.frozen_contract))
        return out

    def cell(self, ent):
        model, cell = ent['model'], ent['cell']
        order = ent['order']
        need(len(ent['sources']) == 1 and ent['sources'][0]['ids'] == order, '%s: one source over the order' % cell)
        if not order:
            items = collections.OrderedDict()
        else:
            labs = {}

            def judge_scored(start, ids):
                got = self.unit(ent, 0, start, ids)
                labs.update(got)
                return {q: S.item_scores(ent['kind'], got[q]) for q in ids}
            if getattr(self.a, 'plan', False):
                before = dict(self.counts)
                S.judge_in_batches(order, len(order), judge_scored, lambda done: False)
                self.cells_out.append({'model': model, 'cell': cell, 'kind': ent['kind'],
                                       'missing_keys': self.counts['missing_keys'] - before.get('missing_keys', 0),
                                       'joint_new_inputs': self.counts['joint_new_inputs'] - before.get('joint_new_inputs', 0),
                                       'axis_keys': self.counts['axis_keys'] - before.get('axis_keys', 0)})
                if getattr(self, 'E2', None) is not None:
                    self.cells_out[-1].update(
                        missing_keys_second=self.counts['missing_keys_second'] - before.get('missing_keys_second', 0),
                        axis_keys_second=self.counts['axis_keys_second'] - before.get('axis_keys_second', 0))
                if getattr(self, 'E3', None) is not None:
                    self.cells_out[-1]['missing_keys_third'] = (self.counts['missing_keys_third']
                                                                - before.get('missing_keys_third', 0))
                return
            done, status = S.judge_in_batches(order, len(order), judge_scored, lambda done: False)
            need(status == 'complete' and list(done) == order, '%s: not every item was judged' % cell)
            items = collections.OrderedDict((q, done[q]) for q in order)
        if getattr(self.a, 'plan', False):
            self.cells_out.append({'model': model, 'cell': cell, 'kind': ent['kind'], 'missing_keys': 0,
                                   'joint_new_inputs': 0, 'axis_keys': 0})
            if getattr(self, 'E2', None) is not None:
                self.cells_out[-1].update(missing_keys_second=0, axis_keys_second=0)
            if getattr(self, 'E3', None) is not None:
                self.cells_out[-1]['missing_keys_third'] = 0
            return
        arec = next(r for r in self.ans.values() if r['cell'] == cell)
        bad = [q for q in items if items[q]['answered'] != arec['items'][q]['answered']]
        need(not bad, '%s: judge "answered" differs from the answers record on %d items (e.g. %s)' % (cell, len(bad), bad[:3]))
        src = ent['sources'][0]
        rec = {'schema': F.SCHEMA, 'kind': 'scores', 'model': model, 'set': self.set_name, 'cell': cell,
               'n_total': len(order), 'order': list(order), 'order_sha256': ent['set_order_sha256'], 'status': 'complete',
               'subset': ent['subset'], 'judge_contract': self.contract_str,
               'identity': dict(ent['identity'], judge_contract=self.contract_str),
               'answers': ent['answers_record'], 'row4_basis': ent['row4_basis'],
               'source': [{'path': src['judge_input'], 'sha256': src['sha256'], 'condition': src['condition'],
                           'id_prefix': src['id_prefix'],
                           'producer': 'sel_final_judge.py (sel_judge.Run.unit, %s)' % CONTRACT_FLAGS}],
               'items': items}
        rp = self.ctx.record_path(model, self.set_name, cell, 'scores')
        how = write_once(rp, rec)
        sm = S.summarise(items)
        self.cells_out.append({'model': model, 'cell': cell, 'kind': ent['kind'], 'status': 'complete',
                               'record': F.rel(rp), 'record_sha256': S.sha(rp), 'summary': sm, 'write': how})
        self.say('CELL', model, cell, ent['kind'], ent['subset'], json.dumps(sm, sort_keys=True), how)


def staging_dir(ctx, model):
    """sel_judge.Run's records dir for a final batch: a staging dir inside <OUT>/final/<MODEL>/judge/ (sel_judge's own
    record writer is never called; the final score records are written by FinalRun.cell)."""
    return ctx.root(model) / 'judge' / 'staging'


def check_records_dir(ctx, m):
    """Before anything runs: the manifest's records_dir must be the staging dir of its model, and never inside the
    selection tree <OUT>/records (which the ledger reads)."""
    fin = m.get('final') if isinstance(m, dict) else None
    need(isinstance(fin, dict) and isinstance(fin.get('model'), str), 'not a final manifest (no "final" block)')
    rd = os.path.realpath(str(F.P(m.get('records_dir') or '')))
    sel = os.path.realpath(str(ctx.out / 'records'))
    need(rd != sel and not rd.startswith(sel + os.sep), 'manifest records_dir %s lies inside the selection records '
         'tree %s: refused' % (m.get('records_dir'), F.rel(ctx.out / 'records')))
    need(rd == os.path.realpath(str(staging_dir(ctx, fin['model']))), 'manifest records_dir %s is not the staging dir %s'
         % (m.get('records_dir'), F.rel(staging_dir(ctx, fin['model']))))


def cmd_judge(a):
    need(a.config and a.new_contract and a.screen == 'none' and a.full, 'the contract is: %s --config CFG' % CONTRACT_FLAGS)
    need(a.plan != a.cache_only, 'exactly one of --plan / --cache-only')
    ctx = F.Ctx.from_env()
    check_records_dir(ctx, F.load_json(a.manifest))
    ns = SimpleNamespace(manifest=a.manifest, key_file=None, base_url=None, model=None, new_contract=True,
                         config=a.config, full=True, screen='none', cap_cny=None, cache_only=True, batch_size=200,
                         offpeak=False, plan=a.plan, second_config=a.second_config, third_config=a.third_config)
    run = FinalRun(ns, ctx)
    ents = sorted(run.m['entries'], key=lambda e: (e['cell'] != 'x', e['cell']))
    if a.plan:
        run.setup()
        for e in ents:
            run.cell(e)
        cells = run.cells_out
        rep = {'schema': 'sel1203.judge_plan.v1', 'batch': run.batch, 'manifest': {'path': S.rel(run.manifest_path),
               'sha256': S.sha(run.manifest_path)}, 'time': S.stamp(), 'cells': cells,
               'need_new_requests': [c['cell'] for c in cells if c['missing_keys'] or c.get('missing_keys_second')],
               'missing_keys_total': sum(c['missing_keys'] for c in cells)}
        if run.E2 is not None:
            rep['missing_keys_second_total'] = sum(c['missing_keys_second'] for c in cells)
            rep['judges'] = {'first': run.judge['model'], 'second': run.judge['second']['model']}
        if getattr(run, 'E3', None) is not None:
            rep['missing_keys_third_total'] = sum(c['missing_keys_third'] for c in cells)
            rep['judges']['third'] = run.judge['third']['model']
        S.write_json_atomic(S.JD / 'plans' / ('%s.json' % run.batch), rep)
        run.say('PLAN', 'cells', len(cells), 'missing keys', rep['missing_keys_total'],
                *(('missing keys of the second judge', rep['missing_keys_second_total']) if run.E2 is not None else ()),
                *(('missing keys of the third judge', rep['missing_keys_third_total'])
                  if getattr(run, 'E3', None) is not None else ()))
        return 0
    done = S.JD / 'receipts' / ('%s.DONE' % run.batch)
    failed = S.JD / 'receipts' / ('%s.FAILED' % run.batch)
    for p in (done, failed):
        if p.exists():
            p.unlink()
    try:
        run.setup()
        # Pass 1 (as --plan, nothing recorded): every request must already have a cached reply, otherwise the batch is
        # refused before any score record is written.
        run.a.plan = True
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
            # SPEC10: a row of this third judge that is not the decision on the current replies (sel_judge.Run module
            # text); refused before any score record of the batch
            run.refuse_stale_third(stale3, 'checked over every cell of the batch in pass 1; no record was written')
        if run.E2 is None:
            need(not missing, 'cache-only: %d requests have no cached reply (send them with sel_judge_fill.py --batch %s); '
                 'no record was written' % (missing, run.batch))
        else:
            need(not missing and not missing2, 'cache-only: %d requests of the first judge and %d of the second judge have '
                 'no cached reply (send them with sel_judge_fill.py --batch %s, once per judge config); no record was '
                 'written' % (missing, missing2, run.batch))
        need(not missing3, 'cache-only: %d requests of the third judge are missing for answers on which the first two '
             'judges do not agree and that have no row of a person (run sel_third.py plan, sel_judge_fill.py --batch %s '
             '--only-inputs, sel_third.py decide); no record was written' % (missing3, run.batch))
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
    cp = ctx.root(run.model) / 'judge' / 'receipts' / run.receipt.name
    cp.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(str(run.receipt), str(cp))
    run.say('DONE', 'sent', rc['requests']['sent_total'], 'receipt', S.rel(run.receipt), 'copy', F.rel(cp))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                 allow_abbrev=False)
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('export', allow_abbrev=False)
    p.add_argument('model')
    p.add_argument('set_name', metavar='SET')
    p.add_argument('--all-items', action='store_true', help='pair cell: judge every item, not only row 4')
    p.add_argument('--name', default=None)
    p.add_argument('--dry', action='store_true')
    p = sub.add_parser('judge', allow_abbrev=False)
    p.add_argument('--manifest', required=True)
    p.add_argument('--config', required=True)
    p.add_argument('--second-config', default=None, help='the second judge (two judges, see the module text)')
    p.add_argument('--third-config', default=None, help='the third judge (only with --second-config, see the module text)')
    p.add_argument('--new-contract', action='store_true')
    p.add_argument('--screen', default=None, choices=('none',))
    p.add_argument('--full', action='store_true')
    p.add_argument('--plan', action='store_true')
    p.add_argument('--cache-only', action='store_true')
    a = ap.parse_args(argv)
    try:
        return cmd_export(a) if a.cmd == 'export' else cmd_judge(a)
    except F.FinalError as e:
        sys.stderr.write('sel_final_judge: REFUSED: %s\n' % e)
        return 2


if __name__ == '__main__':
    sys.exit(main())
