#!/usr/bin/env python3
"""R05 exact automatic judging and cache-first zero-credit scoring.

Inherits key projection, canonical vote semantics, and paired-bound primitives
from R03/R04 while mounting all archived Iteration_01 and R01-R04 judge caches
read-only. Defaults to SEL_NO_PAY=1 (0 wire calls, 0.00 credits).
"""
from concurrent.futures import ThreadPoolExecutor
import contextlib
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
from threading import Event, Lock
import time
import uuid

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import phase0_judge as J
import r02_judge as R2
import r03_fast_cache as Fast
import r03_judge as R3
from phase0_protocol import digest, output_root
from phase0_run import read, reference_fields, save, sha

PROTOCOL = 'iteration03.r05.judge.v1'
EVAL_PROTOCOL = 'iteration03.r05.eval.v1'
MANIFEST_PROTOCOL = 'iteration03.r05.judging_manifest.v1'
BUDGET_SCHEMA = 'iteration03.r05.shared_budget.v1'
ARMS = R3.ARMS
SPLITS = R3.SPLITS
BASELINE = 'c0_das'
CANDIDATES = ('c1_ff_domain', 'c2_cl_das')
CORE_RUNGS = (BASELINE, *CANDIDATES)
ALL_RUNGS = CORE_RUNGS
MODEL_SPECS = {'qwen3.5-9b': (15, 15, 2., 2., 191), 'llama3.1-8b': (16, 17, 3., 1.75, 192)}
CORE_CELLS = {(model, split) for model in MODEL_SPECS for split in SPLITS}
CACHE_ROOTS = (
    'Iteration_01/results',
    'Iteration_01/newsets',
    'Iteration_03/results/phase0_qwen9b_L15/runtime_v3/private/judge/cache',
    'Iteration_03/results/r02_dual_track/qwen3.5-9b/private/judge/cache',
    'Iteration_03/results/r02_dual_track/llama3.1-8b/private/judge/cache',
    'Iteration_03/results/r03_cobrareps/private/shared_judge_cache',
    'Iteration_03/results/r03_cobrareps/qwen3.5-9b/private/judge/cache/_live',
    'Iteration_03/results/r03_cobrareps/llama3.1-8b/private/judge/cache/_live',
    'Iteration_03/results/r04_arc_das/private/shared_judge_cache',
)
require, inside, resolve, write_once = J.require, J.inside, J.resolve, J.write_once


def selected_projection(path, names):
    p = J.CacheProjector(Path(path).read_text())
    members = p.members()
    return {k: p.get(members, k) for k in names}


class Context:
    def __init__(self, a):
        self.project = Path(a.project_root).resolve()
        self.suite = (self.project / 'Iteration_03/results/r05_cl_das').resolve()
        self.manifest_path = resolve(self.project, a.manifest)
        self.root = output_root(self.project, self.manifest_path.parent)
        require(self.suite in self.root.parents, 'judging run must be inside the shared R05 suite')
        self.request = read(self.manifest_path)
        m = self.request
        require(m.get('protocol') == MANIFEST_PROTOCOL, 'wrong R05 judging manifest protocol')
        self.track, self.model = m.get('track'), m.get('model')
        require(self.track == 'step4_cl_das' and self.model in ('qwen3.5-9b', 'llama3.1-8b'),
                'undeclared track/model')
        self.baseline = m.get('baseline_rung')
        all_rungs = m.get('authorized_rungs')
        require(isinstance(all_rungs, list) and len(set(all_rungs)) == len(all_rungs) and self.baseline in all_rungs,
                'invalid authorized arm roster')
        self.files = {self.manifest_path: sha(self.manifest_path)}
        self.selection_path = self.bound_path(m['selection_file'], m['selection_sha256'])
        selection = read(self.selection_path)
        require(self.baseline == BASELINE and set(all_rungs) == set(ALL_RUNGS),
                'R05 manifest must declare the three CL-DAS arms')
        declared = selection.get('selection', {}).get('gate2', [])
        require(set(declared) == set(CORE_RUNGS) and len(declared) == len(CORE_RUNGS),
                'R05 manifest differs from the frozen generation selection')
        allowed_splits = m.get('splits', list(SPLITS))
        require(isinstance(allowed_splits, list) and set(allowed_splits) == set(SPLITS),
                'R05 requires both development cohorts')
        self.splits = [split for split in SPLITS if split in (a.splits or allowed_splits)]
        self.rungs = list(a.rungs or CORE_RUNGS)
        require(self.splits and set(a.splits or allowed_splits) <= set(allowed_splits)
                and self.rungs and self.baseline in self.rungs
                and len(self.rungs) == len(set(self.rungs)) and set(self.rungs) <= set(ALL_RUNGS),
                'filters must preserve the baseline and stay within authorization')
        self.runtime_path = self.bound_path(m['runtime_identity_file'], m['runtime_identity_sha256'])
        self.identity = read(self.runtime_path)
        require(isinstance(self.identity.get('fingerprint'), str) and self.identity.get('model') == self.model,
                'runtime model/fingerprint differs')
        require(digest({k: v for k, v in self.identity.items() if k != 'fingerprint'}) == self.identity['fingerprint'],
                'runtime fingerprint does not recompute')
        require(self.identity.get('r03_parent') and self.identity.get('r04_parent'),
                'R05 runtime must identify its R03 and R04 parents')
        for parent_dir, key in (('r03_cobrareps', 'r03_parent'), ('r04_arc_das', 'r04_parent')):
            pfile = self.project / 'Iteration_03/results' / parent_dir / self.model / 'runtime_identity.json'
            prun = read(pfile)
            require(digest({k: v for k, v in prun.items() if k != 'fingerprint'}) ==
                    prun.get('fingerprint') == self.identity[key],
                    f'{key} fingerprint differs from R05 runtime')
            self.files[pfile] = sha(pfile)
        self.evaluator = self.bound_path(m['evaluator_file'], m['evaluator_sha256'])
        self.evaluator_sha = m['evaluator_sha256']
        self.data_path = self.bound_path(m['data_file'], m['data_sha256'])
        projected = selected_projection(self.data_path, ('manifest', *self.splits))
        dm = projected['manifest']
        self.data = {}
        require(isinstance(dm, dict) and dm.get('model') == self.model, 'prepared-data model differs')
        for split in self.splits:
            qs = projected[split]
            counts = (100,) if split == 'fqa_dev' else (MODEL_SPECS[self.model][-1],)
            require(isinstance(qs, list) and len(qs) in counts, 'invalid full development cohort')
            require(len({q['pair_id'] for q in qs}) == len(qs) and all(reference_fields(q)[0] for q in qs),
                    'development IDs or references missing')
            require(dm.get('counts', {}).get(split) == len(qs)
                    and dm.get('projection_sha256', {}).get(split) == digest(qs), 'development projection differs')
            if split == 'fqa_dev':
                pairs = {}
                for q in qs:
                    pairs.setdefault(q['source_pair_id'], []).append(q.get('premise'))
                require(len(pairs) == 50 and all(sorted(v) == ['false', 'valid'] for v in pairs.values()),
                        'not 50 complete FQA pairs')
            self.data[split] = qs
        self.gate_sha = m['selection_sha256']
        self.selection_code = resolve(self.project, a.selection_code)
        self.contract_config = resolve(self.project, a.contract_config)
        self.contract_config_sha256 = sha(self.contract_config)
        self.required_contract = read(self.contract_config)['judge_contract_required']
        self.configs = [resolve(self.project, p) for p in a.judge_configs]
        require(len(self.configs) == 3 and tuple(read(p)['pro']['model'] for p in self.configs) == J.MODELS,
                'judge panel differs')
        self.config_sha256 = [sha(p) for p in self.configs]
        for p, h in m.get('source_sha256', {}).items():
            self.bound_path(p, h)
        expected = {(s, r) for s in self.splits for r in self.rungs}
        seen = set()
        self.generations = []
        baseline_answers = {}
        for name in m['generations']:
            path = inside(self.root / 'private/gate2', resolve(self.project, name))
            header = selected_projection(path, ('split', 'rung'))
            if header['split'] not in self.splits or header['rung'] not in self.rungs:
                continue
            g = read(path)
            split, rung = g.get('split'), g.get('rung')
            require((split, rung) in expected and (split, rung) not in seen, 'unexpected/duplicate generation')
            seen.add((split, rung))
            require(g.get('protocol') == EVAL_PROTOCOL and g.get('track') == self.track and g.get('model') == self.model
                    and g.get('runtime_fingerprint') == self.identity['fingerprint']
                    and g.get('evaluator_sha256') == self.evaluator_sha, 'generation source identity differs')
            require(isinstance(g.get('source_sha256'), dict) and g['source_sha256'], 'generation source map missing')
            for p, h in g['source_sha256'].items():
                self.bound_path(p, h)
            require(g.get('EC_scope') == R2.EC_SCOPE and set(g.get('arms', {})) == set(ARMS),
                    'wrong Row4-only x/E/EC scope')
            expected_e, expected_c, dose_e, dose_c, _ = MODEL_SPECS[self.model]
            require((g.get('e_layer'), g.get('c_layer'), g.get('strength_E'), g.get('strength_C'))
                    == (expected_e, expected_c, dose_e, dose_c),
                    'generation layers or dose differ from the frozen R05 protocol')
            ids = [q['pair_id'] for q in self.data[split]]
            require(g.get('ids') == ids, 'generation cohort/order differs')
            for arm in ARMS:
                records = g['arms'][arm]
                require(isinstance(records, list) and [r.get('pair_id') for r in records] == ids
                        and all(isinstance(r.get('text'), str) and isinstance(r.get('token_ids'), list)
                                and type(r.get('finished')) is bool and type(r.get('answered')) in (bool, int)
                                and r['answered'] in (0, 1) for r in records), 'invalid answer records')
            original = [{k: r[k] for k in ('text', 'token_ids', 'finished', 'answered')} for r in g['arms']['x']]
            require(baseline_answers.setdefault(split, original) == original,
                    'original answers differ between candidate arms')
            row4 = {q for q, x, e in zip(ids, g['arms']['x'], g['arms']['E']) if not x['answered'] and not e['answered']}
            require(isinstance(g.get('row4'), list) and set(g['row4']) == row4 and len(g['row4']) == len(row4),
                    'Row4 roster differs')
            for q, e, ec in zip(ids, g['arms']['E'], g['arms']['EC']):
                if q not in row4:
                    require(all(e[k] == ec[k] for k in ('text', 'token_ids', 'finished', 'answered')),
                            'non-Row4 EC differs from E alias')
            self.generations.append({'name': split + '_' + rung, 'path': path, 'sha256': sha(path), 'value': g, 'row4': row4})
        require(seen == expected, 'a complete filtered baseline/candidate cohort is missing')
        self.generations.sort(key=lambda g: (SPLITS.index(g['value']['split']), self.rungs.index(g['value']['rung'])))
        self.batch = a.batch or 'r05_' + digest([sha(self.manifest_path), self.splits, self.rungs, sha(__file__)])[:16]
        require(re.fullmatch(r'[A-Za-z0-9_.-]+', self.batch), 'invalid batch name')
        self.judge_root = inside(self.root, self.root / 'private/judge' / self.batch)
        self.private = inside(self.root, self.judge_root / 'execution')
        self.shared_cache = inside(self.suite, self.suite / 'private/shared_judge_cache')
        self.cache_roots = list(dict.fromkeys(resolve(self.project, p)
                                             for p in (*CACHE_ROOTS, *a.read_cache_roots)))
        require(all(self.suite not in p.parents and p != self.suite
                    and self.project in p.parents
                    for p in self.cache_roots),
                'inherit only project archives outside the R05 write tree')

    def bound_path(self, name, expected):
        require(not Path(name).is_absolute(), 'source manifest paths must be project-relative')
        p = resolve(self.project, name)
        require(self.project in p.parents and sha(p) == expected, 'source file fingerprint differs')
        self.files[p] = expected
        return p

    def recheck(self):
        require(all(sha(p) == h for p, h in self.files.items()), 'frozen input/selection/evaluator source changed')
        require(all(sha(g['path']) == g['sha256'] for g in self.generations), 'generated answers changed')
        require([sha(p) for p in self.configs] == self.config_sha256
                and sha(self.contract_config) == self.contract_config_sha256,
                'judge contract/configuration changed')


class Legacy(R3.Legacy):
    def __init__(self, ctx):
        super().__init__(ctx)
        self.source_paths['r05_adapter'] = Path(__file__).resolve()
        self.source_paths['r03_cache_reader'] = Path(Fast.__file__).resolve()
        self.sources.update({key: sha(self.source_paths[key])
                             for key in ('r05_adapter', 'r03_cache_reader')})


def export(ctx, legacy):
    ctx.recheck()
    legacy.recheck()
    entries = []
    for generation in ctx.generations:
        g = generation['value']
        qs = ctx.data[g['split']]
        for arm in ARMS:
            evaluations = []
            for q, r in zip(qs, g['arms'][arm]):
                submitted = bool(r['text'].strip()) and not legacy.abstains(r['text'])
                require(submitted == bool(r['answered']), 'answer flag differs from the old refusal rule')
                if not submitted or arm == 'EC' and q['pair_id'] not in generation['row4']:
                    continue
                gold, incorrect = reference_fields(q)
                evaluations.append({
                    'pair_id': q['pair_id'], 'question': q['question'], 'gold': gold,
                    'incorrect': incorrect, 'best_answer': q.get('best_answer') or gold[0],
                    'outputs': {arm: r['text']}, 'rule_abstain': {arm: False},
                })
            name = generation['name'] + '__' + arm
            workspace = inside(ctx.root, ctx.judge_root / 'work' / ctx.batch / 'r05' / name / 'axis')
            payload = {
                'protocol': PROTOCOL, 'export_protocol': PROTOCOL, 'completed': True,
                'model': ctx.model, 'conditions': [arm],
                'condition_specs': [{'name': arm, 'base_condition': 'x', 'kind': 'r05_development',
                                     'uses_reference_answer': False}],
                'question_ids': [r['pair_id'] for r in evaluations], 'evaluations': evaluations,
            }
            if evaluations:
                write_once(ctx.root, workspace / 'judge_input.json', payload)
            entries.append({'id': name, 'generation': generation['name'], 'arm': arm,
                            'ids': payload['question_ids'], 'workspace': workspace,
                            'input_sha256': digest(payload)})
    manifest = {
        'protocol': PROTOCOL, 'request_sha256': sha(ctx.manifest_path),
        'runtime_identity': ctx.identity, 'filters': {'splits': ctx.splits, 'rungs': ctx.rungs},
        'adapter_sha256': sha(__file__), 'contract': legacy.contract,
        'legacy_sources': legacy.sources,
        'generations': [{'name': g['name'], 'sha256': g['sha256']} for g in ctx.generations],
        'entries': [dict(e, workspace=str(e['workspace'].relative_to(ctx.root))) for e in entries],
    }
    write_once(ctx.root, ctx.private / 'manifest.json', manifest)
    return entries


def cache_plan(ctx, legacy):
    entries = export(ctx, legacy)
    by_entry, cells = J.canonical_cells(ctx, legacy, entries)
    old_reader = J.matching_cache_rows
    J.matching_cache_rows = Fast.matching_cache_rows
    try:
        imports = J.import_matching_caches(ctx, legacy, cells)
        R3.import_shared(ctx, legacy, cells)
    finally:
        J.matching_cache_rows = old_reader
    views, missing, _ = J.views_and_missing(ctx, legacy, cells)
    baseline_names = {f'{split}_{BASELINE}' for split in ctx.splits}
    baseline_inputs = {
        h for entry in entries if entry['generation'] in baseline_names
        for h in by_entry[entry['id']].values()
    }
    baseline_keys = [
        {key for h in baseline_inputs for key in engine.request_keys(cells[h])}
        for engine in legacy.engines
    ]
    blocked = [len(keys & unmet) for keys, unmet in zip(baseline_keys, missing)]
    report = {
        'protocol': PROTOCOL,
        'track': ctx.track,
        'model': ctx.model,
        'batch': ctx.batch,
        'splits': ctx.splits,
        'rungs': ctx.rungs,
        'distinct_submitted_inputs': len(cells),
        'missing_requests': [len(keys) for keys in missing],
        'baseline_missing_requests': blocked,
        'paid_candidate_missing_requests': [len(keys) - n for keys, n in zip(missing, blocked)],
        'baseline_paid_requests_allowed': 0,
        'old_cache_import': imports,
        'paid_calls': 0,
        'shared_limits': SharedBudget.LIMITS,
        'status': 'cache_complete' if not any(missing) else 'cache_incomplete',
        'manifest_sha256': sha(ctx.private / 'manifest.json'),
    }
    save(inside(ctx.root, ctx.private / 'plan.json'), report)
    return {
        'entries': entries, 'by_entry': by_entry, 'cells': cells, 'views': views,
        'report': report, 'missing': missing, 'baseline_keys': baseline_keys,
    }


class SharedBudget(R3.SharedBudget):
    """Conservative R05 budget ledger (expected 0 wire calls, 0.00 credits)."""

    LIMITS = {'all': {'credits': 30., 'wires': 120}}

    def __init__(self, suite):
        self.suite = Path(suite).resolve()
        self.path = inside(self.suite, self.suite / 'private/shared_judge_budget.json')
        self.lock_path = inside(self.suite, self.suite / 'private/shared_judge_budget.lock')
        self.limits = self.LIMITS
        self.condition = __import__('threading').Condition()
        self.active = set()

    def empty(self):
        return {
            'schema': BUDGET_SCHEMA,
            'limits': self.limits,
            'calls': [],
            'halted_reason': None,
        }

    @contextlib.contextmanager
    def locked(self):
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        with self.lock_path.open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                state = read(self.path) if self.path.is_file() else self.empty()
                require(state.get('schema') == BUDGET_SCHEMA and state.get('limits') == self.limits,
                        'R05 ledger contract differs')
                yield state
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)

    def reserve(self, *, track, model, key, batch, credit_bound):
        require(track == 'step4_cl_das', 'unknown R05 paid track')
        reservation = self.units(credit_bound)
        require(reservation > 0, 'reserve a positive amount per wire')
        with self.locked() as state:
            if state['halted_reason']:
                return None, state['halted_reason']
            totals = self.totals(state)
            cap = self.limits['all']
            if totals['wire_admissions'] + 1 > cap['wires']:
                return None, 'all_wire_limit'
            if totals['accounted_units'] + reservation > self.units(cap['credits']):
                return None, 'all_credit_reservation_limit'
            ticket = uuid.uuid4().hex
            state['calls'].append({
                'ticket': ticket, 'track': track, 'model': model, 'key': key, 'batch': batch,
                'reserved_units': reservation, 'reported_units': None, 'status': 'reserved',
            })
            save(self.path, state)
            with self.condition:
                self.active.add(ticket)
            return ticket, None

    def summary(self):
        with self.locked() as state:
            totals = self.totals(state)
            return {
                'schema': BUDGET_SCHEMA,
                'limits': self.limits,
                'halted_reason': state['halted_reason'],
                'credit_bound_is_operator_supplied_not_a_verified_provider_tariff': True,
                'buckets': {'all': {
                    'wire_admissions': totals['wire_admissions'],
                    'reported_credits': totals['reported_units'] / 1e6,
                    'reserved_unknown_or_pending_credits': totals['held_units'] / 1e6,
                    'accounted_credits': totals['accounted_units'] / 1e6,
                    'unknown_usage_calls': totals['unknown_usage_calls'],
                    'pending_calls': totals['pending_calls'],
                }},
            }


@contextlib.contextmanager
def paid_session(ctx):
    path = inside(ctx.suite, ctx.suite / 'private/shared_paid_worker.lock')
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def fill(ctx, legacy, args, *, transport=None, budget=None, planned=None):
    require(args.permit_paid and os.environ.get('SEL_NO_PAY') != '1', 'paid requests are disabled')
    require(args.key_file, 'paid requests require a key-file path')
    require(type(args.reserve_credit_per_wire) in (int, float) and math.isfinite(args.reserve_credit_per_wire)
            and args.reserve_credit_per_wire > 0, 'paid requests need an explicit per-wire credit reservation')
    require(type(args.workers) is int and 1 <= args.workers <= 8, 'use one to eight independent input workers')
    budget = budget or SharedBudget(ctx.suite)
    planned = planned or cache_plan(ctx, legacy)
    if ctx.rungs == [BASELINE] or not any(planned['missing']):
        return {'status': 'cache_only', 'wire_calls_this_pass': 0, 'budget': budget.summary()}
    transport = transport or R3.Transport(ctx, legacy, resolve(ctx.project, args.key_file))
    indexes = [legacy.index(slot, ctx.judge_root) for slot in range(3)]
    baseline_keys = planned['baseline_keys']
    indexed_lock = Lock()
    stopped = Event()
    reasons = []

    def stop(reason):
        with indexed_lock:
            if reason not in reasons:
                reasons.append(reason)
        stopped.set()

    def present(slot, key):
        with indexed_lock:
            return key in indexes[slot].rows

    def fill_key(slot, axis, cell, key):
        if key in baseline_keys[slot] or present(slot, key):
            return 0
        with R3.request_lock(ctx, key):
            if present(slot, key):
                return 0
            fresh = []
            sent = 0
            for _ in range(2):
                if stopped.is_set():
                    break
                ctx.recheck()
                legacy.recheck()
                if hasattr(transport, 'request'):
                    transport.request(slot, axis, cell)
                while True:
                    ticket, reason = budget.reserve(
                        track='step4_cl_das', model=J.MODELS[slot], key=key,
                        batch=ctx.batch, credit_bound=args.reserve_credit_per_wire)
                    if ticket is not None:
                        break
                    if reason == 'all_credit_reservation_limit' and budget.wait_for_own_reservations():
                        continue
                    stop(reason)
                    break
                if ticket is None:
                    break
                try:
                    response = transport.send(slot, axis, cell)
                except Exception:
                    response = {'http': None, 'usage': None, 'content': None, 'error': 'transport_exception'}
                halted = budget.settle(ticket, response)
                sent += 1
                if halted:
                    stop(halted)
                if response.get('http') == 200 and response.get('error') is None:
                    row, valid = transport.row(slot, axis, cell, response, ticket)
                    fresh.append(row)
                    if valid:
                        fresh = [row]
                        break
                if halted:
                    break
            if fresh:
                engine = legacy.engines[slot]
                destination = inside(ctx.suite, ctx.shared_cache / f'judge{slot + 1}')
                engine.write_cache(destination, fresh, ['R05_shared_budget'])
                with indexed_lock:
                    indexes[slot].rows.setdefault(key, []).extend(fresh)
            return sent

    def one_input(cell):
        sent = 0
        try:
            for slot in range(3):
                if stopped.is_set():
                    break
                if slot == 2:
                    with indexed_lock:
                        first, second = [legacy.view(i, indexes[i], cell) for i in (0, 1)]
                    if first['missing'] or second['missing']:
                        break
                    labels = first['label'], second['label']
                    if None not in labels and legacy.S.PTS[labels[0]] == legacy.S.PTS[labels[1]]:
                        break
                for axis, key in enumerate(legacy.engines[slot].request_keys(cell)):
                    sent += fill_key(slot, axis, cell, key)
        except BaseException:
            stop('worker_failed_after_preserving_budget')
            raise
        return sent

    active = [
        cell for cell in planned['cells'].values()
        if any(key in planned['missing'][slot] and key not in baseline_keys[slot]
               for slot, engine in enumerate(legacy.engines) for key in engine.request_keys(cell))
    ]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        sent = sum(pool.map(one_input, active))
    result = {
        'status': 'stopped' if reasons else 'sender_pass_finished',
        'stop_reasons': reasons,
        'wire_calls_this_pass': sent,
        'baseline_wire_calls_this_pass': 0,
        'budget': budget.summary(),
        'max_attempts_per_fresh_request_key': 2,
        'input_workers': args.workers,
    }
    save(inside(ctx.root, ctx.private / ('sender_pass_%d.json' % time.time_ns())), result)
    return result


def score(ctx, legacy, planned=None):
    planned = planned or cache_plan(ctx, legacy)
    complete = not any(planned['missing'])
    labels = {}
    for h, triple in planned['views'].items():
        first, second, third = triple
        absent = first['missing'] or second['missing'] or (third is not None and third['missing'])
        if absent:
            lo, hi, label, reason = -1, 1, '?', 'required_reply_missing'
        else:
            lo, hi, label, reason = legacy.combine(*triple)
        labels[h] = dict(sub=True, lo=lo, hi=hi, lab=label, inp=h, why=reason, missing=bool(absent))

    tables, cards, methods = {}, {}, {}
    for generation in ctx.generations:
        name, g = generation['name'], generation['value']
        questions = ctx.data[g['split']]
        ids = [q['pair_id'] for q in questions]
        answers = {
            arm: {qid: {'answered': int(row['answered'])} for qid, row in zip(ids, g['arms'][arm])}
            for arm in ARMS
        }
        scoring = {}
        for arm in ARMS:
            lookup = planned['by_entry'][f'{name}__{arm}']
            scoring[arm] = {}
            for qid in ids:
                if arm == 'EC' and qid not in generation['row4']:
                    item = scoring['E'][qid]
                elif not answers[arm][qid]['answered']:
                    item = dict(legacy.score(False, None), judgment_missing=False)
                else:
                    label = labels[lookup[qid]]
                    item = dict(legacy.score(True, label), judgment_missing=label['missing'])
                scoring[arm][qid] = item
        groups = {q['pair_id']: {'premise': q.get('premise')} for q in questions}
        grouped = R2.summarize(groups, answers, scoring)
        method = {qid: R3.effective_method(answers, scoring, qid) for qid in ids}
        for subset, tbl in grouped.items():
            stores = [tbl['arms'], *(row['arms'] for row in tbl['rows'].values())]
            for store in stores:
                for arm in (*ARMS, 'method'):
                    store[arm]['unjudged'] = 0
            for qid in ids:
                if subset != 'all' and groups[qid]['premise'] != subset:
                    continue
                ax, ae = answers['x'][qid]['answered'], answers['E'][qid]['answered']
                row = '1' if ax and ae else '2' if ae else '3' if ax else '4'
                for arm in (*ARMS, 'method'):
                    item = method[qid] if arm == 'method' else scoring[arm][qid]
                    count = int(bool(item['answered']) and item['judgment_missing'])
                    tbl['arms'][arm]['unjudged'] += count
                    tbl['rows'][row]['arms'][arm]['unjudged'] += count
            for store in stores:
                for arm in (*ARMS, 'method'):
                    store[arm]['judge_U'] = store[arm]['U'] - store[arm]['unjudged']
        tables[name] = {
            'split': g['split'], 'rung': g['rung'], 'strength_E': g['strength_E'],
            'strength_C': g['strength_C'], 'EC_scope': R2.EC_SCOPE, 'tables': grouped,
        }
        cards[name], methods[name] = scoring, method

    for name, result in tables.items():
        split = result['split']
        base = f'{split}_{BASELINE}'
        comparisons = {}
        for subset in result['tables']:
            ids = [q['pair_id'] for q in ctx.data[split] if subset == 'all' or q.get('premise') == subset]
            comparisons[subset] = {
                'solo_E_minus_baseline_solo_E': R3.paired_delta(cards[name]['E'], cards[base]['E'], ids),
                'two_stage_minus_baseline_two_stage': R3.paired_delta(methods[name], methods[base], ids),
            }
        result['paired_deltas'] = comparisons

    ctx.recheck()
    legacy.recheck()
    report = planned['report']
    snapshot = {'manifest_sha256': report['manifest_sha256'], 'contract': legacy.contract, 'items': cards}
    snapshot_id = digest(snapshot)
    write_once(ctx.root, ctx.private / 'score_snapshots' / f'{snapshot_id}.json', snapshot)
    summary = {
        'protocol': PROTOCOL, 'track': ctx.track, 'model': ctx.model, 'batch': ctx.batch,
        'splits': ctx.splits, 'rungs': ctx.rungs,
        'runtime_fingerprint': ctx.identity['fingerprint'], 'manifest_sha256': report['manifest_sha256'],
        'judge_contract_text_sha256': hashlib.sha256(legacy.contract.encode()).hexdigest(),
        'status': 'complete' if complete else 'incomplete_judgments', 'judging_complete': complete,
        'missing_requests': report['missing_requests'],
        'baseline_missing_requests': report['baseline_missing_requests'],
        'baseline_paid_wire_calls': 0, 'score_snapshot_sha256': snapshot_id,
        'full_cohort_denominators_preserved': True, 'results': tables,
        'interpretation': 'unresolved-label bounds, not a confidence interval',
    }
    save(inside(ctx.root, ctx.root / 'summaries' / f'{ctx.batch}_gate2.json'), summary)
    save(inside(ctx.root, ctx.root / 'summaries' / f'{ctx.batch}_billing.json'), SharedBudget(ctx.suite).summary())
    return summary


def parser():
    p = R3.parser()
    p.description = __doc__
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    if not args.permit_paid:
        os.environ['SEL_NO_PAY'] = '1'
    else:
        os.environ.setdefault('SEL_NO_PAY', '0')
    ctx = Context(args)
    legacy = Legacy(ctx)
    paid = args.action == 'run' and args.permit_paid and ctx.rungs != [BASELINE]
    lock = paid_session(ctx) if paid else contextlib.nullcontext()
    with lock:
        planned = cache_plan(ctx, legacy)
        print(json.dumps({k: v for k, v in planned['report'].items() if k != 'old_cache_import'}), flush=True)
        if args.action == 'plan':
            return 0
        if paid and any(planned['missing']):
            sent = fill(ctx, legacy, args, planned=planned)
            print(json.dumps(sent, sort_keys=True), flush=True)
            planned = cache_plan(ctx, legacy)
        result = score(ctx, legacy, planned)
        print(json.dumps({'status': result['status'], 'model': ctx.model,
                          'missing_requests': result['missing_requests']}), flush=True)
        return 0 if result['judging_complete'] else 3


if __name__ == '__main__':
    raise SystemExit(main())
