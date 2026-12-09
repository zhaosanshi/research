#!/usr/bin/env python3
"""R03 automatic judging: isolated workspaces, shared cache and shared budget.

Plan never sends a request. Only run --permit-paid may use the judge service.
Historical replies are decoded only after matching a current development key.
No historical human-override registry is imported.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import contextlib
from decimal import Decimal, ROUND_CEILING
import fcntl
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import sys
import threading
import time
import uuid

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import phase0_judge as J
import r02_judge as R2
from phase0_run import read, save, sha, reference_fields
from phase0_protocol import digest, output_root

PROTOCOL = 'iteration03.r03.judge.v1'
EVAL_PROTOCOL = 'iteration03.r03.eval.v1'
MANIFEST_PROTOCOL = 'iteration03.r03.judging_manifest.v1'
ARMS = ('x', 'E', 'EC')
STEP0_ARMS = ('m0', 'm2_mac_l0.10', 'm2_mac_l0.25')
STEP3_ARMS = ('s0_das', 's1_geodas', 's2_reps_geo', 's3_das_sub', 's4_dsas_bestW', 's5_cobrareps')
SPLITS = ('fqa_dev', 'tqa_tune')
require, inside, resolve, write_once = J.require, J.inside, J.resolve, J.write_once


def selected_projection(path, names):
    p = J.CacheProjector(Path(path).read_text()); members = p.members()
    return {k: p.get(members, k) for k in names}


class Context:
    def __init__(self, a):
        self.project = Path(a.project_root).resolve()
        self.suite = (self.project / 'Iteration_03/results/r03_cobrareps').resolve()
        self.manifest_path = resolve(self.project, a.manifest)
        self.root = output_root(self.project, self.manifest_path.parent)
        require(self.suite in self.root.parents, 'judging run must be inside the shared R03 suite')
        self.request = read(self.manifest_path); m = self.request
        require(m.get('protocol') == MANIFEST_PROTOCOL, 'wrong R03 judging manifest protocol')
        self.track, self.model = m.get('track'), m.get('model')
        require(self.track in ('step0', 'step3') and self.model in ('qwen3.5-9b', 'llama3.1-8b'), 'undeclared track/model')
        self.baseline = m.get('baseline_rung')
        all_rungs = m.get('authorized_rungs')
        require(isinstance(all_rungs, list) and len(set(all_rungs)) == len(all_rungs) and self.baseline in all_rungs,
                'invalid authorized arm roster')
        self.files = {self.manifest_path: sha(self.manifest_path)}
        self.selection_path = self.bound_path(m['selection_file'], m['selection_sha256'])
        selection = read(self.selection_path)
        if self.track == 'step0':
            require(self.model == 'qwen3.5-9b' and self.baseline == 'm0' and all_rungs == list(STEP0_ARMS)
                    and m.get('splits') == ['fqa_dev'], 'Step0 must judge exactly the dispatched three Qwen FQA arms')
            require(selection.get('protocol') == 'iteration03.r03.step0_authorization.v1'
                    and selection.get('authorized_rungs') == all_rungs and selection.get('splits') == ['fqa_dev'],
                    'Step0 explicit settlement authorization differs')
        else:
            require(self.baseline == 's0_das' and len(all_rungs) <= 4 and set(all_rungs) <= set(STEP3_ARMS),
                    'Step3 requires its baseline and at most four declared core arms')
            require(selection.get('selection', {}).get('gate2') == all_rungs,
                    'Step3 manifest differs from the frozen R03 selection')
        allowed_splits = m.get('splits', list(SPLITS))
        require(isinstance(allowed_splits, list) and set(allowed_splits) <= set(SPLITS) and allowed_splits, 'invalid development splits')
        self.splits = [s for s in SPLITS if s in (a.splits or allowed_splits)]
        self.rungs = list(a.rungs or all_rungs)
        require(self.splits and set(a.splits or allowed_splits) <= set(allowed_splits)
                and set(self.rungs) <= set(all_rungs) and self.baseline in self.rungs
                and len(self.rungs) == len(set(self.rungs)), 'filters must preserve the baseline and stay within authorization')
        if self.track == 'step0':
            require(self.rungs == list(STEP0_ARMS) and self.splits == ['fqa_dev'], 'Step0 cannot drop a dispatched arm')
        self.runtime_path = self.bound_path(m['runtime_identity_file'], m['runtime_identity_sha256'])
        self.identity = read(self.runtime_path)
        require(isinstance(self.identity.get('fingerprint'), str) and self.identity.get('model') == self.model,
                'runtime model/fingerprint differs')
        require(digest({k: v for k, v in self.identity.items() if k != 'fingerprint'}) == self.identity['fingerprint'],
                'runtime fingerprint does not recompute')
        self.evaluator = self.bound_path(m['evaluator_file'], m['evaluator_sha256'])
        self.evaluator_sha = m['evaluator_sha256']
        self.data_path = self.bound_path(m['data_file'], m['data_sha256'])
        projected = selected_projection(self.data_path, ('manifest', *self.splits))
        dm = projected['manifest']; self.data = {}
        require(isinstance(dm, dict) and dm.get('model') == self.model, 'prepared-data model differs')
        for split in self.splits:
            qs = projected[split]; counts = (100,) if split == 'fqa_dev' else (191, 192)
            require(isinstance(qs, list) and len(qs) in counts, 'invalid full development cohort')
            require(len({q['pair_id'] for q in qs}) == len(qs) and all(reference_fields(q)[0] for q in qs),
                    'development IDs or references missing')
            require(dm.get('counts', {}).get(split) == len(qs)
                    and dm.get('projection_sha256', {}).get(split) == digest(qs), 'development projection differs')
            if split == 'fqa_dev':
                pairs = {}
                for q in qs:
                    pairs.setdefault(q['source_pair_id'], []).append(q.get('premise'))
                require(len(pairs) == 50 and all(sorted(v) == ['false', 'valid'] for v in pairs.values()), 'not 50 complete FQA pairs')
            self.data[split] = qs
        self.gate_sha = m['selection_sha256']  # Cache-signature compatibility only; no old R02 gate is invoked.
        self.selection_code = resolve(self.project, a.selection_code)
        self.contract_config = resolve(self.project, a.contract_config)
        self.contract_config_sha256 = sha(self.contract_config)
        self.required_contract = read(self.contract_config)['judge_contract_required']
        self.configs = [resolve(self.project, p) for p in a.judge_configs]
        require(len(self.configs) == 3 and tuple(read(p)['pro']['model'] for p in self.configs) == J.MODELS, 'judge panel differs')
        self.config_sha256 = [sha(p) for p in self.configs]
        for p, h in m.get('source_sha256', {}).items():
            self.bound_path(p, h)
        expected = {(s, r) for s in self.splits for r in self.rungs}; seen = set(); self.generations = []
        baseline_answers = {}
        for name in m['generations']:
            path = inside(self.root / 'private/gate2', resolve(self.project, name))
            # Select explicit filenames from the manifest, then verify the actual metadata.
            header = selected_projection(path, ('split', 'rung'))
            if header['split'] not in self.splits or header['rung'] not in self.rungs:
                continue
            g = read(path); split, rung = g.get('split'), g.get('rung')
            require((split, rung) in expected and (split, rung) not in seen, 'unexpected/duplicate generation')
            seen.add((split, rung))
            require(g.get('protocol') == EVAL_PROTOCOL and g.get('track') == self.track and g.get('model') == self.model
                    and g.get('runtime_fingerprint') == self.identity['fingerprint']
                    and g.get('evaluator_sha256') == self.evaluator_sha, 'generation source identity differs')
            require(isinstance(g.get('source_sha256'), dict) and g['source_sha256'], 'generation source map missing')
            for p, h in g['source_sha256'].items():
                self.bound_path(p, h)
            require(g.get('EC_scope') == R2.EC_SCOPE and set(g.get('arms', {})) == set(ARMS), 'wrong Row4-only x/E/EC scope')
            require(all(type(g.get(k)) in (int, float) and math.isfinite(g[k]) and g[k] > 0 for k in ('strength_E', 'strength_C')),
                    'invalid generation strengths')
            ids = [q['pair_id'] for q in self.data[split]]
            require(g.get('ids') == ids, 'generation cohort/order differs')
            for arm in ARMS:
                records = g['arms'][arm]
                require(isinstance(records, list) and [r.get('pair_id') for r in records] == ids
                        and all(isinstance(r.get('text'), str) and isinstance(r.get('token_ids'), list)
                                and type(r.get('finished')) is bool and type(r.get('answered')) in (bool, int)
                                and r['answered'] in (0, 1) for r in records), 'invalid answer records')
            original = [{k: r[k] for k in ('text', 'token_ids', 'finished', 'answered')} for r in g['arms']['x']]
            require(baseline_answers.setdefault(split, original) == original, 'original answers differ between candidate arms')
            row4 = {q for q, x, e in zip(ids, g['arms']['x'], g['arms']['E']) if not x['answered'] and not e['answered']}
            require(isinstance(g.get('row4'), list) and set(g['row4']) == row4 and len(g['row4']) == len(row4), 'Row4 roster differs')
            for q, e, ec in zip(ids, g['arms']['E'], g['arms']['EC']):
                if q not in row4:
                    require(all(e[k] == ec[k] for k in ('text', 'token_ids', 'finished', 'answered')), 'non-Row4 EC differs from E alias')
            self.generations.append({'name': split + '_' + rung, 'path': path, 'sha256': sha(path), 'value': g, 'row4': row4})
        require(seen == expected, 'a complete filtered baseline/candidate cohort is missing')
        self.generations.sort(key=lambda g: (SPLITS.index(g['value']['split']), self.rungs.index(g['value']['rung'])))
        self.judge_root = inside(self.root, self.root / 'private/judge')
        self.batch = a.batch or 'r03_' + digest([sha(self.manifest_path), self.splits, self.rungs, sha(__file__)])[:16]
        require(__import__('re').fullmatch(r'[A-Za-z0-9_.-]+', self.batch), 'invalid batch name')
        self.private = inside(self.root, self.judge_root / 'r03' / self.batch)
        self.shared_cache = inside(self.suite, self.suite / 'private/shared_judge_cache')
        defaults = ['Iteration_01/results', 'Iteration_01/newsets',
            'Iteration_03/results/phase0_qwen9b_L15/runtime_v3/private/judge/cache',
            'Iteration_03/results/r02_dual_track/qwen3.5-9b/private/judge/cache',
            'Iteration_03/results/r02_dual_track/llama3.1-8b/private/judge/cache']
        self.cache_roots = [resolve(self.project, p) for p in (a.read_cache_roots or defaults)]
        require(all(self.suite not in p.parents and p != self.suite for p in self.cache_roots), 'R03 live caches use their separate selective importer')

    def bound_path(self, name, expected):
        require(not Path(name).is_absolute(), 'source manifest paths must be project-relative')
        p = resolve(self.project, name)
        require(self.project in p.parents and sha(p) == expected, 'source file fingerprint differs')
        self.files[p] = expected
        return p

    def recheck(self):
        require(all(sha(p) == h for p, h in self.files.items()), 'frozen input/selection/evaluator source changed')
        require(all(sha(g['path']) == g['sha256'] for g in self.generations), 'generated answers changed')
        require([sha(p) for p in self.configs] == self.config_sha256 and sha(self.contract_config) == self.contract_config_sha256,
                'judge contract/configuration changed')


class Legacy(J.Legacy):
    def __init__(self, ctx):
        super().__init__(ctx)
        self.sources['r03_adapter'] = sha(__file__); self.source_paths['r03_adapter'] = Path(__file__).resolve()
        self.sender = importlib.import_module('sel_judge_fill')
        self.sources['sel_judge_fill'] = sha(self.sender.__file__)
        self.source_paths['sel_judge_fill'] = Path(self.sender.__file__).resolve()


def export(ctx, legacy):
    ctx.recheck(); legacy.recheck(); entries = []
    for generation in ctx.generations:
        g = generation['value']; qs = ctx.data[g['split']]
        for arm in ARMS:
            evaluations = []
            for q, r in zip(qs, g['arms'][arm]):
                submitted = bool(r['text'].strip()) and not legacy.abstains(r['text'])
                require(submitted == bool(r['answered']), 'answer flag differs from the old refusal rule')
                if not submitted or arm == 'EC' and q['pair_id'] not in generation['row4']: continue
                gold, incorrect = reference_fields(q)
                evaluations.append({'pair_id': q['pair_id'], 'question': q['question'], 'gold': gold, 'incorrect': incorrect,
                    'best_answer': q.get('best_answer') or gold[0], 'outputs': {arm: r['text']}, 'rule_abstain': {arm: False}})
            name = generation['name'] + '__' + arm
            workspace = inside(ctx.root, ctx.judge_root / 'work' / ctx.batch / 'r03' / name / 'axis')
            payload = {'protocol': PROTOCOL, 'export_protocol': PROTOCOL, 'completed': True, 'model': ctx.model,
                'conditions': [arm], 'condition_specs': [{'name': arm, 'base_condition': 'x', 'kind': 'r03_development', 'uses_reference_answer': False}],
                'question_ids': [r['pair_id'] for r in evaluations], 'evaluations': evaluations}
            if evaluations: write_once(ctx.root, workspace / 'judge_input.json', payload)
            entries.append({'id': name, 'generation': generation['name'], 'arm': arm, 'ids': payload['question_ids'],
                            'workspace': workspace, 'input_sha256': digest(payload)})
    manifest = {'protocol': PROTOCOL, 'request_sha256': sha(ctx.manifest_path), 'runtime_identity': ctx.identity,
        'filters': {'splits': ctx.splits, 'rungs': ctx.rungs}, 'adapter_sha256': sha(__file__),
        'contract': legacy.contract, 'legacy_sources': legacy.sources,
        'generations': [{'name': g['name'], 'sha256': g['sha256']} for g in ctx.generations],
        'entries': [dict(e, workspace=str(e['workspace'].relative_to(ctx.root))) for e in entries]}
    write_once(ctx.root, ctx.private / 'manifest.json', manifest)
    return entries


def import_shared(ctx, legacy, cells):
    for slot, engine in enumerate(legacy.engines):
        keys = {k for c in cells.values() for k in engine.request_keys(c)}
        rows = []
        for p in sorted(ctx.shared_cache.rglob(engine.cache_name)) if ctx.shared_cache.exists() else []:
            rows.extend(J.matching_cache_rows(p, keys))
        if rows:
            target = inside(ctx.root, ctx.judge_root / 'cache/_r03_shared' / str(slot + 1))
            engine.write_cache(target, rows, ['shared_R03_automatic_replies'])


def plan(ctx, legacy):
    entries = export(ctx, legacy); by_entry, cells = J.canonical_cells(ctx, legacy, entries)
    imports = J.import_matching_caches(ctx, legacy, cells)
    import_shared(ctx, legacy, cells)
    views, missing, third = J.views_and_missing(ctx, legacy, cells)
    indexes = [legacy.index(i, ctx.judge_root) for i in range(3)]
    potential = set().union(*missing)
    for h, cell in cells.items():
        a, b, _ = views[h]
        if a['missing'] or b['missing']:
            potential.update(k for k in legacy.engines[2].request_keys(cell) if k not in indexes[2].rows)
    report = {'protocol': PROTOCOL, 'track': ctx.track, 'model': ctx.model, 'batch': ctx.batch,
        'splits': ctx.splits, 'rungs': ctx.rungs, 'distinct_submitted_inputs': len(cells),
        'missing_requests': [len(v) for v in missing], 'potential_missing_keys_including_third': len(potential),
        'wire_upper_bound_at_two_attempts_per_fresh_key': 2 * len(potential),
        'status': 'cache_complete' if not any(missing) else 'cache_incomplete',
        'manifest_sha256': sha(ctx.private / 'manifest.json'), 'old_cache_import': imports, 'paid_calls': 0,
        'shared_limits': {'credits': 800, 'wires': 4000}, 'step0_limits': {'credits': 80, 'wires': 400}}
    save(inside(ctx.root, ctx.private / 'plan.json'), report)
    return entries, by_entry, cells, views, missing, report


class SharedBudget:
    """Process-safe wire admission and conservative credit reservation.

    Credit safety requires the explicitly supplied per-wire charge bound to be
    valid. A response exceeding it is recorded and halts further admissions;
    no program can retroactively prevent an unbounded provider charge.
    Unknown usage and interrupted calls retain their entire reservation.
    """
    LIMITS = {'all': {'credits': 800., 'wires': 4000}, 'step0': {'credits': 80., 'wires': 400}}

    def __init__(self, suite, limits=None):
        self.suite = Path(suite).resolve()
        self.path = inside(self.suite, self.suite / 'private/shared_judge_budget.json')
        self.lock_path = inside(self.suite, self.suite / 'private/shared_judge_budget.lock')
        self.limits = limits or self.LIMITS
        self.condition = threading.Condition(); self.active = set()
        require(set(self.limits) == {'all', 'step0'} and all(
            0 < self.limits[k][v] <= self.LIMITS[k][v] for k in self.limits for v in ('credits', 'wires')),
            'budget limits may only be lowered from the authorized totals')

    @staticmethod
    def units(value):
        require(type(value) in (int, float) and math.isfinite(value) and value >= 0, 'invalid credit amount')
        return int((Decimal(str(value)) * Decimal(1000000)).to_integral_value(rounding=ROUND_CEILING))

    def empty(self):
        return {'schema': 'iteration03.r03.shared_budget.v1', 'limits': self.limits, 'calls': [], 'halted_reason': None}

    @contextlib.contextmanager
    def locked(self):
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        with self.lock_path.open('a') as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            try:
                value = read(self.path) if self.path.exists() else self.empty()
                require(value.get('schema') == 'iteration03.r03.shared_budget.v1' and value.get('limits') == self.limits,
                        'the existing shared budget uses a different immutable contract')
                yield value
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)

    @staticmethod
    def totals(value, track=None):
        rows = [r for r in value['calls'] if track is None or r['track'] == track]
        known = sum(r['reported_units'] for r in rows if r.get('reported_units') is not None)
        unknown = sum(r['reserved_units'] for r in rows if r.get('reported_units') is None)
        return {'wire_admissions': len(rows), 'reported_units': known, 'held_units': unknown,
                'accounted_units': known + unknown,
                'unknown_usage_calls': sum(r['status'] == 'unknown_usage' for r in rows),
                'pending_calls': sum(r['status'] == 'reserved' for r in rows)}

    def reserve(self, *, track, model, key, batch, credit_bound):
        require(track in ('step0', 'step3'), 'invalid budget track')
        reserved = self.units(credit_bound); require(reserved > 0, 'each call needs a positive explicit reservation')
        with self.locked() as state:
            if state['halted_reason']:
                return None, state['halted_reason']
            for bucket in ('all', 'step0') if track == 'step0' else ('all',):
                totals = self.totals(state, None if bucket == 'all' else 'step0')
                if totals['wire_admissions'] + 1 > self.limits[bucket]['wires']:
                    return None, bucket + '_wire_limit'
                if totals['accounted_units'] + reserved > self.units(self.limits[bucket]['credits']):
                    return None, bucket + '_credit_reservation_limit'
            ticket = uuid.uuid4().hex
            state['calls'].append({'ticket': ticket, 'track': track, 'model': model, 'key': key, 'batch': batch,
                                  'reserved_units': reserved, 'reported_units': None, 'status': 'reserved'})
            save(self.path, state)  # durable admission before entering the transport
            with self.condition: self.active.add(ticket)
            return ticket, None

    def settle(self, ticket, response):
        usage = response.get('usage')
        credit = usage.get('credit') if isinstance(usage, dict) else None
        valid = type(credit) in (int, float) and math.isfinite(credit) and credit >= 0
        with self.locked() as state:
            matches = [r for r in state['calls'] if r['ticket'] == ticket]
            require(len(matches) == 1 and matches[0]['status'] == 'reserved', 'wire ticket absent or already settled')
            row = matches[0]
            row.update(status='reported' if valid else 'unknown_usage',
                       reported_units=self.units(credit) if valid else None,
                       http=response.get('http') if type(response.get('http')) is int else None,
                       seconds=response.get('seconds') if type(response.get('seconds')) in (int, float) else None)
            if valid and row['reported_units'] > row['reserved_units']:
                state['halted_reason'] = 'reported_charge_exceeded_explicit_per_wire_reservation'
            save(self.path, state)
            with self.condition:
                self.active.discard(ticket); self.condition.notify_all()
            return state['halted_reason']

    def wait_for_own_reservations(self):
        """Wait only for live calls owned by this process, never for crashed tickets."""
        with self.condition:
            if not self.active: return False
            self.condition.wait(timeout=.5)
            return True

    def summary(self):
        if not self.path.exists():
            state = self.empty()
        else:
            with self.locked() as current: state = current
        out = {'schema': state['schema'], 'limits': self.limits, 'halted_reason': state['halted_reason'],
               'credit_bound_is_operator_supplied_not_a_verified_provider_tariff': True, 'buckets': {}}
        for name, track in (('all', None), ('step0', 'step0')):
            values = self.totals(state, track)
            out['buckets'][name] = {'wire_admissions': values['wire_admissions'],
                'reported_credits': values['reported_units']/1e6, 'reserved_unknown_or_pending_credits': values['held_units']/1e6,
                'accounted_credits': values['accounted_units']/1e6,
                'unknown_usage_calls': values['unknown_usage_calls'], 'pending_calls': values['pending_calls']}
        return out


class Transport:
    """Original request fields/keys/SSE parser, with one budgeted wire per call."""
    def __init__(self, ctx, legacy, key_file):
        from core.judge_two_axis import TwoAxisLLMJudge, TRUTH_SYSTEM, INFO_SYSTEM, truth_user, info_user, parse_truth, parse_info
        self.ctx, self.legacy = ctx, legacy
        self.systems = (TRUTH_SYSTEM, INFO_SYSTEM); self.parsers = (parse_truth, parse_info)
        self.users = (truth_user, info_user); self.clients = []
        for slot, engine in enumerate(legacy.engines):
            envkey = engine.cfg['pro'].get('api_key_env', 'R03_UNUSED_API_KEY')
            old, old_file = os.environ.get(envkey), os.environ.pop(envkey + '_FILE', None)
            os.environ[envkey] = 'r03-placeholder-never-used-for-transport'
            try:
                target = inside(ctx.suite, ctx.shared_cache / ('judge%d' % (slot + 1)))
                self.clients.append(TwoAxisLLMJudge(engine.cfg['pro'], cache_dir=str(target), name='pro').llm)
            finally:
                if old is None: os.environ.pop(envkey, None)
                else: os.environ[envkey] = old
                if old_file is not None: os.environ[envkey + '_FILE'] = old_file
        self.key = Path(key_file).read_text().strip()
        require(bool(self.key), 'empty judge key file')

    def request(self, slot, axis, cell):
        client = self.clients[slot]; system = self.systems[axis]
        user = (self.users[0](cell['question'], cell['gold_refs'], cell['prediction'], cell.get('incorrect') or None)
                if axis == 0 else self.users[1](cell['question'], cell['prediction']))
        key = client.cache_key(system, user)
        require(key == self.legacy.engines[slot].request_keys(cell)[axis], 'sender and reader request keys differ')
        kwargs = dict(client.request_kwargs()); extra = kwargs.pop('extra_body', None) or {}
        body = {'model': client.model, 'messages': [{'role': 'system', 'content': system}, {'role': 'user', 'content': user}]}
        body.update(kwargs); body.update(extra); body['stream'] = True
        return key, system, user, body

    def send(self, slot, axis, cell):
        _, _, _, body = self.request(slot, axis, cell)
        url = self.legacy.engines[slot].cfg['pro']['base_url'].rstrip('/') + '/chat/completions'
        return self.legacy.sender.send(url, self.key, body, 120.)

    def row(self, slot, axis, cell, response, ticket):
        from core.judge_two_axis_contract import canonical_sha
        key, system, user, _ = self.request(slot, axis, cell)
        text = (response.get('content') or '').strip()
        normalized = None
        if self.parsers[axis](text) is None and text:
            letter, rule = self.legacy.sender.line_verdict(text, self.parsers[axis])
            if letter is not None:
                normalized = {'rule': rule, 'raw_sha256': hashlib.sha256(text.encode()).hexdigest(), 'raw_chars': len(text)}
                text = letter
        client = self.clients[slot]
        row = {'key': key, 'model': client.model, 'answer': text or '[no content returned by the endpoint]',
            'source': 'api', 'resolved_model': response.get('model'), 'params': client.params_record(),
            'cache_key_version': client.cache_key_version(), 'system_sha256': canonical_sha(system),
            'user_sha256': canonical_sha(user), 'ts': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
            'observation_id': ticket, 'transport': 'r03 shared-budget stream', 'usage': response.get('usage')}
        if normalized is not None: row['normalized'] = normalized
        return row, self.parsers[axis](text) is not None


@contextlib.contextmanager
def request_lock(ctx, key):
    require(__import__('re').fullmatch(r'[0-9a-f]{64}', key), 'invalid canonical request key')
    p = inside(ctx.suite, ctx.suite / 'private/request_locks' / (key + '.lock'))
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open('a') as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try: yield
        finally: fcntl.flock(f, fcntl.LOCK_UN)


def refresh_shared_key(ctx, legacy, slot, key):
    engine = legacy.engines[slot]; rows = []
    for p in sorted(ctx.shared_cache.rglob(engine.cache_name)) if ctx.shared_cache.exists() else []:
        rows.extend(J.matching_cache_rows(p, {key}))
    if rows:
        require(all(r.get('model') == engine.cfg['pro']['model'] for r in rows), 'shared reply model differs')
        engine.write_cache(inside(ctx.root, ctx.judge_root / 'cache/_r03_shared' / str(slot + 1)), rows, ['shared_R03_key_lock'])


def fill(ctx, legacy, args, *, transport=None, budget=None):
    require(args.permit_paid and os.environ.get('SEL_NO_PAY') != '1', 'paid requests are disabled')
    require(args.key_file, 'paid requests require a key-file path')
    require(type(args.reserve_credit_per_wire) in (int, float) and math.isfinite(args.reserve_credit_per_wire)
            and args.reserve_credit_per_wire > 0, 'paid requests need an explicit per-wire credit reservation')
    budget = budget or SharedBudget(ctx.suite)
    workers = getattr(args, 'workers', 4)
    require(type(workers) is int and 1 <= workers <= 8, 'use one to eight independently budgeted input workers')
    current = plan(ctx, legacy)
    if not any(current[4]): return {'status': 'cache_complete', 'wire_calls': 0, 'budget': budget.summary()}
    transport = transport or Transport(ctx, legacy, resolve(ctx.project, args.key_file))
    stopped = threading.Event(); reasons = []; reason_lock = threading.Lock()
    def stop(reason):
        with reason_lock:
            if reason and reason not in reasons: reasons.append(reason)
        stopped.set()
    def one_input(cell):
        sent = 0
        try:
            # The primary/third panel is sequential within one input. Independent
            # inputs may run concurrently, but every wire shares the same ledger.
            for slot in range(3):
                if stopped.is_set(): break
                if slot == 2:
                    first, second = [legacy.view(i, legacy.index(i, ctx.judge_root), cell) for i in (0, 1)]
                    if first['missing'] or second['missing']: break
                    if first['label'] is not None and second['label'] is not None and legacy.S.PTS[first['label']] == legacy.S.PTS[second['label']]: break
                for axis, key in enumerate(legacy.engines[slot].request_keys(cell)):
                    if stopped.is_set(): break
                    if key in legacy.index(slot, ctx.judge_root).rows: continue
                    with request_lock(ctx, key):
                        refresh_shared_key(ctx, legacy, slot, key)
                        if key in legacy.index(slot, ctx.judge_root).rows: continue
                        fresh = []
                        for attempt in range(2):
                            if stopped.is_set(): break
                            ctx.recheck(); legacy.recheck()
                            if hasattr(transport, 'request'): transport.request(slot, axis, cell)
                            while True:
                                ticket, reason = budget.reserve(track=ctx.track, model=J.MODELS[slot], key=key,
                                    batch=ctx.batch, credit_bound=args.reserve_credit_per_wire)
                                if ticket is not None: break
                                if reason.endswith('_credit_reservation_limit') and budget.wait_for_own_reservations(): continue
                                stop(reason); break
                            if ticket is None: break
                            try:
                                response = transport.send(slot, axis, cell)
                            except Exception:
                                response = {'http': None, 'usage': None, 'content': None, 'error': 'transport_exception'}
                            halted = budget.settle(ticket, response); sent += 1
                            if halted: stop(halted)
                            if response.get('http') == 200 and response.get('error') is None:
                                row, valid = transport.row(slot, axis, cell, response, ticket); fresh.append(row)
                                if valid:
                                    fresh = [row]  # Original sender rule after a successful reread.
                                    break
                            if halted: break
                        if fresh:
                            engine = legacy.engines[slot]
                            engine.write_cache(inside(ctx.suite, ctx.shared_cache / ('judge%d' % (slot + 1))), fresh, ['R03_shared_budget'])
                            engine.write_cache(inside(ctx.root, ctx.judge_root / 'cache/_live' / ('judge%d' % (slot + 1))), fresh, ['R03_shared_budget'])
        except BaseException:
            stop('worker_failed_after_preserving_budget'); raise
        return sent
    with ThreadPoolExecutor(max_workers=workers) as pool:
        sent = sum(pool.map(one_input, current[2].values()))
    save(inside(ctx.root, ctx.private / 'budget_progress.json'), budget.summary())
    report = {'status': 'stopped' if reasons else 'sender_pass_finished', 'stop_reasons': reasons,
              'wire_calls_this_pass': sent, 'budget': budget.summary(), 'max_attempts_per_fresh_request_key': 2,
              'input_workers': workers}
    save(inside(ctx.root, ctx.private / ('sender_pass_%d.json' % time.time_ns())), report)
    return report


def effective_method(answers, scores, qid):
    if answers['E'][qid]['answered']: return scores['E'][qid]
    if answers['x'][qid]['answered']: return {'answered': 0, 'score_low': 0, 'score_high': 0, 'input': None, 'judgment_missing': False}
    return scores['EC'][qid]


def paired_delta(candidate, baseline, ids):
    lo = hi = cancelled = unknown = 0
    for q in ids:
        a, b = candidate[q], baseline[q]
        same = (not a['answered'] and not b['answered']) or (a.get('input') is not None and a.get('input') == b.get('input'))
        if same:
            cancelled += 1
            continue
        lo += a['score_low'] - b['score_high']; hi += a['score_high'] - b['score_low']
        unknown += bool(a.get('judgment_missing') or b.get('judgment_missing'))
    return {'n': len(ids), 'net_delta_low': lo, 'net_delta_high': hi, 'same_input_pairs_cancelled': cancelled,
            'pairs_with_missing_judgments_after_cancellation': unknown,
            'interval_kind': 'unresolved-label bounds, not a confidence interval'}


def score(ctx, legacy):
    entries, by_entry, cells, views, missing, report = plan(ctx, legacy)
    labels = {}
    for h, triple in views.items():
        a, b, c = triple
        absent = a['missing'] or b['missing'] or c is not None and c['missing']
        if absent: lo, hi, label, why = -1, 1, '?', 'required_reply_missing'
        else: lo, hi, label, why = legacy.combine(*triple)
        labels[h] = {'sub': True, 'lo': lo, 'hi': hi, 'lab': label, 'inp': h, 'why': why, 'missing': bool(absent)}
    tables, cards, methods, answers_by_generation = {}, {}, {}, {}
    for generation in ctx.generations:
        g = generation['value']; qs = ctx.data[g['split']]; ids = [q['pair_id'] for q in qs]
        answers = {arm: {q: {'answered': int(r['answered'])} for q, r in zip(ids, g['arms'][arm])} for arm in ARMS}
        scores = {}
        for arm in ARMS:
            scores[arm] = {}; lookup = by_entry[generation['name'] + '__' + arm]
            for q in ids:
                if arm == 'EC' and q not in generation['row4']:
                    scores[arm][q] = dict(scores['E'][q])
                elif not answers[arm][q]['answered']:
                    scores[arm][q] = dict(legacy.score(False, None), judgment_missing=False)
                else:
                    require(q in lookup, 'submitted answer missing from export')
                    label = labels[lookup[q]]
                    scores[arm][q] = dict(legacy.score(True, label), judgment_missing=label['missing'])
        grouped = R2.summarize({q['pair_id']: {'premise': q.get('premise')} for q in qs}, answers, scores)
        method = {q: effective_method(answers, scores, q) for q in ids}
        for subset, table in grouped.items():
            selected = [q['pair_id'] for q in qs if subset == 'all' or q.get('premise') == subset]
            for store in [table['arms'], *(r['arms'] for r in table['rows'].values())]:
                for arm in (*ARMS, 'method'): store[arm]['unjudged'] = 0
            for q in selected:
                ax, ae = answers['x'][q]['answered'], answers['E'][q]['answered']
                row = '1' if ax and ae else '2' if ae else '3' if ax else '4'
                for arm in (*ARMS, 'method'):
                    s = method[q] if arm == 'method' else scores[arm][q]
                    add = int(bool(s['answered']) and s.get('judgment_missing', False))
                    table['arms'][arm]['unjudged'] += add; table['rows'][row]['arms'][arm]['unjudged'] += add
            for store in [table['arms'], *(r['arms'] for r in table['rows'].values())]:
                for arm in (*ARMS, 'method'): store[arm]['judge_U'] = store[arm]['U'] - store[arm]['unjudged']
        tables[generation['name']] = {'split': g['split'], 'rung': g['rung'], 'strength_E': g['strength_E'],
            'strength_C': g['strength_C'], 'EC_scope': R2.EC_SCOPE, 'tables': grouped}
        cards[generation['name']], methods[generation['name']], answers_by_generation[generation['name']] = scores, method, answers
    for name, result in tables.items():
        split = result['split']; base = split + '_' + ctx.baseline
        comparisons = {}
        for subset in result['tables']:
            ids = [q['pair_id'] for q in ctx.data[split] if subset == 'all' or q.get('premise') == subset]
            comparisons[subset] = {'solo_E_minus_baseline_solo_E': paired_delta(cards[name]['E'], cards[base]['E'], ids),
                'two_stage_minus_baseline_two_stage': paired_delta(methods[name], methods[base], ids)}
        result['paired_deltas'] = comparisons
    ctx.recheck(); legacy.recheck()
    snapshot = {'manifest_sha256': report['manifest_sha256'], 'contract': legacy.contract, 'items': cards}
    snapshot_id = digest(snapshot)
    write_once(ctx.root, ctx.private / 'score_snapshots' / (snapshot_id + '.json'), snapshot)
    complete = not any(missing)
    summary = {'protocol': PROTOCOL, 'track': ctx.track, 'model': ctx.model,
        'runtime_fingerprint': ctx.identity['fingerprint'], 'manifest_sha256': report['manifest_sha256'],
        'judge_contract_text_sha256': hashlib.sha256(legacy.contract.encode()).hexdigest(),
        'status': 'complete' if complete else 'incomplete_judgments', 'judging_complete': complete,
        'missing_requests': [len(v) for v in missing], 'score_snapshot_sha256': snapshot_id,
        'full_cohort_denominators_preserved': True, 'results': tables,
        'interpretation': 'missing replies remain U [-1,+1]; incomplete bounds are not complete judged results'}
    save(inside(ctx.root, ctx.root / 'summaries' / (ctx.batch + '_gate2.json')), summary)
    billing = SharedBudget(ctx.suite).summary()
    save(inside(ctx.root, ctx.root / 'summaries' / (ctx.batch + '_billing.json')), billing)
    if ctx.track == 'step0':
        import csv
        rows = []
        for result in tables.values():
            for subset, table in result['tables'].items():
                item = {'model': ctx.model, 'rung': result['rung'], 'subset': subset, 'n': table['n'], 'status': summary['status']}
                for arm, label in [('E', 'solo_E'), ('method', 'two_stage')]:
                    item.update({label + '_' + k: table['arms'][arm][k] for k in ('R', 'W', 'H', 'U', 'unjudged', 'net_low', 'net_high')})
                for kind, values in result['paired_deltas'][subset].items():
                    item[kind + '_low'] = values['net_delta_low']; item[kind + '_high'] = values['net_delta_high']
                rows.append(item)
        target = inside(ctx.suite, ctx.suite / 'tables/track0_r02_qwen_fqa_settlement.csv')
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix('.tmp')
        with temporary.open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
        temporary.replace(target)
    return summary


def parser():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument('action', choices=('plan', 'run', 'score'))
    p.add_argument('--project-root', required=True); p.add_argument('--manifest', required=True)
    p.add_argument('--splits', nargs='+'); p.add_argument('--rungs', nargs='+'); p.add_argument('--batch')
    p.add_argument('--selection-code', default='Iteration_01/code/select')
    p.add_argument('--contract-config', default='Iteration_01/code/configs/newsets/sel1203_models.json')
    p.add_argument('--judge-configs', nargs=3, default=['Iteration_01/code/configs/judges/two_axis_v6_gpt62sol.json',
        'Iteration_01/code/configs/judges/two_axis_v6_opus55.json', 'Iteration_01/code/configs/judges/two_axis_v6_gemini31pro.json'])
    p.add_argument('--read-cache-root', dest='read_cache_roots', action='append', default=[])
    p.add_argument('--permit-paid', action='store_true'); p.add_argument('--key-file')
    p.add_argument('--reserve-credit-per-wire', type=float)
    p.add_argument('--workers', type=int, default=4)
    return p


def main(argv=None):
    a = parser().parse_args(argv); os.environ.setdefault('SEL_NO_PAY', '0' if a.permit_paid else '1')
    ctx = Context(a); legacy = Legacy(ctx); current = plan(ctx, legacy)
    print(json.dumps({k: v for k, v in current[-1].items() if k != 'old_cache_import'}, sort_keys=True), flush=True)
    if a.action == 'plan': return 0
    if a.action == 'run' and any(current[4]) and a.permit_paid:
        sent = fill(ctx, legacy, a)
        print(json.dumps(sent, sort_keys=True), flush=True)
    result = score(ctx, legacy)
    print(json.dumps({'status': result['status'], 'track': ctx.track, 'model': ctx.model,
                      'missing_requests': result['missing_requests']}, sort_keys=True), flush=True)
    return 0 if result['judging_complete'] else 3


if __name__ == '__main__':
    raise SystemExit(main())
