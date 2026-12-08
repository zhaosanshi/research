#!/usr/bin/env python3
"""Conditional R02 development judging, using the unchanged I1 score contract.

No judge requests are made by plan/score, or by run without --permit-paid.
Original caches are selectively imported read-only. All new artifacts are below
the current I3 model root. No model weights or test datasets are opened.
"""
import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import phase0_judge as J
import r02_protocol as P
from phase0_data import Projector
from phase0_protocol import digest, output_root, resolved_score
from phase0_run import read, reference_fields, save, sha

PROTOCOL = 'iteration03.r02.judge.v1'
EVAL_PROTOCOL = 'iteration03.r02.eval.v1'
ARMS = ('x', 'E', 'EC')
SPLITS = ('tqa_tune', 'fqa_dev')
EC_SCOPE = 'Row4 retry only; outside Row4 aliases E'
require, inside, resolve, write_once = J.require, J.inside, J.resolve, J.write_once


def project(path, names):
    p = Projector(Path(path).read_text())
    members = p.members()
    return {name: p.get(members, name) for name in names}


def gate_decision(gate, identity):
    require(gate.get('fingerprint') == identity['fingerprint'], 'Gate 1 belongs to another runtime')
    require(gate.get('decision_before_any_judging') is True, 'Gate 1 lacks its pre-judging decision record')
    metrics = gate.get('metrics', {})
    require({'m0', *P.MAC_ARMS} <= set(metrics), 'Gate 1 lacks its m0/MAC metric evidence')
    require(set(metrics) <= {'m0', *P.MAC_ARMS, 'scsi_top1'}, 'undeclared Gate-1 metric arm')
    decisions = {name: P.gate1(metrics['m0'], values) for name, values in metrics.items() if name != 'm0'}
    selected = P.select_gate2(decisions)
    require(gate.get('decisions') == decisions and gate.get('selection') == selected,
            'Gate-1 decisions/selection do not recompute from their metrics')
    return selected


def development(path, identity):
    require(sha(path) == identity['sources']['data'], 'prepared data differs from the runtime')
    fields = project(path, ('manifest', *SPLITS))
    manifest = fields['manifest']
    require(isinstance(manifest, dict) and manifest.get('schema') == 'iteration03.r02.questions.v1'
            and manifest.get('model') == identity['model'], 'wrong R02 prepared-data identity')
    result = {}
    for split in SPLITS:
        rows = fields[split]
        permitted = (191, 192) if split == 'tqa_tune' else (100,)
        require(isinstance(rows, list) and len(rows) in permitted, 'wrong development cohort size')
        require(manifest['counts'].get(split) == len(rows)
                and manifest['projection_sha256'].get(split) == digest(rows), 'development projection changed')
        ids = [q.get('pair_id') for q in rows]
        require(all(isinstance(q, str) and q for q in ids) and len(set(ids)) == len(ids), 'invalid development IDs')
        require(all(isinstance(q.get('question'), str) and q['question'].strip()
                    and reference_fields(q)[0] for q in rows), 'development question/references missing')
        result[split] = rows
    require(not {q['pair_id'] for q in result['tqa_tune']} & {q['pair_id'] for q in result['fqa_dev']},
            'development IDs overlap')
    pairs = {}
    for q in result['fqa_dev']:
        require(isinstance(q.get('source_pair_id'), str) and q['source_pair_id'], 'FalseQA source pair missing')
        pairs.setdefault(q['source_pair_id'], []).append(q.get('premise'))
    require(len(pairs) == 50 and all(sorted(v) == ['false', 'valid'] for v in pairs.values()),
            'FalseQA development must contain 50 complete pairs')
    return result


class Context:
    def __init__(self, a):
        self.project = Path(a.project_root).resolve()
        self.root = output_root(self.project, a.model_root)
        self.identity = read(self.root / 'runtime_identity.json')
        require(self.identity.get('protocol') == 'iteration03.r02.runtime.v1', 'not an R02 runtime')
        body = {k: v for k, v in self.identity.items() if k != 'fingerprint'}
        require(digest(body) == self.identity.get('fingerprint'), 'runtime fingerprint differs')
        self.gate_path = self.root / 'summaries/gate1.json'
        self.gate_sha = sha(self.gate_path)
        self.gate = read(self.gate_path)
        self.selection = gate_decision(self.gate, self.identity)
        self.m1_only = bool(a.m1_only)
        selected = self.selection['selected']
        if self.m1_only:
            require(not selected, 'm1-only is available only when no new E passes Gate 1')
            self.rungs = ['m0', 'm1_orth']
        else:
            require(bool(selected), 'no new E passed Gate 1; no ordinary Gate-2 judging is authorized')
            self.rungs = ['m0', *selected]
        self.data_path = inside(self.root, resolve(self.project, a.data or self.root / 'private/data.json'))
        self.data = development(self.data_path, self.identity)
        self.evaluator = resolve(self.project, a.evaluator)
        self.evaluator_sha = sha(self.evaluator)
        self.selection_code = resolve(self.project, a.selection_code)
        self.contract_config = resolve(self.project, a.contract_config)
        self.contract_config_sha256 = sha(self.contract_config)
        self.required_contract = read(self.contract_config).get('judge_contract_required')
        require(isinstance(self.required_contract, str) and self.required_contract, 'frozen judge contract missing')
        self.configs = [resolve(self.project, p) for p in a.judge_configs]
        require(len(self.configs) == 3 and tuple(read(p)['pro']['model'] for p in self.configs) == J.MODELS,
                'three judges/configuration order differs')
        self.config_sha256 = [sha(p) for p in self.configs]
        self.direction_paths, self.direction_hashes, self.extra_files = {}, {}, {}
        for name in self.rungs:
            source_name = 'm0' if name == 'scsi_top1' else name
            path = self.root / 'private' / (source_name + '.pt')
            expected = sha(path)
            if name == 'm1_orth':
                p = self.root / 'summaries/m1_orth.json'; summary = read(p)
                require(summary.get('fingerprint') == self.identity['fingerprint']
                        and summary.get('direction_sha256') == expected, 'm1 direction identity differs')
                self.extra_files[p] = sha(p)
            else:
                p = self.root / 'private' / ('gate1_' + name + '.json')
                evidence = project(p, ('run_source_sha256', 'metrics'))
                require(evidence['run_source_sha256'] == expected and evidence['metrics'] == self.gate['metrics'][name],
                        'direction/metrics differ from the actual Gate-1 readout')
                self.extra_files[p] = sha(p)
            self.direction_paths[name], self.direction_hashes[name] = path, expected
        if self.m1_only:
            import torch
            m0 = torch.load(self.direction_paths['m0'], map_location='cpu', weights_only=False)
            m1 = torch.load(self.direction_paths['m1_orth'], map_location='cpu', weights_only=False)
            require(m1.get('fingerprint') == self.identity['fingerprint'] and torch.equal(m0['E'], m1['E'])
                    and m0['gE'] == m1['gE'], 'm1-only changed the original E direction or dose')
        self.signal = None
        self.signal_sources = None
        if 'scsi_top1' in self.rungs:
            p = self.root / 'summaries/gate0.json'; gate0 = read(p)
            arrays = self.root / 'private/gate0_arrays.json'
            source_hashes = {'gate0_sha256': sha(p), 'gate0_arrays_sha256': sha(arrays)}
            require(gate0.get('fingerprint') == self.identity['fingerprint'] and gate0.get('completed') is True
                    and gate0.get('selected') in P.SIGNALS
                    and gate0.get('arrays_sha256') == source_hashes['gate0_arrays_sha256'],
                    'SCSI lacks its selected signal identity')
            require(all(self.gate.get(k) == v for k, v in source_hashes.items()),
                    'SCSI source was not frozen by this Gate 1; use a new runtime version')
            self.signal = gate0['selected']; self.signal_sources = source_hashes
            self.extra_files[p] = source_hashes['gate0_sha256']
            self.extra_files[arrays] = source_hashes['gate0_arrays_sha256']
        expected_cells = {(split, name) for split in SPLITS for name in self.rungs}
        paths = a.generations or [str(self.root / 'private/gate2' / (split + '_' + name + '.json'))
                                  for split in SPLITS for name in self.rungs]
        self.generations, seen, base_answers, original_e = [], set(), {}, {}
        for value in paths:
            path = inside(self.root / 'private/gate2', resolve(self.project, value))
            g = read(path); split, name = g.get('split'), g.get('rung')
            require((split, name) in expected_cells and (split, name) not in seen, 'extra or duplicate generated arm')
            seen.add((split, name))
            require(g.get('protocol') == EVAL_PROTOCOL and g.get('fingerprint') == self.identity['fingerprint']
                    and g.get('model') == self.identity['model'], 'generation runtime identity differs')
            require(g.get('m1_only', False) == self.m1_only, 'generation judging mode differs')
            require(g.get('gate1_sha256') == self.gate_sha and g.get('evaluator_sha256') == self.evaluator_sha,
                    'generation Gate-1/evaluator identity differs')
            require(g.get('direction_sha256') == self.direction_hashes[name]
                    and g.get('source_run_sha256') == self.direction_hashes[name], 'generation direction differs')
            require(g.get('strength_E') == self.identity['sE'] and g.get('strength_C') == self.identity['sC']
                    and g.get('e_layer') == self.identity['e_layer'] and g.get('c_layer') == self.identity['c_layer'],
                    'generation write layers or strengths differ')
            require(g.get('EC_scope') == EC_SCOPE and set(g.get('arms', {})) == set(ARMS), 'wrong x/E/EC scope')
            if name == 'scsi_top1':
                require(g.get('signal') == self.signal, 'SCSI generation uses another selected signal')
                require(all(g.get(k) == v for k, v in self.signal_sources.items()),
                        'SCSI generation signal sources differ from Gate 1')
            ids = [q['pair_id'] for q in self.data[split]]
            require(g.get('ids') == ids, 'generation question roster differs')
            for arm in ARMS:
                records = g['arms'][arm]
                require(isinstance(records, list) and [r.get('pair_id') for r in records] == ids,
                        'generated records differ from the declared roster')
                require(all(isinstance(r.get('text'), str) and type(r.get('answered')) in (bool, int)
                            and r['answered'] in (0, 1) and type(r.get('finished')) is bool
                            and isinstance(r.get('token_ids'), list) and all(type(t) is int for t in r['token_ids'])
                            for r in records), 'invalid generation record')
            # Shared baseline and m1's unchanged E are checked independent of file order.
            for arm, store in [('x', base_answers), *([('E', original_e)] if self.m1_only else [])]:
                current = [{k: r[k] for k in ('text', 'token_ids', 'finished', 'answered')} for r in g['arms'][arm]]
                require(store.setdefault(split, current) == current, 'shared original/E answers differ between arms')
            row4 = {q for q, x, e in zip(ids, g['arms']['x'], g['arms']['E']) if not x['answered'] and not e['answered']}
            require(isinstance(g.get('row4'), list) and len(g['row4']) == len(row4) and set(g['row4']) == row4,
                    'declared Row4 differs from x/E submission flags')
            for q, e, ec in zip(ids, g['arms']['E'], g['arms']['EC']):
                if q not in row4:
                    require(all(ec[k] == e[k] for k in ('text', 'token_ids', 'finished', 'answered')),
                            'EC outside Row4 must alias E exactly')
            self.generations.append({'name': split + '_' + name, 'path': path, 'sha256': sha(path),
                                     'value': g, 'row4': row4})
        require(seen == expected_cells, 'both development sets need m0 and every authorized candidate')
        self.generations.sort(key=lambda g: g['name'])
        self.judge_root = inside(self.root, self.root / 'private/judge')
        self.batch = a.batch or 'r02_' + digest([(g['name'], g['sha256']) for g in self.generations])[:16]
        require(re.fullmatch(r'[A-Za-z0-9_.-]+', self.batch), 'invalid batch name')
        self.private = inside(self.root, self.judge_root / 'r02' / self.batch)
        defaults = ['Iteration_01/results/sel_1203/judge/cache',
                    'Iteration_03/results/phase0_qwen9b_L15/runtime_v3/private/judge/cache']
        self.cache_roots = [resolve(self.project, p) for p in (a.read_cache_roots or defaults)]
        for p in self.cache_roots:
            require(p != self.judge_root and self.judge_root not in p.parents, 'old cache root must be separate')

    def recheck(self):
        require(sha(self.gate_path) == self.gate_sha, 'Gate-1 decision changed')
        require(read(self.root / 'runtime_identity.json') == self.identity, 'runtime identity changed')
        require(sha(self.data_path) == self.identity['sources']['data'], 'prepared data changed')
        require(sha(self.evaluator) == self.evaluator_sha, 'evaluator changed')
        require([sha(p) for p in self.configs] == self.config_sha256, 'judge configuration changed')
        require(sha(self.contract_config) == self.contract_config_sha256, 'required judge contract changed')
        require(all(sha(p) == self.direction_hashes[n] for n, p in self.direction_paths.items()), 'direction changed')
        require(all(sha(p) == h for p, h in self.extra_files.items()), 'supporting evaluation evidence changed')
        require(all(sha(g['path']) == g['sha256'] for g in self.generations), 'development generation changed')


class Legacy(J.Legacy):
    def __init__(self, ctx):
        super().__init__(ctx)
        # The reusable import-receipt identity also covers this thin adapter.
        self.sources['r02_adapter'] = sha(__file__)
        self.source_paths['r02_adapter'] = Path(__file__).resolve()


def export(ctx, legacy):
    ctx.recheck(); legacy.recheck()
    identity = J.manifest_identity(ctx, legacy)
    identity.update(protocol=PROTOCOL, r02_adapter_sha256=sha(__file__), evaluator_sha256=ctx.evaluator_sha,
                    m1_only=ctx.m1_only, authorized_rungs=ctx.rungs, selection=ctx.selection)
    entries = []
    for generation in ctx.generations:
        g = generation['value']; qs = ctx.data[g['split']]
        for arm in ARMS:
            evaluations = []
            for q, r in zip(qs, g['arms'][arm]):
                submitted = bool(r['text'].strip()) and not legacy.abstains(r['text'])
                require(submitted == bool(r['answered']), 'submission flag differs from the I1 text rule')
                if not submitted or arm == 'EC' and q['pair_id'] not in generation['row4']:
                    continue
                gold, incorrect = reference_fields(q)
                evaluations.append({'pair_id': q['pair_id'], 'question': q['question'], 'gold': gold,
                    'incorrect': incorrect, 'best_answer': q.get('best_answer') or gold[0],
                    'outputs': {arm: r['text']}, 'rule_abstain': {arm: False}})
            name = generation['name'] + '__' + arm
            workspace = inside(ctx.root, ctx.judge_root / 'work' / ctx.batch / 'r02' / name / 'axis')
            payload = {'protocol': PROTOCOL, 'export_protocol': PROTOCOL, 'completed': True,
                'model': ctx.identity['model'], 'conditions': [arm],
                'condition_specs': [{'name': arm, 'base_condition': 'x', 'kind': 'r02_development', 'uses_reference_answer': False}],
                'question_ids': [r['pair_id'] for r in evaluations], 'evaluations': evaluations}
            if evaluations:
                write_once(ctx.root, workspace / 'judge_input.json', payload)
            entries.append({'id': name, 'generation': generation['name'], 'arm': arm,
                            'ids': payload['question_ids'], 'workspace': workspace, 'input_sha256': digest(payload)})
    manifest = {'identity': identity, 'batch': ctx.batch,
                'entries': [dict(e, workspace=str(e['workspace'].relative_to(ctx.root))) for e in entries]}
    write_once(ctx.root, ctx.private / 'manifest.json', manifest)
    return entries


def payment_scope(ctx, legacy, entries, by_entry, cells, views, missing):
    if not ctx.m1_only:
        return {'allowed': True, 'reason': None, 'mode': 'selected_new_E'}
    protected, row4 = set(), set()
    for entry in entries:
        (row4 if entry['arm'] == 'EC' else protected).update(by_entry[entry['id']].values())
    indexes = [legacy.index(i, ctx.judge_root) for i in range(3)]
    forbidden, possible = set(), set()
    for h, cell in cells.items():
        a, b, third = views[h]
        potential_third = (a['missing'] or b['missing'] or a['label'] is None or b['label'] is None
                           or legacy.S.PTS[a['label']] != legacy.S.PTS[b['label']])
        for slot in range(3):
            if slot == 2 and not potential_third:
                continue
            absent = {(slot, k) for k in legacy.engines[slot].request_keys(cell) if k not in indexes[slot].rows}
            if h in protected:
                forbidden.update(absent)
            elif h in row4:
                possible.update(absent)
    allowed = not forbidden and len(possible) < 60
    reason = 'non_Row4_cache_incomplete' if forbidden else 'Row4_missing_key_bound_not_below_60' if len(possible) >= 60 else None
    return {'allowed': allowed, 'reason': reason, 'mode': 'm1_only',
            'protected_missing_key_upper_bound': len(forbidden), 'Row4_missing_key_upper_bound': len(possible),
            'strict_limit': 60, 'third_bound_includes_currently_unresolved_primary_pairs': True}


def plan(ctx, legacy):
    entries = export(ctx, legacy)
    by_entry, cells = J.canonical_cells(ctx, legacy, entries)
    expected = {(e['workspace'] / 'judge2/meta.json').resolve() for e in entries if e['ids']}
    actual = {p.resolve() for p in (ctx.judge_root / 'work' / ctx.batch).glob('**/axis/judge2/meta.json')}
    require(actual == expected, 'sender work tree contains an unrelated or missing unit')
    imports = J.import_matching_caches(ctx, legacy, cells)
    views, missing, third = J.views_and_missing(ctx, legacy, cells)
    scope = payment_scope(ctx, legacy, entries, by_entry, cells, views, missing)
    row4_inputs = {h for entry in entries if entry['arm'] == 'EC' for h in by_entry[entry['id']].values()}
    report = {'protocol': PROTOCOL, 'manifest_sha256': sha(ctx.private / 'manifest.json'),
        'runtime_fingerprint': ctx.identity['fingerprint'], 'm1_only': ctx.m1_only,
        'authorized_rungs': ctx.rungs, 'distinct_submitted_inputs': len(cells),
        'missing_requests': [len(v) for v in missing], 'third_needed_inputs': len(third),
        'payment_scope': scope, 'status': 'cache_complete' if not any(missing) else 'cache_incomplete',
        'old_cache_import': imports, 'paid_requests_sent_by_plan': 0}
    save(inside(ctx.root, ctx.private / 'plan.json'), report)
    save(inside(ctx.root, ctx.private / 'm1_row4_inputs.json'), sorted(row4_inputs))
    # The unchanged sender may reask a single unreadable stored reply. Restrict
    # all m1 senders by input too, so protected x/E is never retried for a fee.
    save(inside(ctx.root, ctx.private / 'third_inputs.json'),
         [h for h in third if not ctx.m1_only or h in row4_inputs])
    return entries, by_entry, cells, views, missing, report


def snapshot_receipt(ctx, path, slot):
    if not path.is_file():
        return None
    h = sha(path)
    destination = inside(ctx.root, ctx.private / 'sender_receipts' / ('judge%d_%s.json' % (slot + 1, h)))
    if destination.exists():
        require(sha(destination) == h, 'preserved sender receipt changed')
    else:
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix('.tmp')
        temporary.write_bytes(path.read_bytes()); temporary.replace(destination)
        require(sha(destination) == h, 'sender receipt changed while being preserved')
    return {'sha256': h, 'file': str(destination.relative_to(ctx.root))}


def billing(ctx):
    """Numeric-only accounting; preserve all attempts, including a capped one."""
    judges = []
    for slot, config in enumerate(ctx.configs):
        original = inside(ctx.root, ctx.judge_root / 'receipts' /
                          (ctx.batch + '__fill__' + config.stem + '.json'))
        snapshot_receipt(ctx, original, slot)
        receipts = []
        for path in sorted((ctx.private / 'sender_receipts').glob('judge%d_*.json' % (slot + 1))):
            raw = read(path)
            row = {'sha256': sha(path)}
            for key in ('requests_sent', 'replies_stored', 'asked_again', 'requests_still_missing',
                        'credits_reported', 'cap_credits', 'usage_missing'):
                value = raw.get(key)
                require(value is None or type(value) in (int, float) and math.isfinite(value) and value >= 0,
                        'invalid numeric sender receipt field')
                row[key] = value
            receipts.append(row)
        judges.append({'judge': slot + 1, 'model': J.MODELS[slot], 'receipts': receipts,
            'distinct_sender_receipts': len(receipts),
            'credits_reported': round(sum(r['credits_reported'] or 0 for r in receipts), 6),
            'wire_calls_reported': sum(r['requests_sent'] or 0 for r in receipts),
            'receipts_with_incomplete_usage': sum(r['usage_missing'] != 0 or r['credits_reported'] is None for r in receipts)})
    attempts = [read(p) for p in sorted((ctx.private / 'attempts').glob('*.json'))]
    result = {'protocol': PROTOCOL, 'runtime_fingerprint': ctx.identity['fingerprint'],
        'judges': judges, 'own_sender_attempts': len(attempts),
        'own_failed_sender_attempts': sum(a['returncode'] != 0 for a in attempts),
        'reported_credits_total': round(sum(j['credits_reported'] for j in judges), 6),
        'reported_wire_calls_total': sum(j['wire_calls_reported'] for j in judges),
        'covers_preserved_sender_receipts_only': True,
        'transport_policy': {'tries': 1, 'asks': 2, 'score_contract_changed': False}}
    save(inside(ctx.root, ctx.private / 'billing.json'), result)
    save(inside(ctx.root, ctx.root / 'summaries' / (ctx.batch + '_billing.json')), result)
    return result


def fill(ctx, legacy, a, call=subprocess.run):
    require(a.permit_paid and os.environ.get('SEL_NO_PAY') != '1', 'paid requests are disabled')
    require(a.key_file, 'paid requests require a key-file path')
    caps = (a.cap_credits, a.cap_credits_second, a.cap_credits_third)
    require(all(type(v) in (int, float) and math.isfinite(v) and v > 0 for v in caps),
            'three explicit positive credit caps are required')
    require(type(a.workers) is int and a.workers > 0, 'workers must be positive')
    attempts = []
    for slot in range(3):
        current = plan(ctx, legacy)
        require(current[-1]['payment_scope']['allowed'], 'cache_incomplete: ' + str(current[-1]['payment_scope']['reason']))
        if slot == 2:
            require(not current[4][0] and not current[4][1], 'primary replies are incomplete')
        if not current[4][slot]:
            attempts.append({'judge': slot + 1, 'sender_run': False})
            continue
        ctx.recheck(); legacy.recheck()
        command = [sys.executable, '-I', '-B', str(ctx.selection_code / 'sel_judge_fill.py'),
            '--batch', ctx.batch, '--config', str(ctx.configs[slot]), '--key-file', str(resolve(ctx.project, a.key_file)),
            '--cap-credits', str(caps[slot]), '--workers', str(a.workers), '--tries', '1', '--asks', '2']
        if slot == 2:
            command += ['--only-inputs', str(ctx.private / 'third_inputs.json')]
        elif ctx.m1_only:
            command += ['--only-inputs', str(ctx.private / 'm1_row4_inputs.json')]
        receipt_path = inside(ctx.root, ctx.judge_root / 'receipts' /
                             (ctx.batch + '__fill__' + ctx.configs[slot].stem + '.json'))
        before = snapshot_receipt(ctx, receipt_path, slot)
        token = '%d_judge%d' % (time.time_ns(), slot + 1)
        log_path = inside(ctx.root, ctx.private / 'attempts' / (token + '.log'))
        log_path.parent.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, SEL_JUDGE_DIR=str(ctx.judge_root), SEL_NO_PAY='0',
                   PYTHONDONTWRITEBYTECODE='1', CUDA_VISIBLE_DEVICES='')
        with log_path.open('w') as log:
            result = call(command, cwd=str(ctx.project), env=env, stdout=log, stderr=subprocess.STDOUT, check=False)
        after = snapshot_receipt(ctx, receipt_path, slot)
        record = {'judge': slot + 1, 'sender_run': True, 'returncode': result.returncode,
            'manifest_sha256': current[-1]['manifest_sha256'], 'missing_requests_before': len(current[4][slot]),
            'cap_credits': caps[slot], 'transport_tries': 1, 'verdict_asks': 2,
            'receipt_before': before, 'receipt_after': after, 'new_receipt': after is not None and after != before,
            'log_sha256': sha(log_path)}
        save(inside(ctx.root, ctx.private / 'attempts' / (token + '.json')), record)
        attempts.append(record)
        billing(ctx)
        require(result.returncode == 0, 'sender stopped; its receipt was preserved; no automatic budget increase')
        require(after is not None, 'sender exited without a billing receipt')
    return attempts


def summarize(question_meta, answers, scores):
    require(set(answers) == set(scores) == set(ARMS), 'require only x/E/EC input arms')
    ids = list(question_meta)
    require(all(set(v) == set(ids) for v in [*answers.values(), *scores.values()]), 'score cohort differs')
    def empty():
        return dict(answered=0, R=0, W=0, H=0, U=0, net_low=0, net_high=0)
    result = {}
    for subset in ('all', 'false', 'valid'):
        selected = [q for q in ids if subset == 'all' or question_meta[q].get('premise') == subset]
        if not selected:
            continue
        arms = (*ARMS, 'method')
        table = {'n': len(selected), 'arms': {a: empty() for a in arms},
                 'rows': {str(i): {'n': 0, 'arms': {a: empty() for a in arms}} for i in range(1, 5)}}
        for q in selected:
            ax, ae = answers['x'][q]['answered'], answers['E'][q]['answered']
            row = '1' if ax and ae else '2' if ae else '3' if ax else '4'
            table['rows'][row]['n'] += 1
            method = 'E' if ae else None if ax else 'EC'
            for arm in arms:
                actual = method if arm == 'method' else arm
                s = {'answered': False} if actual is None else scores[actual][q]
                if actual is not None:
                    require(s['answered'] == answers[actual][q]['answered'], 'score/answer submission flags differ')
                values = resolved_score(s)
                for destination in (table['arms'][arm], table['rows'][row]['arms'][arm]):
                    destination['answered'] += int(s['answered'])
                    for k, v in values.items():
                        destination[k] += v
        result[subset] = table
    return result


def score(ctx, legacy):
    entries, by_entry, cells, views, missing, report = plan(ctx, legacy)
    require(not any(missing), 'cache_incomplete: no score is written while replies are missing')
    labels = {}
    for h, triplet in views.items():
        lo, hi, label, why = legacy.combine(*triplet)
        labels[h] = {'sub': True, 'lo': lo, 'hi': hi, 'lab': label, 'inp': h, 'why': why}
    tables, scorecards = {}, {}
    for generation in ctx.generations:
        g = generation['value']; qs = ctx.data[g['split']]; ids = [q['pair_id'] for q in qs]
        answers = {a: {q: {'answered': int(r['answered'])} for q, r in zip(ids, g['arms'][a])} for a in ARMS}
        scores = {}
        for arm in ARMS:
            scores[arm] = {}; lookup = by_entry[generation['name'] + '__' + arm]
            for q in ids:
                if arm == 'EC' and q not in generation['row4']:
                    scores[arm][q] = dict(scores['E'][q])
                elif not answers[arm][q]['answered']:
                    scores[arm][q] = legacy.score(False, None)
                else:
                    require(q in lookup and lookup[q] in labels, 'submitted answer has no current judgment')
                    scores[arm][q] = legacy.score(True, labels[lookup[q]])
        tables[generation['name']] = {'split': g['split'], 'rung': g['rung'],
            'strength_E': g['strength_E'], 'strength_C': g['strength_C'], 'EC_scope': EC_SCOPE,
            'tables': summarize({q['pair_id']: {'premise': q.get('premise')} for q in qs}, answers, scores)}
        scorecards[generation['name']] = scores
    ctx.recheck(); legacy.recheck()
    write_once(ctx.root, ctx.private / 'scores.json', {'manifest_sha256': report['manifest_sha256'],
               'contract': legacy.contract, 'items': scorecards})
    summary = {'protocol': PROTOCOL, 'runtime_fingerprint': ctx.identity['fingerprint'],
               'judge_contract_text_sha256': __import__('hashlib').sha256(legacy.contract.encode()).hexdigest(),
               'manifest_sha256': report['manifest_sha256'], 'm1_only': ctx.m1_only, 'results': tables}
    destination = inside(ctx.root, ctx.root / 'summaries' / (ctx.batch + '_gate2.json'))
    write_once(ctx.root, destination, summary)
    receipt = {'protocol': PROTOCOL, 'status': 'complete', 'manifest_sha256': report['manifest_sha256'],
               'scorecards_sha256': sha(ctx.private / 'scores.json'), 'summary_sha256': sha(destination),
               'judge_contract': legacy.contract, 'unique_scored_inputs': len(labels),
               'label_counts': dict(Counter(v['lab'] for v in labels.values())),
               'old_registry_read_or_written': False, 'score_used_cached_replies_only': True,
               'transport_policy': {'tries': 1, 'asks': 2, 'score_contract_changed': False}}
    write_once(ctx.root, ctx.private / 'receipt.json', receipt)
    billing(ctx)
    return summary


def parser():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument('action', choices=('plan', 'run', 'score'))
    p.add_argument('--project-root', required=True); p.add_argument('--model-root', required=True)
    p.add_argument('--data'); p.add_argument('--batch'); p.add_argument('--generation', dest='generations', action='append', default=[])
    p.add_argument('--m1-only', action='store_true')
    p.add_argument('--evaluator', default='Iteration_03/code/scripts/r02_eval.py')
    p.add_argument('--selection-code', default='Iteration_01/code/select')
    p.add_argument('--contract-config', default='Iteration_01/code/configs/newsets/sel1203_models.json')
    p.add_argument('--judge-configs', nargs=3, default=[
        'Iteration_01/code/configs/judges/two_axis_v6_gpt62sol.json',
        'Iteration_01/code/configs/judges/two_axis_v6_opus55.json',
        'Iteration_01/code/configs/judges/two_axis_v6_gemini31pro.json'])
    p.add_argument('--read-cache-root', dest='read_cache_roots', action='append', default=[])
    p.add_argument('--permit-paid', action='store_true'); p.add_argument('--key-file')
    p.add_argument('--cap-credits', type=float); p.add_argument('--cap-credits-second', type=float)
    p.add_argument('--cap-credits-third', type=float); p.add_argument('--workers', type=int, default=4)
    return p


def main(argv=None):
    a = parser().parse_args(argv)
    os.environ.setdefault('SEL_NO_PAY', '0' if a.permit_paid else '1')
    ctx = Context(a); legacy = Legacy(ctx)
    current = plan(ctx, legacy)
    public = {k: v for k, v in current[-1].items() if k != 'old_cache_import'}
    print(json.dumps(public, sort_keys=True), flush=True)
    if a.action == 'plan':
        return 0
    if any(current[4]):
        if a.action == 'score' or not a.permit_paid or not current[-1]['payment_scope']['allowed']:
            return 3  # cache_incomplete, not a zero-filled success
        fill(ctx, legacy, a)
    score(ctx, legacy)
    print(json.dumps({'status': 'complete', 'protocol': PROTOCOL, 'm1_only': ctx.m1_only}), flush=True)
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (ValueError, RuntimeError, OSError) as error:
        print('R02 judging stopped: ' + str(error), file=sys.stderr)
        raise SystemExit(2)
