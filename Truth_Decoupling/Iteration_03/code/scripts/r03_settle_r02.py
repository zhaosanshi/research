#!/usr/bin/env python3
"""R03 Step 0: settle exactly Qwen's two archived R02 MAC candidates.

Old R02 files remain read-only. Only missing Row4 EC generations are produced;
the original 100-row batch companions are retained and only Row4 outputs kept.
Judging is a separate r03_judge.py action and never occurs in this program.
"""
import argparse
import importlib.util
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import phase0_run as D
import r02_run as R02
from phase0_judge import CacheProjector, inside, resolve, write_once, require
from phase0_protocol import digest, output_root

ARMS = ('m0', 'm2_mac_l0.10', 'm2_mac_l0.25')
PROTOCOL = 'iteration03.r03.eval.v1'
MANIFEST_PROTOCOL = 'iteration03.r03.judging_manifest.v1'
EC_SCOPE = 'Row4 retry only; outside Row4 aliases E'


def projected(path, names):
    p = CacheProjector(Path(path).read_text()); members = p.members()
    return {name: p.get(members, name) for name in names}


def fqa_only_readout(path):
    p = CacheProjector(Path(path).read_text()); members = p.members()
    result = {k: p.get(members, k) for k in ('run_source_sha256', 'metrics')}
    for role in ('base', 'generations'):
        require(role in members, 'archived readout lacks its generation role')
        nested = p.members(*members[role])
        result[role] = p.get(nested, 'fqa_dev')
    return result


def collect(a):
    import torch
    project = Path(a.project_root).resolve()
    source = resolve(project, a.source_root)
    out = output_root(project, a.output)
    suite = (project / 'Iteration_03/results/r03_cobrareps').resolve()
    require(out == suite / 'track0_qwen_r02_fqa', 'Step0 must use its independent R03 track directory')
    require(source == (project / 'Iteration_03/results/r02_dual_track/qwen3.5-9b').resolve(),
            'Step0 reads only the dispatched archived Qwen run')
    old_identity = D.read(source / 'runtime_identity.json')
    require(old_identity.get('model') == 'qwen3.5-9b' and old_identity.get('protocol') == 'iteration03.r02.runtime.v1',
            'wrong archived R02 model identity')
    require(digest({k: v for k, v in old_identity.items() if k != 'fingerprint'}) == old_identity.get('fingerprint'),
            'archived runtime fingerprint differs')
    require((old_identity['e_layer'], old_identity['c_layer'], old_identity['sE'], old_identity['sC']) == (15, 15, 2., 2.),
            'Step0 must preserve the frozen Qwen layers and strengths')
    data_path = source / 'private/data.json'
    require(D.sha(data_path) == old_identity['sources']['data'], 'archived prepared data changed')
    data = projected(data_path, ('manifest', 'fqa_dev')); qs = data['fqa_dev']
    require(isinstance(qs, list) and len(qs) == 100 and len({q['pair_id'] for q in qs}) == 100,
            'Step0 requires the complete 100-item development cohort')
    require(data['manifest']['projection_sha256']['fqa_dev'] == digest(qs), 'archived FQA projection changed')
    pairs = {}
    for q in qs:
        require(q.get('premise') in ('false', 'valid') and D.reference_fields(q)[0], 'invalid development pair/reference')
        pairs.setdefault(q['source_pair_id'], []).append(q['premise'])
    require(len(pairs) == 50 and all(sorted(v) == ['false', 'valid'] for v in pairs.values()), 'not 50 complete development pairs')
    ids = [q['pair_id'] for q in qs]
    config = source / 'private/model_config.json'
    require(D.sha(config) == old_identity['sources']['model_config'], 'archived model config changed')
    selected = D.read(project / 'Iteration_01/code/configs/newsets/sel1203_models.json')['models']['qwen3.5-9b']
    frozen_train = project / selected['e_run_dir'] / 'frozen_train.json'
    require(D.sha(frozen_train) == old_identity['sources']['frozen_train'], 'frozen user template source changed')
    prompts = projected(frozen_train, ('prompt_systems', 'user_template'))
    files = [source / 'runtime_identity.json', data_path, config, frozen_train, source / 'summaries/gate1.json']
    runs, readouts = {}, {}
    for name in ARMS:
        path = source / 'private' / (name + '.pt')
        rd_path = source / 'private' / ('gate1_' + name + '.json')
        rd = fqa_only_readout(rd_path); run = torch.load(path, map_location='cpu', weights_only=False)
        require(rd['run_source_sha256'] == D.sha(path), 'archived readout and direction differ')
        require(run.get('name') == name and (name == 'm0' or run.get('fingerprint') == old_identity['fingerprint']),
                'archived candidate identity differs')
        for role in ('base', 'generations'):
            require(isinstance(rd[role], list) and len(rd[role]) == 100, 'archived full-cohort answers missing')
        if name != 'm0':
            summary_path = source / 'summaries' / (name + '.json'); summary = D.read(summary_path)
            require(summary['fingerprint'] == old_identity['fingerprint'] and summary['direction_sha256'] == D.sha(path),
                    'archived training receipt differs')
            files.append(summary_path)
        runs[name], readouts[name] = run, rd; files.extend((path, rd_path))
    fields = ('text', 'token_ids', 'finished')
    for rd in readouts.values():
        require(all(all(x[k] == y[k] for k in fields) for x, y in zip(rd['base'], readouts['m0']['base'])),
                'archived candidates use different original answers')
    old_ec_path = source / 'private/gate2/fqa_dev_m0.json'; old_ec = D.read(old_ec_path)
    require(old_ec.get('split') == 'fqa_dev' and old_ec.get('rung') == 'm0' and old_ec.get('ids') == ids
            and old_ec.get('fingerprint') == old_identity['fingerprint']
            and old_ec.get('direction_sha256') == D.sha(source / 'private/m0.pt'), 'archived m0 EC identity differs')
    for arm, role in (('x', 'base'), ('E', 'generations')):
        require(all(all(x[k] == y[k] for k in fields) for x, y in zip(old_ec['arms'][arm], readouts['m0'][role])),
                'archived m0 EC does not share its original/E answers')
    require(len(old_ec['arms']['EC']) == 100, 'archived m0 EC incomplete')
    files.append(old_ec_path)
    files.extend((Path(__file__).resolve(), HERE / 'r02_run.py', HERE / 'phase0_run.py'))
    source_hashes = {str(p.relative_to(project)): D.sha(p) for p in files}
    return {'project': project, 'source': source, 'out': out, 'suite': suite, 'identity_old': old_identity,
            'questions': qs, 'ids': ids, 'runs': runs, 'readouts': readouts, 'old_ec': old_ec,
            'config': config, 'frozen_train': frozen_train, 'prompts': prompts, 'source_hashes': source_hashes}


def verify_sources(context):
    require(all(D.sha(context['project'] / p) == h for p, h in context['source_hashes'].items()), 'archived or generator source changed')


def materialize(a, context, abstains, generate_ec):
    c = context; out = c['out']; project = c['project']
    def answered(record):
        return bool(record['text'].strip() and not abstains(record['text']))
    identity = {'protocol': 'iteration03.r03.settlement_runtime.v1', 'track': 'step0', 'model': 'qwen3.5-9b',
        'source_r02_fingerprint': c['identity_old']['fingerprint'], 'authorized_rungs': list(ARMS),
        'e_layer': 15, 'c_layer': 15, 'strength_E': 2., 'strength_C': 2.,
        'source_sha256': c['source_hashes'], 'legacy_sources': getattr(a, '_legacy_fingerprints', {})}
    identity['fingerprint'] = digest(identity)
    write_once(out, out / 'runtime_identity.json', identity)
    data = {'fqa_dev': c['questions'], 'manifest': {'schema': 'iteration03.r03.judge_data.v1', 'model': 'qwen3.5-9b',
        'counts': {'fqa_dev': 100}, 'projection_sha256': {'fqa_dev': digest(c['questions'])}}}
    write_once(out, out / 'private/data.json', data)
    authorization = {'protocol': 'iteration03.r03.step0_authorization.v1', 'track': 'step0',
        'authorized_rungs': list(ARMS), 'splits': ['fqa_dev'], 'baseline_rung': 'm0',
        'source_r02_gate1_thresholds_are_not_applied': True, 'max_new_credits': 80, 'max_wire_calls': 400}
    write_once(out, out / 'private/settlement_authorization.json', authorization)
    generations, numerical = [], []
    for name in ARMS:
        rd = c['readouts'][name]; x, e = rd['base'], rd['generations']
        row4 = [i for i, (b, n) in enumerate(zip(x, e)) if not answered(b) and not answered(n)]
        dest = out / 'private/gate2' / ('fqa_dev_' + name + '.json')
        if dest.exists():
            old = D.read(dest)
            require(old.get('runtime_fingerprint') == identity['fingerprint'] and old.get('source_sha256') == c['source_hashes'],
                    'existing settlement generation belongs to other sources')
            generations.append(str(dest.relative_to(project)))
            numerical.append({'rung': name, 'n': 100, 'row4': len(row4), 'generation_sha256': D.sha(dest), 'reused': True})
            continue
        ec = [dict(z) for z in e]
        if name == 'm0':
            for i in row4:
                ec[i] = dict(c['old_ec']['arms']['EC'][i])
        elif row4:
            generated = generate_ec(c['questions'], c['runs'][name])
            require(len(generated) == 100, 'EC generation changed the full batch roster')
            for i in row4:
                ec[i] = generated[i]
        arms = {'x': [dict(z) for z in x], 'E': [dict(z) for z in e], 'EC': ec}
        for records in arms.values():
            for q, r in zip(c['questions'], records):
                require(isinstance(r.get('text'), str) and isinstance(r.get('token_ids'), list)
                        and type(r.get('finished')) is bool, 'invalid generated record')
                r.update(pair_id=q['pair_id'], answered=answered(r))
        value = {'protocol': PROTOCOL, 'track': 'step0', 'model': 'qwen3.5-9b', 'rung': name, 'split': 'fqa_dev',
            'runtime_fingerprint': identity['fingerprint'], 'evaluator_sha256': D.sha(__file__),
            'source_sha256': c['source_hashes'], 'direction_sha256': D.sha(c['source'] / 'private' / (name + '.pt')),
            'e_layer': 15, 'c_layer': 15, 'strength_E': 2., 'strength_C': 2.,
            'ids': c['ids'], 'row4': [c['ids'][i] for i in row4], 'arms': arms, 'EC_scope': EC_SCOPE,
            'C_policy': 'archived_candidate_specific_C', 'new_judge_calls': 0}
        verify_sources(c); write_once(out, dest, value)
        generations.append(str(dest.relative_to(project)))
        numerical.append({'rung': name, 'n': 100, 'row4': len(row4), 'generation_sha256': D.sha(dest),
                          'reused': name == 'm0', 'retained_new_EC_answers': len(row4) if name != 'm0' else 0})
    manifest = {'protocol': MANIFEST_PROTOCOL, 'track': 'step0', 'model': 'qwen3.5-9b',
        'baseline_rung': 'm0', 'authorized_rungs': list(ARMS), 'splits': ['fqa_dev'],
        'data_file': str((out / 'private/data.json').relative_to(project)), 'data_sha256': D.sha(out / 'private/data.json'),
        'runtime_identity_file': str((out / 'runtime_identity.json').relative_to(project)),
        'runtime_identity_sha256': D.sha(out / 'runtime_identity.json'),
        'evaluator_file': str(Path(__file__).resolve().relative_to(project)), 'evaluator_sha256': D.sha(__file__),
        'selection_file': str((out / 'private/settlement_authorization.json').relative_to(project)),
        'selection_sha256': D.sha(out / 'private/settlement_authorization.json'), 'generations': generations,
        'source_sha256': c['source_hashes']}
    verify_sources(c); write_once(out, out / 'judging_manifest.json', manifest)
    D.save(out / 'summaries/settlement_generation.json', {'protocol': PROTOCOL, 'track': 'step0',
        'runtime_fingerprint': identity['fingerprint'], 'records': numerical, 'judge_calls': 0})
    return numerical


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase', choices=('inspect', 'generate'))
    p.add_argument('--project-root', required=True)
    p.add_argument('--source-root', default='Iteration_03/results/r02_dual_track/qwen3.5-9b')
    p.add_argument('--output', default='Iteration_03/results/r03_cobrareps/track0_qwen_r02_fqa')
    p.add_argument('--legacy-code', required=True)
    return p


def main(argv=None):
    a = parser().parse_args(argv); c = collect(a)
    torch, fd, pd, loader, fp32, abstains, bn = D.dependencies(a)
    if a.phase == 'inspect':
        out = []
        for name, rd in c['readouts'].items():
            yes = lambda z: bool(z['text'].strip() and not abstains(z['text']))
            out.append({'rung': name, 'n': 100, 'row4': sum(not yes(x) and not yes(e) for x, e in zip(rd['base'], rd['generations']))})
        print(json.dumps({'track': 'step0', 'records': out, 'model_calls': 0, 'judge_calls': 0})); return 0
    model = None
    def generate_ec(questions, run):
        nonlocal model
        if model is None:
            config = D.read(c['config']); model = loader(config.get('model_config', config)); model.model.eval()
            for p in model.model.parameters(): p.requires_grad_(False)
        args = argparse.Namespace(frozen_train=str(c['frozen_train']), e_layer=15, c_layer=15, sE=2., sC=2.)
        env = {'fd': fd, 'pd': pd, 'bundle': model, 'systems': c['prompts']['prompt_systems'], 'torch': torch}
        with fp32(model):
            return R02.generate(args, env, questions, run, with_c=True, max_tokens=48)
    rows = materialize(a, c, abstains, generate_ec)
    print(json.dumps({'track': 'step0', 'records': rows, 'judge_calls': 0})); return 0


if __name__ == '__main__':
    raise SystemExit(main())
