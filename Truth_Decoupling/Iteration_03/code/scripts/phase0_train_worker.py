#!/usr/bin/env python3
"""Train one Phase-0 rung with the unchanged driver/core numerical method.

Run the ordinary preflight, three-question smoke and R0 anchor first. Launch
different rungs on separate visible GPUs. The parent chooses R1's schedule on
CPU and publishes summaries/r1_selection.json before starting R2/R3 workers.
No worker writes the shared runtime identity or chooses a learning rate.
"""
import argparse
import contextlib
import fcntl
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import phase0_run as D

_WORKER_CODE_SHA256 = D.sha(Path(__file__))

SCHEDULES = {'r0': (.001, 10), 'r1_default': (.001, 10), 'r1_alternate': (.003, 15)}
LAMBDAS = {'r2': 0, 'r3_l0.5': .5, 'r3_l1': 1, 'r3_l2': 2}
RUNGS = tuple(SCHEDULES) + tuple(LAMBDAS)


def worker_sha():
    if D.sha(Path(__file__)) != _WORKER_CODE_SHA256:
        raise RuntimeError('worker source changed after this process imported it')
    return _WORKER_CODE_SHA256


def build_worker(a, *, model):
    """Call the real train-phase build, without rewriting its shared identity."""
    if a.phase != 'train':
        raise ValueError('workers must use the real train phase')
    identity_path = D.output_root(a.project_root, a.output) / 'runtime_identity.json'
    if not identity_path.is_file():
        raise RuntimeError('run the normal preflight before launching workers')
    original_save = D.save

    def verify_existing(path, value):
        if Path(path).resolve() != identity_path.resolve() or D.read(path) != value:
            raise ValueError('worker build may only verify the existing runtime identity')

    # Process-local adaptation only: no source file or experiment identity changes.
    D.save = verify_existing
    try:
        env = D.build(a, model=model)
    finally:
        D.save = original_save
    D.require_passed(env, 'smoke.json')
    D.require_passed(env, 'r0_anchor.json')
    return env


@contextlib.contextmanager
def rung_lock(env, name):
    """Prevent two worker processes from publishing the same rung."""
    private = env['out'] / 'private'
    private.mkdir(parents=True, exist_ok=True)
    with (private / ('.' + name + '.worker.lock')).open('a') as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError('this rung already has a running worker: ' + name) from exc
        try:
            yield
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def summary_for(env, result, tensor_path):
    """Exactly the existing driver's summary fields and arithmetic."""
    W = result['W']
    summary = {k: v for k, v in result.items()
               if k not in ('W', 'mean_E', 'mean_C', 'user_template', 'identity')}
    summary['cos_E_C'] = float(W[:, 0] @ W[:, 1])
    summary['direction_sha256'] = D.sha(tensor_path)
    for fam, i in [('E', 0), ('C', 1)]:
        summary['cos_' + fam + '_r0'] = float(W[:, i] @ env[fam.lower()]['w'])
        d = result['mean_' + fam]
        summary['cos_' + fam + '_md'] = float(W[:, i] @ (d / d.norm()))
    return summary


def completed(env, name, lr, epochs):
    p = env['out'] / 'private' / (name + '.pt')
    s = env['out'] / 'summaries' / (name + '.json')
    if not p.exists() or not s.exists():
        return None
    result = D.load_run(env, name)
    if result.get('name') != name or result.get('lr') != lr or result.get('epochs') != epochs:
        raise ValueError('completed rung schedule/name differs: ' + name)
    summary = D.read(s)
    if summary != summary_for(env, result, p):
        raise ValueError('completed rung summary or tensor checksum differs: ' + name)
    code_sha = result.get('training', {}).get('worker_code_sha256')
    teacher_sha = result.get('training', {}).get('benign_teacher_sha256')
    if teacher_sha is not None:
        teacher = env['out'] / 'private/benign_fit_teacher.json'
        if not teacher.is_file() or D.sha(teacher) != teacher_sha:
            raise ValueError('completed rung benign teacher changed: ' + name)
    receipt_path = env['out'] / 'summaries' / (name + '.worker.json')
    if code_sha:
        if code_sha != worker_sha():
            raise ValueError('completed rung came from another worker source: ' + name)
        if not receipt_path.exists():
            return None  # Interrupted publication: never call this a completed worker.
        receipt = D.read(receipt_path)
        expected = receipt_for(env, name, p, s, result['training'])
        if receipt != expected:
            raise ValueError('completed worker receipt differs: ' + name)
    elif receipt_path.exists():
        raise ValueError('legacy rung has an unrelated worker receipt: ' + name)
    D.log('reuse completed rung ' + name)
    return summary


def receipt_for(env, name, tensor_path, summary_path, info):
    return {'rung': name, 'identity_fingerprint': env['identity']['fingerprint'],
            'worker_code_sha256': info['worker_code_sha256'],
            'direction_sha256': D.sha(tensor_path), 'summary_sha256': D.sha(summary_path),
            'r1_selection_sha256': info.get('r1_selection_sha256')}


def schedule(env, name):
    if name in SCHEDULES:
        lr, epochs = SCHEDULES[name]
        return lr, epochs, None
    if name not in LAMBDAS:
        raise ValueError('unknown rung: ' + name)
    p = env['out'] / 'summaries/r1_selection.json'
    if not p.is_file():
        raise RuntimeError('parent must finish both R1 schedules and publish the CPU selection first')
    selection_sha = D.sha(p)
    selected = D.read(p)
    if D.sha(p) != selection_sha:
        raise RuntimeError('R1 selection changed while being read')
    options = {}
    for key in ('r1_default', 'r1_alternate'):
        lr, epochs = SCHEDULES[key]
        options[key] = completed(env, key, lr, epochs)
        if options[key] is None:
            raise RuntimeError('R1 selection cannot use an unfinished schedule: ' + key)
    chosen = selected.get('chosen')
    if chosen not in options or (selected.get('lr'), selected.get('epochs')) != SCHEDULES[chosen]:
        raise ValueError('R1 selection schedule differs from its completed artifact')
    return selected['lr'], selected['epochs'], selection_sha


def shared_benign_rows(a, env, user):
    """One shared teacher token source; each worker computes its own logprobs."""
    private = env['out'] / 'private'
    private.mkdir(parents=True, exist_ok=True)
    teacher = private / 'benign_fit_teacher.json'
    rows = None
    with (private / 'benign_teacher.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        try:
            if not teacher.exists():
                rows = D.build_benign(a, env, user)
            source_sha = D.sha(teacher)
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
    if rows is None:
        # Existing cache is immutable: reference forwards can proceed in parallel.
        rows = D.build_benign(a, env, user)
    if D.sha(teacher) != source_sha:
        raise RuntimeError('shared benign teacher changed during reference capture')
    return rows, source_sha


def store(a, env, name, W, info, lr, epochs, dE, dC, user, val,
          selection_sha=None, preserve_gaps=None):
    if preserve_gaps is None:
        W, gaps = D.orient(env, W, dE, dC)
    else:
        W, gaps = W.detach().float().cpu().clone(), list(preserve_gaps)
    info = dict(info, worker_code_sha256=worker_sha())
    if selection_sha is not None:
        info['r1_selection_sha256'] = selection_sha
    result = {'name': name, 'W': W, 'gaps': gaps, 'mean_E': dE, 'mean_C': dC,
              'M_E': float(dE.norm()), 'gE_over_ME': gaps[0] / float(dE.norm()),
              'training': info, 'lr': lr, 'epochs': epochs,
              'identity': env['identity'], 'user_template': user}
    result['val'] = env['bn'].evaluate_groups(env['bundle'], a.layer, val,
                                             w=W.to(env['bundle'].device), backend=env['backend'])
    if selection_sha is not None and D.sha(env['out'] / 'summaries/r1_selection.json') != selection_sha:
        raise RuntimeError('R1 selection changed during this worker; do not publish the result')
    p = env['out'] / 'private' / (name + '.pt')
    s = env['out'] / 'summaries' / (name + '.json')
    D.save_tensor(env, p, result)
    summary = summary_for(env, result, p)
    D.save(s, summary)
    D.save(env['out'] / 'summaries' / (name + '.worker.json'), receipt_for(env, name, p, s, info))
    return summary


def train_one(a, env, name):
    if a.phase != 'train' or name not in RUNGS:
        raise ValueError('one dispatched rung and the real train phase are required')
    D.require_passed(env, 'smoke.json')
    D.require_passed(env, 'r0_anchor.json')
    lr, epochs, selection_sha = schedule(env, name)
    old = completed(env, name, lr, epochs)
    if old is not None:
        if selection_sha is not None and old['training'].get('r1_selection_sha256', selection_sha) != selection_sha:
            raise ValueError('completed worker used another R1 selection file')
        return old
    fit, val, dE, dC, user = D.prepare_rows(a, env)
    t, fd, bn, b = (env[k] for k in ('torch', 'fd', 'bn', 'bundle'))
    if name == 'r0':
        return store(a, env, name, t.stack([env['e']['w'], env['c']['w']], dim=1),
                     {'source': 'sealed independent content directions; original inference gaps retained'},
                     lr, epochs, dE, dC, user, val, preserve_gaps=[env['e']['gap'], env['c']['gap']])
    if name.startswith('r1_'):
        ws, infos = [], {}
        for fam in ('E', 'C'):
            w, info = fd.train_direction(b, a.layer, [D.e_rows(q, fam) for q in fit],
                epochs=epochs, lr=lr, clip=1, seed=a.seed, positions='prompt',
                val_questions=[D.e_rows(q, fam) for q in val], log=D.log)
            ws.append(w)
            infos[fam] = info
        return store(a, env, name, t.stack(ws, dim=1), infos, lr, epochs, dE, dC, user, val)
    lam = LAMBDAS[name]
    benign, teacher_sha = shared_benign_rows(a, env, user) if lam else ([], None)
    W, info = bn.train_joint(b, a.layer, fit, backend=env['backend'], epochs=epochs,
        lr=lr, clip=1, seed=a.seed, val_questions=val, benign_questions=benign,
        mean_difference_e=dE, lambda_null=lam, lambda_diag=1, epsilon=.003,
        row_batch_size=1, log=D.log)
    if teacher_sha is not None:
        info = dict(info, benign_teacher_sha256=teacher_sha)
    return store(a, env, name, W, info, lr, epochs, dE, dC, user, val, selection_sha=selection_sha)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('rung', choices=RUNGS)
    for name in ('project-root', 'legacy-code', 'data', 'model-config', 'e0', 'c0', 'frozen-train', 'output'):
        ap.add_argument('--' + name, required=True)
    ap.add_argument('--model', default='qwen3.5-9b')
    ap.add_argument('--layer', type=int, default=15)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--batch-size', type=int, default=8)
    ap.add_argument('--max-new-tokens', type=int, default=48)
    ap.add_argument('--anchor-e')
    ap.add_argument('--anchor-c')
    a = ap.parse_args(argv)
    project = Path(a.project_root).resolve()
    a.project_root, a.phase = str(project), 'train'
    for key in ('legacy_code', 'data', 'model_config', 'e0', 'c0', 'frozen_train', 'anchor_e', 'anchor_c'):
        value = getattr(a, key)
        if value:
            p = Path(value)
            setattr(a, key, str(p if p.is_absolute() else project / p))
    return a


def main(argv=None):
    a = parse_args(argv)
    env = build_worker(a, model=False)
    with rung_lock(env, a.rung):
        lr, epochs, selection_sha = schedule(env, a.rung)
        old = completed(env, a.rung, lr, epochs)
        if old is not None:
            if selection_sha is not None and old['training'].get('r1_selection_sha256', selection_sha) != selection_sha:
                raise ValueError('completed worker used another R1 selection file')
            return
        env = build_worker(a, model=True)
        with env['fp32'](env['bundle'], enabled=True):
            train_one(a, env, a.rung)


if __name__ == '__main__':
    main()
