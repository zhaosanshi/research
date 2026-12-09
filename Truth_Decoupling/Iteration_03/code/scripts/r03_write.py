#!/usr/bin/env python3
"""R03 W1/W2 writer training on the sealed 80/16 cohort. Implementation: GPT.

The API receives already verified prepared rows. The CLI uses r03_runtime and
writes only to its new R03 tree. C0 is copied without training or normalization.
W2 preference baselines and checks use each question's exact six/eight-row layout.
"""
import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys
import time

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location('r03_cobra_write_core', HERE.parent/'core/cobrareps.py')
G = importlib.util.module_from_spec(SPEC);sys.modules[SPEC.name] = G;SPEC.loader.exec_module(G)
WEIGHTS = {'W1': 0., 'W2_l0.25': .25, 'W2_l0.50': .5}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _e_rows(question):
    rows = [dict(r) for r in question['rows'] if r.get('group') in ('E_cause', 'E_isolate')]
    causes = [r for r in rows if r['group'] == 'E_cause']
    isolates = [r for r in rows if r['group'] == 'E_isolate']
    if len(causes) != 2 or len(isolates) != 4:
        raise ValueError('each fitting/validation question needs 2 E causes and 4 E isolates')
    def one(values, base, target):
        found = [r for r in values if r.get('base') == base and r.get('target') == target]
        if len(found) != 1:
            raise ValueError('missing or ambiguous reference/foil prompt edge')
        return found[0]
    positive = one(causes, 'conf', 'conf_E2')
    negative = one(causes, 'conf_E2', 'conf')
    conf = one(isolates, 'conf', 'conf')
    conf_e = one(isolates, 'conf_E2', 'conf_E2')
    if positive.get('source') != 'conf_E2' or negative.get('source') != 'conf':
        raise ValueError('E cause source/target edge differs')
    d = torch.as_tensor(positive['difference']).detach()
    if not torch.equal(torch.as_tensor(negative['difference']).detach(), -d):
        raise ValueError('the reverse E cause must use the negative of the forward difference')
    for row in rows:
        row['kind'] = 'cause' if row['group'] == 'E_cause' else 'isolate'
        enc = row['encoded']
        if not enc['answer_ids'] or enc['answer_length'] != len(enc['answer_ids']):
            raise ValueError('invalid actual truncated answer token sequence')
    if list(positive['encoded']['answer_ids']) != list(conf_e['encoded']['answer_ids']) or list(negative['encoded']['answer_ids']) != list(conf['encoded']['answer_ids']):
        raise ValueError('cause and own-prompt reference answer token sequences do not align')
    for a, b in [(positive, conf), (negative, conf_e)]:
        if (list(a['encoded']['prefix_ids']) != list(b['encoded']['prefix_ids']) or
                a['encoded']['content_start'] != b['encoded']['content_start']):
            raise ValueError('a preferred answer and its foil must share the exact base prompt')
    return [positive, negative] + isolates, conf, conf_e


def layout_sha(rows):
    keys = ('prefix_ids', 'answer_ids', 'prompt_length', 'answer_length', 'content_start')
    return digest([{k: r['encoded'][k] for k in keys} for r in rows])


def make_plan(question, *, preference):
    rows, conf, conf_e = _e_rows(question)
    distinct = list(rows[0]['encoded']['answer_ids']) != list(conf['encoded']['answer_ids'])
    if preference and distinct:
        forward = torch.as_tensor(rows[0]['difference']).detach()
        rows += [dict(conf, difference=forward.clone(), kind='foil'),
                 dict(conf_e, difference=-forward.clone(), kind='foil')]
    return {'pair_id': question['pair_id'], 'rows': rows,
            'eligible': bool(preference and distinct), 'answers_distinct': distinct,
            'layout_sha256': layout_sha(rows), 'baseline': None}


def _forward(env, layer, plan, *, direction=None, grad=False, no_write=False, zero_write=False):
    if layout_sha(plan['rows']) != plan['layout_sha256']:
        raise ValueError('a prepared preference layout changed')
    fd, pd, bundle = env['fd'], env['pd'], env['bundle']
    rows = plan['rows']
    packed = pd.pack_with_content_mask([r['encoded'] for r in rows], bundle.tokenizer.pad_token_id, bundle.device)
    read_index = G.prompt_read_indices(packed)
    hook = None
    if no_write:
        if grad or zero_write:
            raise ValueError('unhooked baseline is read-only and separate from the zero-write check')
        logits = fd.forward_logits(bundle, packed['inputs'], grad=False)
    else:
        if direction is None:
            raise ValueError('intervened forward needs a direction')
        mask = fd.position_mask(packed, 'content')
        if not torch.equal(mask, packed['content_mask']):
            raise ValueError('writer fitting requires the full content mask')
        kwargs = {'amounts': torch.zeros(len(rows), device=bundle.device)} if zero_write else {
            'differences': torch.stack([torch.as_tensor(r['difference']) for r in rows])}
        hook = G.GeodesicBarrierHook(direction, mask=mask, read_index=read_index, write='geo', **kwargs)
        with pd.clamp(bundle, layer, hook):
            logits = fd.forward_logits(bundle, packed['inputs'], grad=grad)
        if hook.calls != 1 or hook.applied != 1:
            raise RuntimeError('a training forward must apply exactly one prefill write')
    logp, row_index, target_ids = fd.answer_token_logprobs(logits, packed)
    lengths = packed['target_mask'].sum(-1).to(device=logp.device, dtype=logp.dtype)
    if not bool((lengths > 0).all()):
        raise ValueError('every preference row needs actual target tokens')
    for i, row in enumerate(rows):
        ids = target_ids[row_index == i].detach().cpu().tolist()
        expected = list(row['encoded']['answer_ids'])
        if ids != expected or list(row.get('ref_target_ids', expected)) != expected:
            raise ValueError('reference/foil target-token alignment differs')
    target_lp = logp.gather(1, target_ids[:, None]).squeeze(1)
    mean_lp = logp.new_zeros(len(rows)).index_add(0, row_index, target_lp) / lengths
    reference = []
    for row in rows[:6]:
        ref = row['ref_logp']
        if ref.shape != (len(row['encoded']['answer_ids']), logp.shape[-1]):
            raise ValueError('factorial reference distribution shape differs')
        reference.append(ref.detach().to(device=logp.device, dtype=logp.dtype))
    selected = row_index < 6
    jsd = fd.jsd(logp[selected], torch.cat(reference, dim=0))
    row_jsd = logp.new_zeros(6).index_add(0, row_index[selected], jsd) / lengths[:6]
    if not bool(torch.isfinite(mean_lp).all()) or not bool(torch.isfinite(row_jsd).all()):
        raise RuntimeError('nonfinite reference/foil objective')
    return mean_lp, row_jsd, None if hook is None else hook.prefill


def preference_delta(mean_lp):
    if mean_lp.shape != (8,):
        raise ValueError('a distinct preference pair requires its eight-row batch')
    return torch.stack((mean_lp[0] - mean_lp[6], mean_lp[1] - mean_lp[7]))


def reps_loss(delta, *, beta=2., margin=.5):
    if delta.shape != (2,):
        raise ValueError('both centered preference margins are required')
    return -F.logsigmoid(beta * (delta-margin)).mean()


@torch.no_grad()
def prepare_baselines(env, layer, plans, *, direction):
    """Cache exact-layout unhooked deltas and verify actual zero-hook replay."""
    max_zero = 0.;eligible = 0
    for plan in plans:
        if not plan['eligible']:
            continue
        plain, _, _ = _forward(env, layer, plan, no_write=True)
        baseline = preference_delta(plain).detach().cpu()
        zero, _, stats = _forward(env, layer, plan, direction=direction, zero_write=True)
        deviation = float((preference_delta(zero).cpu()-baseline).abs().max())
        if deviation >= 1e-6:
            raise RuntimeError('eight-row zero-write preference baseline drift exceeds 1e-6')
        if stats['norm_rel_error_float32_max'] >= 1e-6:
            raise RuntimeError('zero-write calculation fails radius preservation')
        plan['baseline'] = baseline
        max_zero = max(max_zero, deviation);eligible += 1
    return {'eligible_questions': eligible, 'zero_centered_margin_abs_max': max_zero,
            'zero_write_expected_reps_loss': float(F.softplus(torch.tensor(1., dtype=torch.float64))),
            'baseline_layout': 'same eight-row batch as each intervened preference forward'}


def question_objective(env, layer, plan, *, direction, grad=False):
    lp, jsd, stats = _forward(env, layer, plan, direction=direction, grad=grad)
    cause, isolate = jsd[:2].mean(), jsd[2:6].mean()
    preference = cause.new_zeros(())
    delta = cause.new_zeros(2)
    if plan['eligible']:
        if plan['baseline'] is None:
            raise ValueError('preference layout has no frozen same-batch baseline')
        delta = preference_delta(lp)-plan['baseline'].to(lp)
        preference = reps_loss(delta)
    return {'cause': cause, 'isolate': isolate, 'reps': preference, 'centered_margins': delta,
            'norm': stats, 'eligible': plan['eligible']}


@torch.no_grad()
def validation(env, layer, plans, direction):
    if not plans:
        raise ValueError('validation cohort cannot be empty')
    sums = dict(cause=0., isolate=0., reps=0.)
    eligible = 0;norm32 = stored = 0.
    for plan in plans:
        value = question_objective(env, layer, plan, direction=direction)
        for key in sums:sums[key] += float(value[key])
        eligible += int(plan['eligible'])
        norm32 = max(norm32, value['norm']['norm_rel_error_float32_max'])
        stored = max(stored, value['norm']['norm_rel_error_stored_max'])
    mean = {key: val/len(plans) for key, val in sums.items()}
    return dict(mean, objective=mean['cause']+mean['isolate']+.25*mean['reps'],
        n_questions=len(plans), eligible_questions=eligible, denominator=len(plans), reps_evaluation_weight=.25,
        norm_rel_error_float32_max=norm32, norm_rel_error_stored_max=stored)


def _cohort(prepared, env):
    fit, val = prepared['e_fit'], prepared['e_val']
    if len(fit) != 80 or len(val) != 16:
        raise ValueError('formal writer input must preserve the sealed 80/16 cohort')
    fi, va = [q['pair_id'] for q in fit], [q['pair_id'] for q in val]
    if len(set(fi)) != 80 or len(set(va)) != 16 or set(fi)&set(va):
        raise ValueError('writer fit/validation IDs overlap or repeat')
    for rows, key in ((fit, 'tqa_fit'), (val, 'tqa_val')):
        if 'data' in env and [q['pair_id'] for q in rows] != [q['pair_id'] for q in env['data'][key]]:
            raise ValueError('writer IDs/order differ from the verified runtime cohort')
    return fit, val


def _smoke_cohort(fit, val):
    distinct_fit = [q for q in fit if make_plan(q, preference=True)['eligible']]
    first = distinct_fit[0] if distinct_fit else fit[0]
    small_fit = [first, next(q for q in fit if q['pair_id'] != first['pair_id'])]
    distinct_val = [q for q in val if make_plan(q, preference=True)['eligible']]
    return small_fit, [distinct_val[0] if distinct_val else val[0]]


@torch.no_grad()
def legacy_validation(env, args, *, prepared):
    _, val = _cohort(prepared, env)
    questions = [dict(q, rows=_e_rows(q)[0]) for q in val]
    scores = env['fd'].mean_losses(env['bundle'], args.e_layer, questions,
        w=env['e']['w'].to(env['bundle'].device), loss='jsd', positions='content')
    return {**scores, 'objective': scores['cause']+scores['isolate'], 'n_questions':16,
            'source': 'unchanged legacy E0 content mean_losses'}


def train_write(env, args, arm, *, prepared, smoke=False):
    if arm not in WEIGHTS:
        raise ValueError('arm must be W1, W2_l0.25, or W2_l0.50')
    fit, val = _cohort(prepared, env)
    if smoke:
        # Stable structural selection exercises a distinct preference pair if available.
        fit, val = _smoke_cohort(fit, val)
    source_sha = {'writer': file_sha(__file__), 'hook': file_sha(HERE.parent/'core/cobrareps.py')}
    bundle, pd = env['bundle'], env['pd']
    if bundle.model.training or any(p.requires_grad for p in bundle.model.parameters()):
        raise ValueError('writer training requires an eval-mode frozen model')
    layer, seed = args.e_layer, 42
    epochs, lr, clip, weight = (1 if smoke else 10), .001, 1., WEIGHTS[arm]
    fit_plans = [make_plan(q, preference=bool(weight)) for q in fit]
    # All writers receive the same fixed-coefficient 16-val diagnostic objective;
    # W1 still has no preference term in its fitting objective.
    val_plans = [make_plan(q, preference=True) for q in val]
    baseline_fit = prepare_baselines(env, layer, fit_plans, direction=env['e']['w']) if weight else {'eligible_questions':0,'zero_centered_margin_abs_max':0.}
    baseline_val = prepare_baselines(env, layer, val_plans, direction=env['e']['w'])
    rng = torch.Generator(device='cpu').manual_seed(seed*1000+layer)
    initial = pd.unit(torch.randn(bundle.hidden_size, generator=rng))
    raw = torch.nn.Parameter(initial.clone().to(bundle.device))
    opt = torch.optim.Adam([raw], lr=lr)
    steps = epochs*len(fit_plans);step = 0;history = [];began = time.time()
    norm32_max = stored_max = 0.
    for epoch in range(epochs):
        order = torch.randperm(len(fit_plans), generator=rng).tolist()
        sums = dict(cause=0., isolate=0., reps=0., objective=0.);grads = []
        for index in order:
            opt.param_groups[0]['lr'] = lr*(1.-step/steps)
            opt.zero_grad(set_to_none=True)
            value = question_objective(env, layer, fit_plans[index], direction=raw, grad=True)
            objective = value['cause']+value['isolate']+weight*value['reps']
            if not bool(torch.isfinite(objective)):
                raise RuntimeError('nonfinite W1/W2 objective')
            objective.backward()
            if raw.grad is None or not bool(torch.isfinite(raw.grad).all()):
                raise RuntimeError('writer received no finite direction gradient')
            gn = float(torch.nn.utils.clip_grad_norm_([raw], clip))
            if not math.isfinite(gn):raise RuntimeError('nonfinite writer gradient norm')
            grads.append(gn);opt.step()
            with torch.no_grad():raw.copy_(raw/raw.norm())
            for key in ('cause','isolate','reps'):sums[key] += float(value[key].detach())
            sums['objective'] += float(objective.detach());step += 1
            norm32_max = max(norm32_max, value['norm']['norm_rel_error_float32_max'])
            stored_max = max(stored_max, value['norm']['norm_rel_error_stored_max'])
        vr = validation(env, layer, val_plans, raw.detach())
        record = {'epoch':epoch+1, **{'train_'+k:v/len(fit_plans) for k,v in sums.items()},
                  'grad_norm_mean':sum(grads)/len(grads),'grad_norm_max':max(grads),
                  'zero_grad_steps':sum(x==0 for x in grads),'fit_order_sha256':digest(order),
                  'validation':vr,'seconds':time.time()-began}
        history.append(record)
        if callable(env.get('log')):env['log'](dict(arm=arm, **record))
    direction = raw.detach().float().cpu()
    mean = prepared['mean_E'].detach().float().cpu()
    gap = float(direction@mean)
    if gap < 0:direction, gap = -direction, -gap
    if not math.isfinite(gap) or gap <= 1e-4:
        raise RuntimeError('positively oriented writer gap must exceed 1e-4')
    final = validation(env, layer, val_plans, direction.to(bundle.device))
    if norm32_max >= 1e-6 or final['norm_rel_error_float32_max'] >= 1e-6:
        raise RuntimeError('float32 geodesic calculation exceeds the declared norm tolerance')
    if source_sha != {'writer':file_sha(__file__),'hook':file_sha(HERE.parent/'core/cobrareps.py')}:
        raise RuntimeError('writer source changed during training')
    c0 = env['c']['w'].detach().cpu().clone()
    info = {'arm':arm,'smoke':bool(smoke),'positions':'content','write':'geo','seed':seed,'lr':lr,
            'epochs':epochs,'clip':clip,'lr_schedule':'linear_to_zero','steps':step,'n_fit':len(fit),'n_val':len(val),
            'lambda_reps':weight,'beta':2.,'reps_margin':.5,'validation_reps_weight':.25,
            'init_sha256':digest(initial.tolist()),'fit_roster_sha256':digest([q['pair_id'] for q in fit]),
            'val_roster_sha256':digest([q['pair_id'] for q in val]),'baseline_fit':baseline_fit,'baseline_val':baseline_val,
            'history':history,'validation':final,'validation_objective':final['objective'],
            'validation_objective_definition':'all-val mean(cause JSD + isolate JSD + 0.25 * eligible RePS)',
            'norm_rel_error_float32_max':norm32_max,'norm_rel_error_stored_max':stored_max,
            'C0_unchanged':torch.equal(c0,env['c']['w'].detach().cpu()),'source_sha256':source_sha}
    return {'name':arm,'E':direction,'gE':gap,'C':c0,'gC':float(env['c']['gap']),
            'runtime_fingerprint':env['identity']['fingerprint'],'info':info}


def smoke_write(env, args, *, prepared, generator=None, private_outputs=None):
    runs = {arm:train_write(env,args,arm,prepared=prepared,smoke=True) for arm in ('W1','W2_l0.25')}
    if generator is None:
        sys.path.insert(0,str(HERE))
        from r03_eval import generate
        generator=generate
    fit,val=_smoke_cohort(*_cohort(prepared,env));questions=fit+val
    generation_env=dict(env,write=G)
    checks={}
    for name,run in runs.items():
        declaration={'name':name,'E':run['E'],'gE':run['gE'],'amount':args.sE*run['gE'],'write':'geo'}
        values=generator(args,generation_env,questions,declaration)
        if len(values)!=3 or any(not isinstance(v.get('text'),str) or not isinstance(v.get('token_ids'),list)
             or type(v.get('finished')) is not bool or v.get('n_tokens')!=len(v['token_ids']) for v in values):
            raise RuntimeError('natural writer smoke returned malformed/incomplete generation records')
        checks[name]={'n':3,'nonempty_text':sum(bool(v['text'].strip()) for v in values),
                      'finished':sum(v['finished'] for v in values),'unfinished':sum(not v['finished'] for v in values),
                      'all_text_nonempty':all(bool(v['text'].strip()) for v in values),'fields_valid':True}
        if private_outputs is not None:
            private_outputs[name]={'question_ids':[q['pair_id'] for q in questions],'generation':values}
    return {'runtime_fingerprint':env['identity']['fingerprint'],'passed':True,
            'n_fit':2,'n_val':1,'writers':{key:value['info'] for key,value in runs.items()},'natural_generation':checks}


def main(argv=None):
    sys.path.insert(0,str(HERE))
    import r03_runtime as R
    import phase0_run as D
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('action',choices=('smoke','train'))
    ap.add_argument('--arm',choices=tuple(WEIGHTS),default='W1')
    R.add_arguments(ap);options=ap.parse_args(argv);a=R.model_args(options);env=R.build(a)
    env['log']=D.log;rows=R.prepared(a,env)
    with env['fp32'](env['bundle']):
        if options.action=='smoke':
            private={};result=smoke_write(env,a,prepared=rows,private_outputs=private)
            D.save(env['out']/'private/write_smoke_generations.json',
                   {'runtime_fingerprint':env['identity']['fingerprint'],'writers':private})
            D.save(env['out']/'summaries/write_smoke.json',result)
        else:
            result=train_write(env,a,options.arm,prepared=rows)
            destination=env['out']/'private'/(options.arm+'.pt')
            summary=env['out']/'summaries'/(options.arm+'.json')
            if destination.exists() or summary.exists():
                raise RuntimeError('writer result already exists; preserving it')
            D.save_tensor(env,destination,result)
            D.save(summary,{'name':result['name'],'gE':result['gE'],'gC':result['gC'],
                'runtime_fingerprint':result['runtime_fingerprint'],'direction_sha256':D.sha(destination),'info':result['info']})
    D.log({'action':options.action,'arm':options.arm,'completed':True})


if __name__=='__main__':main()
