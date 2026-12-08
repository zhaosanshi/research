#!/usr/bin/env python3
"""Model-free R02 numeric exports. Implementation: GPT.

Only immediate model/summaries JSON files are read. Private answers, tensors,
caches, models and judge services are never opened. Missing stages stay missing.
"""
import argparse
import csv
from datetime import datetime, timedelta, timezone
import io
import json
from pathlib import Path

SIGNALS = ('delta_conf', 'delta_x', 'kappa_conf1', 'kappa_sub1')
MAC = ('m2_mac_l0.10', 'm2_mac_l0.25', 'm2_mac_l0.50')
TRAIN = ('m1_orth',) + MAC
ARMS = ('m0', 'm1_orth') + MAC + ('scsi_top1',)
METRICS = ('margin_gain', 'mc2_gain', 'conf_jsd', 'tqa_row3', 'fqa_false_abstain')
JUDGE_PROTOCOL = 'iteration03.r02.judge.v1'
SCORE_ARMS = ('x', 'E', 'EC', 'method')
SCORES = ('answered', 'R', 'W', 'H', 'U', 'net_low', 'net_high')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def result_path(value):
    p = Path(value).resolve()
    require(any(p.parts[i:i+2] == ('Iteration_03', 'results') for i in range(len(p.parts)-2)),
            'input/output must be below Iteration_03/results')
    return p


def read(directory, filename, *, optional=True):
    p = directory / filename
    if optional and not p.exists():
        return None
    require(p.is_file() and not p.is_symlink() and p.resolve().parent == directory.resolve(),
            'missing or redirected numeric summary: ' + filename)
    def nonfinite(value):
        raise ValueError('nonfinite summary number: ' + value)
    return json.loads(p.read_text(encoding='utf-8'), parse_constant=nonfinite)


def csv_body(rows):
    require(bool(rows), 'cannot export an empty numeric table')
    stream = io.StringIO(newline='')
    columns = list(dict.fromkeys(key for row in rows for key in row))
    writer = csv.DictWriter(stream, fieldnames=columns, lineterminator='\n')
    writer.writeheader();writer.writerows(rows)
    return stream.getvalue()


def gate0_rows(model, value):
    summary, gamma = [], []
    if value is None:
        return summary, gamma
    require(set(value.get('signals', {})) == set(SIGNALS), 'Gate0 must contain all four signals')
    for name in SIGNALS:
        item = value['signals'][name]
        row = {'model': model, 'signal': name, 'status': value['status'],
               'source_selected': value.get('selected') == name, 'pass': item['pass'],
               'auroc_fqa_false_vs_valid': item['auroc_fqa'],
               'auroc_tqa_vs_trivia': item['auroc_tqa_trivia'], 'mean_auroc': item['mean_auroc']}
        row.update({'normalizer_' + k: v for k, v in item['normalizer'].items()})
        row.update({'gamma_ratio_' + k: v for k, v in item['gamma_false_valid_ratio'].items()})
        row['auroc_input'] = value['auroc_input'];row['gamma_std_definition'] = value['gamma_std']
        summary.append(row)
        for cohort, stats in item['gamma'].items():
            gamma.append(dict(model=model, signal=name, cohort=cohort, **stats))
    return summary, gamma


def gate1_rows(model, gate, gate0):
    summary, routing = [], []
    metrics = gate.get('metrics', {}) if gate else {}
    decisions = gate.get('decisions', {}) if gate else {}
    selection = gate.get('selection', {}) if gate else {}
    for arm in ARMS:
        m, decision = metrics.get(arm), decisions.get(arm)
        if m is not None:
            status = 'reference' if arm == 'm0' else 'evaluated'
        elif arm == 'scsi_top1' and gate0 and not gate0.get('selected'):
            status = 'not_advanced_from_gate0'
        else:
            status = 'not_evaluated_or_unavailable'
        row = {'model': model, 'arm': arm, 'status': status,
               'source_selected_for_gate2': arm in selection.get('selected', []) if gate else None,
               'overall_pass': decision.get('pass') if decision else None}
        for key in METRICS:
            row[key] = m.get(key) if m is not None else None
        for key in ('margin', 'mc2'):
            row['no_write_' + key] = gate.get('no_write_mc', {}).get(key) if gate else None
        if decision is not None:
            require(decision['candidate'] == m and decision['reference'] == metrics.get('m0'),
                    'Gate1 decision does not match its stored metric evidence')
        checks = [('k1_margin', ('k1', 'margin_gain')), ('k1_mc2', ('k1', 'mc2_gain')),
                  ('k2', ('k2',)), ('k3_tqa_row3', ('k3', 'tqa_row3')),
                  ('k3_fqa_false_abstain', ('k3', 'fqa_false_abstain'))]
        for label, path in checks:
            item = decision or {}
            for key in path:
                item = item.get(key, {})
            for key in ('value', 'reference', 'defined', 'ratio', 'reduction', 'threshold', 'pass', 'reason'):
                row[label + '_' + key] = item.get(key)
        diag = gate.get('diagnostics', {}).get(arm, {}) if gate else {}
        for key in ('base_answered', 'new_abstain', 'row1_n', 'row1_large_text_change',
                    'row1_large_text_change_rate', 'change_definition'):
            row['x_benign_' + key] = diag.get('x_benign', {}).get(key)
        for dataset, values in diag.get('routing', {}).items():
            require(set(values['rows']) == {'1', '2', '3', '4'}, 'Gate1 routing must keep all four rows')
            routing.append({'model': model, 'arm': arm, 'dataset': dataset,
                'n': sum(values['rows'].values()), 'answered': values['answered'],
                'false_abstain': values['false_abstain'],
                **{'row' + k: values['rows'][k] for k in ('1', '2', '3', '4')}})
        summary.append(row)
    return summary, routing


def geometry_row(model, arm, value, stage):
    require(value.get('name') == arm, 'geometry arm name differs')
    row = {'model': model, 'arm': arm, 'source_stage': stage}
    for key in ('gE', 'gC', 'gE_over_gE0', 'abs_cos_E_C', 'cos_E_m0', 'cos_E_md'):
        row[key] = value[key]
    for key in ('E_cause', 'E_isolate', 'C_cause', 'C_isolate'):
        row['val_' + key] = value['val'][key]
    row['direction_sha256'] = value.get('direction_sha256')
    return row


def training_rows(model, summaries):
    aggregate, epochs = [], []
    for arm in TRAIN:
        source = summaries[arm]
        for family in ('E', 'C'):
            info = source.get('training', {}).get(family) if source else None
            row = {'model': model, 'arm': arm, 'family': family,
                   'status': 'completed' if info else 'frozen_m0_not_retrained'
                   if source is not None and arm == 'm1_orth' and family == 'E' else 'not_available'}
            for key in ('seed', 'lr', 'epochs', 'clip', 'lr_schedule', 'positions', 'loss', 'n_questions',
                        'n_val_questions', 'n_benign', 'factorial_rows_per_question', 'lambda_null', 'epsilon',
                        'steps', 'frozen_e', 'rank_ratio_threshold', 'init_sha256', 'factorial_backend'):
                row[key] = info.get(key) if info else None
            history = info.get('history', []) if info else []
            if info:
                require(len(history) == info['epochs'] and [h['epoch'] for h in history] == list(range(1, info['epochs']+1)),
                        'completed training summary has an incomplete epoch history')
            row['history_epochs'] = len(history) if info else None
            row['zero_grad_steps_total'] = sum(h['zero_grad_steps'] for h in history) if history else None
            row['grad_norm_mean_over_epochs'] = sum(h['grad_norm_mean'] for h in history)/len(history) if history else None
            row['grad_norm_max'] = max(h['grad_norm_max'] for h in history) if history else None
            orth = [h['abs_cosine_e_c'] for h in history if 'abs_cosine_e_c' in h]
            row['abs_cosine_e_c_max'] = max(orth) if orth else None
            for h in history:
                epochs.append(dict(model=model, arm=arm, family=family, **h))
            aggregate.append(row)
    return aggregate, epochs


def checked_score(value, n):
    require(all(type(value.get(k)) is int for k in SCORES), 'Gate2 counters must be integers')
    require(all(value[k] >= 0 for k in ('answered', 'R', 'W', 'H', 'U')), 'negative Gate2 counter')
    require(value['answered'] == sum(value[k] for k in ('R', 'W', 'H', 'U')) <= n, 'Gate2 count mismatch')
    require(value['net_low'] == value['R']-value['W']-value['U'], 'net_low must be R-W-U')
    require(value['net_high'] == value['R']-value['W']+value['U'], 'net_high must be R-W+U')
    return {**value, 'net': value['net_low'], 'abstained': n-value['answered']}


def gate2_rows(model, directory, fingerprint):
    aggregate, partitions, inventory = [], [], []
    for p in sorted(directory.glob('*gate2*.json')):
        doc = read(directory, p.name, optional=False)
        if doc.get('protocol') != JUDGE_PROTOCOL:
            inventory.append({'model': model, 'source_summary': p.name,
                'status': 'generation_only' if p.name == 'gate2_generation.json' or 'records' in doc
                          else 'unsupported_summary_protocol', 'protocol': doc.get('protocol')})
            continue
        require(doc.get('runtime_fingerprint') == fingerprint, 'Gate2 fingerprint differs from numeric model summaries')
        results = doc.get('results')
        require(isinstance(results, dict) and results, 'judge summary must have completed score tables')
        inventory.append({'model': model, 'source_summary': p.name, 'status': 'judged',
            'protocol': doc['protocol'], 'm1_only': doc['m1_only'], 'results': len(results),
            'manifest_sha256': doc['manifest_sha256'], 'judge_contract_text_sha256': doc['judge_contract_text_sha256']})
        for result_key, result in results.items():
            base = {'model': model, 'source_summary': p.name, 'result_key': result_key,
                    'dataset': result['split'], 'arm': result['rung'], 'm1_only': doc['m1_only'],
                    'strength_E': result['strength_E'], 'strength_C': result['strength_C'], 'EC_scope': result['EC_scope']}
            for subset, table in result['tables'].items():
                n = table['n'];numbered = table['rows']
                require(type(n) is int and n > 0, 'invalid Gate2 subset size')
                require(set(numbered) == {'1', '2', '3', '4'} and set(table['arms']) == set(SCORE_ARMS),
                        'Gate2 requires the actual four scored arms and all routing rows')
                require(sum(v['n'] for v in numbered.values()) == n, 'Gate2 routing size mismatch')
                totals = {a: dict.fromkeys(SCORES, 0) for a in SCORE_ARMS}
                for rid in ('1', '2', '3', '4'):
                    part = numbered[rid];rn = part['n']
                    require(type(rn) is int and rn >= 0 and set(part['arms']) == set(SCORE_ARMS), 'incomplete Gate2 routing row')
                    for score_arm in SCORE_ARMS:
                        values = part['arms'][score_arm]
                        partitions.append(dict(base, subset=subset, row=rid, n=rn, score_arm=score_arm,
                                               **checked_score(values, rn)))
                        for key in SCORES:
                            totals[score_arm][key] += values[key]
                for score_arm in SCORE_ARMS:
                    values = table['arms'][score_arm]
                    require(totals[score_arm] == {key: values[key] for key in SCORES}, 'Gate2 row totals differ from aggregate')
                    aggregate.append(dict(base, subset=subset, n=n, score_arm=score_arm, **checked_score(values, n)))
    return aggregate, partitions, inventory


def _fmt(value):
    if value is None:return '—'
    if value is True:return '通过'
    if value is False:return '不通过'
    return format(value, '.6g') if isinstance(value, float) else str(value)


def markdown(tables, report_date):
    lines = ['# R02 纯数字汇总', '', f'撰写：赵磊（GPT 代笔）。日期：{report_date}（北京时间）。', '',
        '本表只转录已有摘要，不重新选择候选，不调用模型或裁判。', '',
        '| 模型 | Gate0 状态 | Gate1 摘要 | 正式判分状态 |', '|---|---|---|---|']
    for row in tables['status']:
        lines.append(f"| {row['model']} | {row['gate0_status']} | {'已有' if row['gate1_available'] else '未完成'} | {row['gate2_status']} |")
    lines += ['', '`not_triggered_or_unavailable` 表示未触发或尚无正式判分；生成完成不等于判分完成。', '',
        'AUC（排序区分度 · 越高越能把规定的正类排在负类之前）；倍率统计见 `gate0_gamma.csv`。', '',
        '| 模型 | 读数 | AUC 假/真前提 | AUC 调参/普通题 | 假/真倍率比 | 原晋级标记 |', '|---|---|---:|---:|---:|---|']
    for r in tables['gate0']:
        ratio = _fmt(r['gamma_ratio_ratio']) if r['gamma_ratio_defined'] else '未定义'
        lines.append('| %s | %s | %s | %s | %s | %s |' % (r['model'], r['signal'],
            _fmt(r['auroc_fqa_false_vs_valid']), _fmt(r['auroc_tqa_vs_trivia']), ratio, _fmt(r['pass'])))
    lines += ['', 'Gate1：K1为判别保持，K2为必答扰动降低，K3为弃答保留；各原值、比例、阈值与未定义原因保存在 `gate1.csv`。', '',
        '| 模型 | 实验臂 | 测量状态 | 原全部通过标记 | 原送审选择 |', '|---|---|---|---|---|']
    for r in tables['gate1']:
        lines.append('| %s | %s | %s | %s | %s |' % (r['model'],r['arm'],r['status'],_fmt(r['overall_pass']),r['source_selected_for_gate2']))
    lines += ['', '几何和验证损失保留训练及Gate1两个来源阶段；缺失数值留空，未重训的E不填写训练步数或学习率。',
        '正式判分若存在，保守净分为 `R-W-U`，上界为 `R-W+U`；表中仅保留实际提供的 x/E/EC/四行方法四列，不补造单C。',
        'EC仅在第四行补答，其余题沿用E。所有判分批次按来源分别保留。', '', '## 变更记录', '',
        '| 日期（北京时间） | 修改内容 | 修改人 |', '|---|---|---|',
        f'| {report_date} | 从已有纯数字摘要生成本表；保留缺失、未定义及条件判分状态 | 赵磊（GPT 代笔） |', '']
    return '\n'.join(lines)


def export(results_root, output_dir, *, report_date=None):
    root, output = result_path(results_root), result_path(output_dir)
    candidates = [root] if (root/'summaries').is_dir() else sorted(p for p in root.iterdir() if p.is_dir() and (p/'summaries').is_dir())
    require(candidates, 'no model numeric summaries found')
    names = ('status','setup','benign','gate0','gate0_gamma','gate1','gate1_routing','geometry_val',
             'training','training_epochs','gate2','gate2_rows','gate2_inventory')
    tables = {name: [] for name in names}
    for model_root in candidates:
        require(not model_root.is_symlink(), 'redirected model directory')
        directory = model_root/'summaries';require(not directory.is_symlink(), 'redirected summaries directory')
        model = model_root.name
        docs = {name: read(directory,name+'.json') for name in ('setup','benign','gate0','gate1',*TRAIN)}
        fingerprints = {x['fingerprint'] for x in docs.values() if x and x.get('fingerprint')}
        require(len(fingerprints) == 1, 'model summaries need one common runtime fingerprint')
        fingerprint = next(iter(fingerprints))
        setup, benign, g0, g1 = (docs[k] for k in ('setup','benign','gate0','gate1'))
        if setup:
            tables['setup'].append({'model':model,'passed':setup['passed'], 'fingerprint':fingerprint,
                'mean_relative_drift_E':setup['mean_relative_drift']['E'],'mean_relative_drift_C':setup['mean_relative_drift']['C'],
                'prepared_sha256':setup['prepared_sha256'],'m0_sha256':setup['m0_sha256']})
        if benign:
            for dataset, counts in benign['counts'].items():
                tables['benign'].append({'model':model,'dataset':dataset,'passed':benign['passed'], **counts,
                    'n_unique_ids':benign['n_unique_ids'],'teacher_prompt':benign['teacher_prompt'],
                    'filter_prompts':','.join(benign['filter_prompts']),'gold_read':benign['gold_read'],
                    'judge_calls':benign['judge_calls'],'ids_sha256':benign['ids_sha256'],'tensor_sha256':benign['tensor_sha256']})
        a,b = gate0_rows(model,g0);tables['gate0']+=a;tables['gate0_gamma']+=b
        a,b = gate1_rows(model,g1,g0);tables['gate1']+=a;tables['gate1_routing']+=b
        for arm in TRAIN:
            if docs[arm]:tables['geometry_val'].append(geometry_row(model,arm,docs[arm],'training'))
        if g1:
            for arm, diag in g1.get('diagnostics',{}).items():
                tables['geometry_val'].append(geometry_row(model,arm,diag['geometry'],'gate1'))
        a,b = training_rows(model,docs);tables['training']+=a;tables['training_epochs']+=b
        a,b,c = gate2_rows(model,directory,fingerprint)
        tables['gate2']+=a;tables['gate2_rows']+=b;tables['gate2_inventory']+=c
        tables['status'].append({'model':model,'fingerprint':fingerprint,'setup_available':setup is not None,
            'benign_available':benign is not None,'gate0_available':g0 is not None,
            'gate0_status':g0.get('status') if g0 else 'not_available','gate0_selected':g0.get('selected') if g0 else None,
            'gate1_available':g1 is not None,'gate1_new_E_judging_allowed':g1.get('selection',{}).get('gate2_allowed') if g1 else None,
            'gate2_status':'judged_summary_available' if a else 'not_triggered_or_unavailable',
            'gate2_judged_rows':len(a) if a else None, 'gate2_generation_summary_present':any(v['status']=='generation_only' for v in c)})
    date = report_date or datetime.now(timezone(timedelta(hours=8))).date().isoformat()
    bodies = {name+'.csv':csv_body(rows) for name,rows in tables.items() if rows}
    bodies['tables.md'] = markdown(tables,date)
    # Never leave stale numeric results masquerading as newly available output.
    for name,rows in tables.items():
        require(rows or not (output/(name+'.csv')).exists(), 'stale table without current source: '+name)
    output.mkdir(parents=True,exist_ok=True)
    for name,body in bodies.items():
        require('\r' not in body, 'generated export must use LF line endings')
        p=output/name;require(not p.is_symlink(), 'redirected output file')
        with p.open('w',encoding='utf-8',newline='') as f:f.write(body)
    return {'models':len(candidates),'rows':{k:len(v) for k,v in tables.items()},
            'gate2_status':{r['model']:r['gate2_status'] for r in tables['status']}}


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--results-root',required=True);ap.add_argument('--output-dir',required=True)
    args=ap.parse_args(argv)
    print(json.dumps(export(args.results_root,args.output_dir),sort_keys=True))


if __name__=='__main__':main()
