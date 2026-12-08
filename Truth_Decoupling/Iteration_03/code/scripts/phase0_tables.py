#!/usr/bin/env python3
"""Export numeric Phase-0 summaries only; never read private answers or run a model."""
import argparse
import csv
import io
import json
from pathlib import Path

RUNGS = ('r0', 'r1_default', 'r1_alternate', 'r2', 'r3_l0.5', 'r3_l1', 'r3_l2')
GROUPS = ('E_cause', 'E_isolate', 'C_cause', 'C_isolate', 'diag')
ARMS = ('x', 'E', 'C', 'EC', 'method')
SCORES = ('answered', 'R', 'W', 'H', 'U', 'net_low', 'net_high')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def result_path(value):
    p = Path(value).resolve()
    require(any(p.parts[i:i+2] == ('Iteration_03', 'results') for i in range(len(p.parts)-2)),
            'runtime and output must be below Iteration_03/results')
    return p


def read_summary(directory, name):
    p = directory / name
    require(p.is_file() and not p.is_symlink(), 'numeric summary missing or linked elsewhere: ' + name)
    require(p.resolve().parent == directory.resolve(), 'summary must stay in its summaries directory')
    def bad_number(value):
        raise ValueError('nonfinite JSON number: ' + value)
    return json.loads(p.read_text(encoding='utf-8'), parse_constant=bad_number)


def geometry_rows(directory, selection):
    rows = []
    for name in RUNGS:
        r = read_summary(directory, name + '.json')
        require(r.get('name') == name, 'rung summary name differs: ' + name)
        require(len(r.get('gaps', [])) == 2, 'rung must have E/C gaps: ' + name)
        row = {'rung': name, 'selected_r1': name == selection['chosen'],
               'lr': r['lr'], 'epochs': r['epochs'], 'gap_E': r['gaps'][0], 'gap_C': r['gaps'][1]}
        for k in ('M_E', 'gE_over_ME', 'cos_E_C', 'cos_E_r0', 'cos_C_r0', 'cos_E_md', 'cos_C_md'):
            row[k] = r[k]
        for group in GROUPS:
            row['val_' + group] = r['val'][group]
        row['direction_sha256'] = r['direction_sha256']
        rows.append(row)
    return rows


def gate_rows(gate, selection):
    rows = []
    for name in RUNGS:
        r = gate.get('rungs', {}).get(name)
        decision = gate.get('gate_decisions', {}).get(name)
        row = {'rung': name, 'readout_status': 'evaluated' if r is not None else 'not_evaluated',
               'selected_r1': name == selection['chosen'],
               'source_selected_r3': name == gate.get('selected_r3'),
               'decision_status': 'candidate' if decision is not None else 'not_applicable',
               'gate1_pass': decision.get('pass') if decision else None}
        for k in ('mean_jsd', 'n_mc', 'M_E', 'gE_over_ME', 'base_answered', 'new_abstain',
                  'new_abstain_rate', 'large_text_change', 'large_text_change_rate'):
            row[k] = r.get(k) if r is not None else None
        for metric in ('margin', 'mc2'):
            row[metric + '_gain'] = r.get('mc', {}).get(metric + '_gain') if r is not None else None
            entry = decision.get('k1', {}).get(metric + '_gain', {}) if decision else {}
            for key in ('defined', 'pass', 'ratio', 'reason'):
                row['k1_' + metric + '_' + key] = entry.get(key)
        k2 = decision.get('k2', {}) if decision else {}
        row['k2_pass'] = k2.get('pass')
        for label, comparator in [('r0', 'r0'), ('selected_r1', selection['chosen']), ('r2', 'r2')]:
            row['k2_reduction_vs_' + label] = k2.get('reductions', {}).get(comparator)
        row['source_rule'] = decision.get('rule') if decision else None
        rows.append(row)
    return rows


def checked_score(value, n):
    require(all(type(value.get(k)) is int for k in SCORES), 'Gate2 count/score is missing or not an integer')
    require(all(value[k] >= 0 for k in ('answered', 'R', 'W', 'H', 'U')), 'negative Gate2 count')
    require(value['answered'] == sum(value[k] for k in ('R', 'W', 'H', 'U')) <= n,
            'Gate2 answered count does not match R/W/H/U or cohort size')
    require(value['net_low'] == value['R'] - value['W'] - value['U'], 'Gate2 net_low must equal R-W-U')
    require(value['net_high'] == value['R'] - value['W'] + value['U'], 'Gate2 net_high must equal R-W+U')
    return dict(value, net=value['net_low'], abstained=n-value['answered'])


def gate2_rows(directory, gate):
    aggregate, partitions, sources = [], [], []
    for p in sorted(directory.glob('*_gate2.json')):
        source = read_summary(directory, p.name)
        require(source.get('runtime_fingerprint') == gate.get('identity_fingerprint'), 'Gate2 runtime differs from Gate1')
        results = source.get('results')
        require(isinstance(results, dict) and results, 'Gate2 summary has no completed results')
        sources.append(p.name)
        for result_key, result in sorted(results.items()):
            base = {'source_summary': p.name, 'result_key': result_key,
                    'dataset': result['split'], 'rung': result['rung'],
                    'strength_E': result['strength_E'], 'strength_C': result['strength_C'],
                    'EC_scope': result['EC_scope']}
            for subset, table in result['tables'].items():
                n, numbered = table['n'], table['rows']
                require(type(n) is int and n > 0, 'Gate2 subset must have a positive observed size')
                require(set(table['arms']) == set(ARMS), 'Gate2 aggregate must contain all five arms')
                require(set(numbered) <= {'1', '2', '3', '4'}, 'unknown routing row')
                require(sum(v['n'] for v in numbered.values()) == n, 'routing rows do not cover the subset')
                totals = {arm: dict.fromkeys(SCORES, 0) for arm in ARMS}
                for row_id in ('1', '2', '3', '4'):
                    part = numbered.get(row_id)
                    rn = part['n'] if part else 0
                    require(type(rn) is int and rn >= 0, 'invalid routing-row size')
                    if part:
                        require(set(part['arms']) == set(ARMS), 'routing row lacks an arm')
                    for arm in ARMS:
                        # An absent partition in a completed table is observed empty.
                        # An absent Gate2 summary is never converted into such zeros.
                        score = part['arms'][arm] if part else dict.fromkeys(SCORES, 0)
                        checked = checked_score(score, rn)
                        partitions.append(dict(base, subset=subset, row=row_id,
                            status='observed' if rn else 'empty_partition', n=rn, arm=arm, **checked))
                        for k in SCORES:
                            totals[arm][k] += score[k]
                for arm in ARMS:
                    checked = checked_score(table['arms'][arm], n)
                    require(totals[arm] == {k: table['arms'][arm][k] for k in SCORES},
                            'routing-row score sum differs from aggregate')
                    aggregate.append(dict(base, subset=subset, n=n, arm=arm, **checked))
    return aggregate, partitions, sources


def csv_text(rows):
    require(bool(rows), 'cannot export an empty data table')
    out = io.StringIO(newline='')
    fields = list(dict.fromkeys(k for row in rows for k in row))
    writer = csv.DictWriter(out, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()


def display(value):
    if value is None:
        return '—'
    if value is True:
        return '通过'
    if value is False:
        return '不通过'
    return format(value, '.6g') if isinstance(value, float) else str(value)


def markdown(geometry, checks, gate, gate2_sources, aggregate, partitions):
    lines = ['本页只转录已有数字，不重新选候选，也不重新判分。', '',
             '| 训练臂 | E/C 余弦 | E 尺度 | 五组验证损失之和 |', '|---|---:|---:|---:|']
    for r in geometry:
        lines.append('| %s | %s | %s | %s |' % (r['rung'], display(r['cos_E_C']),
                     display(r['gap_E']), display(sum(r['val_' + g] for g in GROUPS))))
    lines += ['', '| 训练臂 | 普通题分布差异 JSD | K1 判别收益 | K2 扰动降低 | Gate1 |',
              '|---|---:|---|---|---|']
    for r in checks:
        if r['decision_status'] == 'not_applicable':
            k1 = k2 = passed = '不适用' if r['readout_status'] == 'evaluated' else '未测'
        else:
            undefined = any(r['k1_' + m + '_defined'] is False for m in ('margin', 'mc2'))
            k1 = '未定义' if undefined else display(all(r['k1_' + m + '_pass'] is True for m in ('margin', 'mc2')))
            k2, passed = display(r['k2_pass']), display(r['gate1_pass'])
        lines.append('| %s | %s | %s | %s | %s |' % (r['rung'], display(r['mean_jsd']), k1, k2, passed))
    lines += ['', '完整读数、未定义原因和原有通过标记见 `gate1.csv`；全部七臂见 `rung_geometry_val.csv`。',
              '原记录允许进入第二关：%s。' % display(gate['gate2_allowed']), '']
    if not gate2_sources:
        lines += ['Gate2：`not_executed`（没有已完成的判分摘要；未填写零分，也未生成 Gate2 数值表）。']
    else:
        lines += ['Gate2：已有 %d 份判分摘要，汇总 %d 行、四行分解 %d 行。' %
                  (len(gate2_sources), len(aggregate), len(partitions)),
                  '见 `gate2.csv` 与 `gate2_rows.csv`；保守净分 `net = R - W - U`，上界 `net_high = R - W + U`。',
                  '`EC` 仅在第四行补答，其余题沿用 E；不得把该列读成所有题同时写入 E+C。',
                  '不同判分批次全部保留，由 `source_summary` 区分，未挑选成绩较好的批次。']
    return '\n'.join(lines) + '\n'


def export(runtime_root, output_dir):
    runtime, output = result_path(runtime_root), result_path(output_dir)
    directory = runtime / 'summaries'
    require(directory.is_dir() and not directory.is_symlink(), 'numeric summaries directory missing or linked elsewhere')
    gate = read_summary(directory, 'gate1.json')
    selection = read_summary(directory, 'r1_selection.json')
    require(selection.get('chosen') in ('r1_default', 'r1_alternate'), 'R1 selection is missing')
    geometry, checks = geometry_rows(directory, selection), gate_rows(gate, selection)
    aggregate, partitions, sources = gate2_rows(directory, gate)
    bodies = {'rung_geometry_val.csv': csv_text(geometry), 'gate1.csv': csv_text(checks),
              'tables.md': markdown(geometry, checks, gate, sources, aggregate, partitions)}
    if sources:
        bodies.update({'gate2.csv': csv_text(aggregate), 'gate2_rows.csv': csv_text(partitions)})
    else:
        require(not any((output / name).exists() for name in ('gate2.csv', 'gate2_rows.csv')),
                'old Gate2 tables exist but no current Gate2 summary; use a fresh output directory')
    output.mkdir(parents=True, exist_ok=True)
    for name, body in bodies.items():
        dest = output / name
        require(not dest.is_symlink(), 'refusing a linked output file')
        dest.write_text(body, encoding='utf-8')
    return {'rung_geometry_rows': len(geometry), 'gate1_rows': len(checks),
            'gate2_status': 'completed_summaries_available' if sources else 'not_executed',
            'gate2_rows': len(aggregate) if sources else None,
            'gate2_partition_rows': len(partitions) if sources else None}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--runtime-root', required=True)
    ap.add_argument('--output-dir', required=True)
    args = ap.parse_args(argv)
    print(json.dumps(export(args.runtime_root, args.output_dir), sort_keys=True))


if __name__ == '__main__':
    main()
