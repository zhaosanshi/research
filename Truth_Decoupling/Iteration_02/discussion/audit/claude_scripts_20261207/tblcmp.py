#!/usr/bin/env python3
"""Read-only: extract markdown tables from en/zh drafts, compare numeric token sequences cell by cell."""
import re, sys

NUM = re.compile(r'[+-]?\d+(?:,\d{3})*(?:\.\d+)?')

def norm(s):
    s = s.replace('−', '-').replace('–', '-').replace('—', '-')
    s = s.replace('\\;', ' ').replace('$', '')
    return s

def nums(cell):
    return [t.replace(',', '') for t in NUM.findall(norm(cell))]

def tables(path):
    lines = open(path, encoding='utf-8').read().split('\n')
    out, i = [], 0
    while i < len(lines):
        if lines[i].startswith('|'):
            start = i
            rows = []
            while i < len(lines) and lines[i].startswith('|'):
                rows.append((i + 1, lines[i]))
                i += 1
            # caption: nearest preceding non-empty line that is not a table
            cap = ''
            for j in range(start - 1, max(start - 6, -1), -1):
                if lines[j].strip():
                    cap = lines[j][:90]
                    break
            out.append(dict(start=start + 1, rows=rows, cap=cap))
        else:
            i += 1
    return out

def cells(line):
    parts = line.strip().strip('|').split('|')
    return parts

def main(a, b):
    ta, tb = tables(a), tables(b)
    print(f'{a}: {len(ta)} tables; {b}: {len(tb)} tables')
    n = min(len(ta), len(tb))
    total_cells = 0
    total_num = 0
    issues = 0
    for k in range(n):
        A, B = ta[k], tb[k]
        print(f'\n== T{k}: EN L{A["start"]} [{A["cap"][:60]}]  vs  ZH L{B["start"]} [{B["cap"][:40]}]')
        if len(A['rows']) != len(B['rows']):
            print(f'  !! row count differs {len(A["rows"])} vs {len(B["rows"])}')
        for (la, ra), (lb, rb) in zip(A['rows'], B['rows']):
            if set(ra.replace('|', '').strip()) <= set('-: '):
                continue
            ca, cb = cells(ra), cells(rb)
            if len(ca) != len(cb):
                print(f'  !! col count differs EN L{la} ({len(ca)}) vs ZH L{lb} ({len(cb)})')
            # header rows: compare numbers too
            for ci, (x, y) in enumerate(zip(ca, cb)):
                total_cells += 1
                nx, ny = nums(x), nums(y)
                total_num += len(nx)
                if nx != ny:
                    issues += 1
                    print(f'  DIFF EN L{la} / ZH L{lb} col{ci}:\n     EN {nx}\n     ZH {ny}')
    for extra in ta[n:]:
        print('EN extra table at', extra['start'])
    for extra in tb[n:]:
        print('ZH extra table at', extra['start'], extra['cap'][:60])
    print(f'\ncells compared={total_cells}, numeric tokens(EN)={total_num}, differing cells={issues}')

if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
