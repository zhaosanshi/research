#!/usr/bin/env python3
"""Read-only approximation of CommonMark ** delimiter flanking rules (spec 0.31 §6.2).
Reports ** runs that cannot pair (would render as literal asterisks)."""
import re, sys, unicodedata

def is_ws(c):
    return c == '' or c.isspace()

def is_punct(c):
    if c == '':
        return False
    cat = unicodedata.category(c)
    return cat.startswith('P') or cat.startswith('S')

def mask_code(s):
    return re.sub(r'`[^`]*`', lambda m: '`' + 'x' * (len(m.group(0)) - 2) + '`', s)

def check_segment(seg):
    s = mask_code(seg)
    delims = []
    for m in re.finditer(r'\*+', s):
        if len(m.group(0)) != 2:
            continue
        i, j = m.start(), m.end()
        prev = s[i - 1] if i > 0 else ''
        nxt = s[j] if j < len(s) else ''
        left = (not is_ws(nxt)) and (not is_punct(nxt) or is_ws(prev) or is_punct(prev))
        right = (not is_ws(prev)) and (not is_punct(prev) or is_ws(nxt) or is_punct(nxt))
        delims.append((i, left, right, prev, nxt))
    stack, bad = [], []
    for d in delims:
        i, can_open, can_close, prev, nxt = d
        if can_close and stack:
            stack.pop()
        elif can_open:
            stack.append(d)
        else:
            bad.append(d)
    bad.extend(stack)
    return [(seg[max(0, d[0] - 18): d[0] + 20]) for d in bad]

def main(path):
    fenced = False
    total = 0
    for ln, line in enumerate(open(path, encoding='utf-8').read().split('\n'), 1):
        if line.lstrip().startswith('```'):
            fenced = not fenced
            continue
        if fenced:
            continue
        segs = [c.strip() for c in line.strip().strip('|').split('|')] if line.startswith('|') else [line]
        for seg in segs:
            for ctx in check_segment(seg):
                total += 1
                print(f'  L{ln}: ...{ctx}...')
    print(f'== {path}: {total} suspected unrendered ** runs')

if __name__ == '__main__':
    for p in sys.argv[1:]:
        main(p)
