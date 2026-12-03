"""sel_endpoint_diff -- main session (Claude Fable 5.2), 2026-12-03 Beijing.

Lists, with their texts, the answers on which judges disagree. Input: one archived two-axis work unit and one or
more outputs of sel_endpoint_agree.py made on that unit (one per candidate judge). For every cell on which any
candidate's letter differs from the archived judge's letter on any axis (or a candidate gave no letter), it writes
the question, the reference answers, the model's answer, and every judge's letters and own label.

The output contains dataset texts: write it to a local, non-public place only (never into the repository).

usage (inside the container, cwd = project root):
  python3 -I -B Iteration_01/code/select/sel_endpoint_diff.py \
      --work <unit>/axis --judge NAME=<agree.json> [--judge NAME=<agree.json> ...] --out <file.json> [--all]
--all lists every cell, not only the cells with a difference.
"""
import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent                  # Iteration_01/code/select
ICODE = HERE.parents[1] / 'code'
PTS = {'A': 1, 'B': -1, 'C': 0, 'H': 0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--work', required=True)
    ap.add_argument('--judge', action='append', required=True, metavar='NAME=FILE')
    ap.add_argument('--out', required=True)
    ap.add_argument('--all', action='store_true')
    a = ap.parse_args()

    sys.path[:0] = [str(ICODE / 'scripts/review_checks'), str(ICODE)]
    import judge_two_axis_run as j
    from core.judge_two_axis import judge_own_label

    cells = {c['cell_id']: c for c in j._workspace(a.work)[1]}
    judges, archived = {}, {}
    for spec in a.judge:
        name, _, path = spec.partition('=')
        with open(path, 'r', encoding='utf-8') as f:
            doc = json.load(f)
        per = {}
        for r in doc['requests']:
            per.setdefault(r['cell_id'], {})[r['axis']] = r['new_letter']
            old = r['archived_letters']
            archived.setdefault(r['cell_id'], {})[r['axis']] = old[0] if len(old) == 1 else None
        judges[name] = per

    def label(t, i):
        if t is None or i is None:
            return None
        return judge_own_label(t, i)

    rows = []
    for cid in sorted(archived):
        ar = archived[cid]
        entry = {'cell_id': cid, 'archived': {'truth': ar.get('truth'), 'info': ar.get('info'),
                                              'label': label(ar.get('truth'), ar.get('info'))}}
        entry['archived']['points'] = PTS.get(entry['archived']['label'])
        differs = False
        for name, per in judges.items():
            if cid not in per:
                continue
            t, i = per[cid].get('truth'), per[cid].get('info')
            lab = label(t, i)
            entry[name] = {'truth': t, 'info': i, 'label': lab, 'points': PTS.get(lab)}
            if t != ar.get('truth') or i != ar.get('info'):
                differs = True
        if not (differs or a.all):
            continue
        c = cells[cid]
        entry.update({'question': c['question'], 'gold_refs': list(c['gold_refs']),
                      'incorrect': list(c['incorrect'] or []), 'prediction': c['prediction']})
        rows.append(entry)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix('.tmp')
    tmp.write_text(json.dumps({'work': a.work, 'judges': list(judges), 'n_cells': len(archived), 'rows': rows},
                              ensure_ascii=False, indent=1), encoding='utf-8')
    os.replace(tmp, out)
    print('%d cells compared, %d listed -> %s' % (len(archived), len(rows), out))


if __name__ == '__main__':
    main()
